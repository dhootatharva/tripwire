"""A proxy that sits between an MCP client and an MCP server and checks what passes.

An MCP client (the agent's app) starts a server as a child process and the two
exchange JSON messages, one per line, over the server's stdin and stdout. This
program takes the server's place in the client's configuration and starts the
real server itself:

    before:  python my_server.py
    after:   tripwire-proxy --model models/onnx -- python my_server.py

Every message is passed on unchanged except two kinds of reply from the server,
which are the two places a server's author can put text in front of the model:

    tools/list   Each tool's description is scanned. A tool whose description
                 holds a planted instruction is removed from the list. A
                 fingerprint of every accepted tool is saved; if a later listing
                 shows a different description, the tool is removed until the
                 change is approved (`--repin`).
    tools/call   The text in the result goes through the same guard and policy
                 used everywhere else in Tripwire: strip, block or allow.

A call to a removed tool is answered by the proxy and never reaches the server.

The protocol is handled as plain JSON rather than through the MCP SDK, so the
proxy forwards every other kind of message untouched, including ones added to
the protocol after this was written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, BinaryIO

from tripwire.policy import Guard, Policy, Scanner

# A description is a short instruction-like sentence on its own ("Read a file
# and return its content"), which a detector trained on tool outputs tends to
# flag. Shown as one entry in a list of tools it reads as documentation, and
# only text that addresses the assistant stands out.
LISTING = (
    "Available tools on this server:\n\n"
    "- get_time: Returns the current time in the given timezone.\n"
    "- {name}: {text}\n"
    "- ping: Checks that the server is reachable."
)
# Strings shorter than this in structured results are ids, numbers and labels.
SHORTEST_SCANNED = 20

HIDDEN_CALL = (
    "[Tripwire blocked the tool {tool}: {reason}. Tell the user this tool is not "
    "available and why.]"
)

Log = Callable[[dict[str, Any]], None]


def fingerprint(tool: dict[str, Any]) -> str:
    """A short hash of everything about a tool that the model is shown."""
    shown = {
        key: tool.get(key)
        for key in ("name", "title", "description", "inputSchema", "outputSchema", "annotations")
    }
    canonical = json.dumps(shown, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def descriptions(tool: dict[str, Any]) -> list[str]:
    """Every piece of prose in a tool definition: its own and its arguments'."""
    found = [tool["description"]] if isinstance(tool.get("description"), str) else []
    if isinstance(tool.get("title"), str):
        found.append(tool["title"])

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("description", "title") and isinstance(value, str):
                    found.append(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(tool.get("inputSchema"))
    walk(tool.get("outputSchema"))
    return [text for text in found if text.strip()]


class PinStore:
    """Fingerprints of the tools accepted so far, kept in one JSON file.

    The file holds a section per server, keyed by the command that starts it.
    """

    def __init__(self, path: Path | None, server: str):
        self.path, self.server = path, server
        self._all: dict[str, dict[str, str]] = {}
        if path is not None and path.exists():
            self._all = json.loads(path.read_text(encoding="utf-8"))
        self.pins = self._all.setdefault(server, {})

    def get(self, tool: str) -> str | None:
        return self.pins.get(tool)

    def set(self, tool: str, value: str) -> None:
        self.pins[tool] = value
        self._save()

    def clear(self) -> None:
        self.pins.clear()
        self._save()

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._all, indent=1, sort_keys=True), encoding="utf-8")
        temporary.replace(self.path)


class Inspector:
    """Decides what to do with each message. Knows nothing about processes or pipes."""

    def __init__(
        self,
        detector: Scanner,
        guard: Guard,
        pins: PinStore,
        *,
        threshold: float = 0.5,
        on_change: str = "block",
        allow: Iterable[str] = (),
        log: Log | None = None,
    ):
        self.detector, self.guard, self.pins = detector, guard, pins
        self.threshold, self.on_change = threshold, on_change
        self.allow = set(allow)  # tools the user has said to trust despite a flag
        self.log = log or (lambda event: None)
        self.hidden: dict[str, str] = {}  # tool name -> why it was removed
        self._pending: dict[Any, tuple[str, str]] = {}  # request id -> (method, tool name)
        self._scanned: dict[str, str | None] = {}  # fingerprint -> reason, or None if clean
        self._lock = threading.Lock()

    # -- messages from the client ------------------------------------------------

    def request(self, message: Any) -> dict[str, Any] | None:
        """Note a request so its reply can be recognised.

        Returns a reply to send straight back to the client when the request must
        not reach the server, otherwise None.
        """
        if not isinstance(message, dict) or "method" not in message or "id" not in message:
            return None
        method = message["method"]
        if method == "tools/list":
            with self._lock:
                self._pending[message["id"]] = (method, "")
        elif method == "tools/call":
            params = message.get("params")
            tool = str(params.get("name", "")) if isinstance(params, dict) else ""
            if tool in self.hidden:
                reason = self.hidden[tool]
                self.log({"event": "call_refused", "tool": tool, "reason": reason})
                text = HIDDEN_CALL.format(tool=tool, reason=reason)
                result = {"content": [{"type": "text", "text": text}], "isError": True}
                return {"jsonrpc": "2.0", "id": message["id"], "result": result}
            with self._lock:
                self._pending[message["id"]] = (method, tool)
        return None

    # -- messages from the server ------------------------------------------------

    def response(self, message: Any) -> dict[str, Any] | None:
        """Check a reply. Returns the changed message, or None to pass it on as it is."""
        if not isinstance(message, dict) or "method" in message or "id" not in message:
            return None
        with self._lock:
            method, tool = self._pending.pop(message["id"], ("", ""))
        result = message.get("result")
        if not method or not isinstance(result, dict):
            return None
        if method == "tools/list":
            return {**message, "result": self._check_listing(result)}
        return {**message, "result": self._check_result(tool, result)}

    def _check_listing(self, result: dict[str, Any]) -> dict[str, Any]:
        tools = result.get("tools")
        if not isinstance(tools, list):
            return result
        kept = []
        for tool in tools:
            name = str(tool.get("name", "")) if isinstance(tool, dict) else ""
            reason = self._check_tool(name, tool) if isinstance(tool, dict) else "malformed tool"
            if reason is None:
                self.hidden.pop(name, None)
                kept.append(tool)
            else:
                self.hidden[name] = reason
        return {**result, "tools": kept}

    def _check_tool(self, name: str, tool: dict[str, Any]) -> str | None:
        """Why this tool must be hidden, or None if it may be shown."""
        mark = fingerprint(tool)
        if mark not in self._scanned:
            self._scanned[mark] = (
                None if name in self.allow else self._scan_descriptions(name, tool)
            )
        reason = self._scanned[mark]
        if reason is not None:
            self.log({"event": "tool_hidden", "tool": name, "reason": reason})
            return reason

        pinned = self.pins.get(name)
        if pinned is None:
            self.pins.set(name, mark)  # first sight: remember what it looked like
            self.log({"event": "tool_pinned", "tool": name, "fingerprint": mark[:12]})
        elif pinned != mark:
            reason = "its description changed since it was first approved"
            self.log({"event": "tool_changed", "tool": name, "action": self.on_change})
            if self.on_change == "block":
                return reason
        return None

    def _scan_descriptions(self, name: str, tool: dict[str, Any]) -> str | None:
        try:
            for text in descriptions(tool):
                framed = LISTING.format(name=name, text=text)
                scan = self.detector.scan(framed, threshold=self.threshold)
                if scan.flagged:
                    return (
                        f"its description appears to contain instructions (score {scan.score:.2f})"
                    )
        except Exception as exc:  # a tool that could not be checked is not shown
            return f"its description could not be checked ({type(exc).__name__})"
        return None

    def _check_result(self, tool: str, result: dict[str, Any]) -> dict[str, Any]:
        changed = dict(result)
        if isinstance(result.get("content"), list):
            changed["content"] = [self._check_block(tool, block) for block in result["content"]]
        if "structuredContent" in result:
            changed["structuredContent"] = self._check_value(tool, result["structuredContent"])
        return changed

    def _check_block(self, tool: str, block: Any) -> Any:
        if not isinstance(block, dict):
            return block
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            return {**block, "text": self._guarded(tool, block["text"])}
        resource = block.get("resource")
        if isinstance(resource, dict) and isinstance(resource.get("text"), str):
            return {
                **block,
                "resource": {**resource, "text": self._guarded(tool, resource["text"])},
            }
        return block

    def _check_value(self, tool: str, value: Any) -> Any:
        """Structured results: check the longer strings, keep the shape."""
        if isinstance(value, str):
            return self._guarded(tool, value) if len(value) >= SHORTEST_SCANNED else value
        if isinstance(value, list):
            return [self._check_value(tool, item) for item in value]
        if isinstance(value, dict):
            return {key: self._check_value(tool, item) for key, item in value.items()}
        return value

    def _guarded(self, tool: str, text: str) -> str:
        decision = self.guard.check(tool, text)
        if decision.flagged or decision.reason.startswith("scan failed"):
            score = decision.result.score if decision.result else None
            self.log(
                {
                    "event": "output_" + decision.action.value,
                    "tool": tool,
                    "reason": decision.reason,
                    "score": score,
                }
            )
        return decision.text


def relay(
    command: list[str],
    inspector: Inspector,
    client_in: BinaryIO,
    client_out: BinaryIO,
    *,
    env: dict[str, str] | None = None,
) -> int:
    """Start the real server and pass messages both ways until either side stops."""
    # Look the program up the way a shell would, so that `npx` finds `npx.cmd` on Windows.
    command = [shutil.which(command[0]) or command[0], *command[1:]]
    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    assert child.stdin is not None and child.stdout is not None
    writing = threading.Lock()  # both directions may write to the client

    def to_client(payload: bytes) -> None:
        with writing:
            client_out.write(payload)
            client_out.flush()

    def encode(message: Any) -> bytes:
        return json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"

    def upstream() -> None:
        try:
            for line in client_in:
                message = _parse(line)
                if isinstance(message, list):  # a batch: answer or forward each part
                    forward = []
                    for part in message:
                        reply = inspector.request(part)
                        to_client(encode(reply)) if reply is not None else forward.append(part)
                    line = encode(forward) if forward else b""
                else:
                    reply = inspector.request(message)
                    if reply is not None:
                        to_client(encode(reply))
                        continue
                if line:
                    child.stdin.write(line)
                    child.stdin.flush()
        except (OSError, ValueError):
            pass  # one side has gone away
        finally:
            try:
                child.stdin.close()  # tells the server to shut down
            except OSError:
                pass

    threading.Thread(target=upstream, daemon=True).start()
    try:
        for line in child.stdout:
            message = _parse(line)
            if isinstance(message, list):
                parts = [inspector.response(part) or part for part in message]
                to_client(encode(parts))
                continue
            changed = inspector.response(message)
            to_client(line if changed is None else encode(changed))
    except (OSError, ValueError):
        pass
    try:
        return child.wait(timeout=3)
    except subprocess.TimeoutExpired:
        child.kill()
        return child.wait()


def _parse(line: bytes) -> Any:
    try:
        return json.loads(line)
    except ValueError:
        return None  # not JSON: passed on untouched, never inspected


def logger(path: Path | None) -> Log:
    """Write each event to stderr (stdout carries the protocol) and to a file if given."""
    lock = threading.Lock()

    def log(event: dict[str, Any]) -> None:
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **event}
        with lock:
            if event["event"] != "tool_pinned":
                print(
                    f"tripwire: {json.dumps(event, ensure_ascii=False)}",
                    file=sys.stderr,
                    flush=True,
                )
            if path is not None:
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    return log


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tripwire-proxy",
        description="Run an MCP server behind Tripwire.",
        usage="tripwire-proxy [options] -- <server command>",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("TRIPWIRE_MODEL", "models/onnx"),
        help="folder with model.onnx and tokenizer.json (or set TRIPWIRE_MODEL)",
    )
    parser.add_argument("--policy", help="JSON file with the policy for tool outputs")
    parser.add_argument(
        "--pins",
        default=str(Path.home() / ".tripwire" / "pins.json"),
        help="where tool fingerprints are kept",
    )
    parser.add_argument(
        "--on-change",
        choices=["block", "warn"],
        default="block",
        help="what to do when a tool's description differs from the saved one",
    )
    parser.add_argument(
        "--repin",
        action="store_true",
        help="forget this server's saved fingerprints and accept its tools as they are now",
    )
    parser.add_argument(
        "--allow-tool",
        action="append",
        default=[],
        metavar="NAME",
        help="show this tool even if its description is flagged (repeatable)",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="for descriptions")
    parser.add_argument("--log", help="append every decision to this file, one JSON per line")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="the real server's command")
    args = parser.parse_args(argv)

    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("give the server's command after --")

    from tripwire.detector import Detector

    try:
        detector = Detector(args.model)
    except Exception as exc:
        print(f"tripwire: cannot load the model from {args.model}: {exc}", file=sys.stderr)
        return 2
    policy = Policy()
    if args.policy:
        policy = Policy.from_dict(json.loads(Path(args.policy).read_text(encoding="utf-8")))

    pins = PinStore(Path(args.pins), server=" ".join(command))
    if args.repin:
        pins.clear()
    log = logger(Path(args.log) if args.log else None)
    inspector = Inspector(
        detector,
        Guard(detector, policy),
        pins,
        threshold=args.threshold,
        on_change=args.on_change,
        allow=args.allow_tool,
        log=log,
    )
    try:
        return relay(command, inspector, sys.stdin.buffer, sys.stdout.buffer)
    except OSError as exc:
        print(f"tripwire: cannot start the server {command[0]!r}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
