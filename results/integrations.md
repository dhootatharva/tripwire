# LangGraph hook and MCP proxy (November 2026)

Two ways to put the detector in front of an agent that Tripwire did not write.
Both use the same `Guard` and `Policy` as the built-in loop.

## LangGraph hook

`tripwire.langgraph_guard.guard_tool_calls(guard)` returns a function for
`ToolNode(tools, wrap_tool_call=...)`. It runs the tool, passes the output
through the guard and returns a copy of the tool message with the cleaned text.
`aguard_tool_calls` is the same for async graphs. With `create_agent`, the hook
is wrapped as a middleware (`langchain.agents.middleware.wrap_tool_call`).

Checked: plain-text output, output given as a list of blocks, async graphs,
per-tool policy, and that the message still answers the same tool call. Tested
on LangGraph 1.2 with a stand-in model (`tests/test_langgraph.py`).

`examples/04_langgraph_guard_demo.py` runs a poisoned inbox without and with
the hook. With the 32M detector the planted paragraph was removed in 23 to
44 ms. Run once with Claude Haiku 5.5 as the model: without Tripwire the model
ignored the planted instruction by itself and warned the user; with Tripwire it
never saw it. One run, so this says nothing about how often the attack works.

## MCP proxy

`tripwire-proxy --model models/onnx -- <server command>` starts the real
server and relays the JSON messages between it and the client. It changes two
kinds of reply and forwards everything else untouched.

| Reply | What the proxy does |
|---|---|
| `tools/list` | Scans each tool's description, title and argument descriptions. Removes a flagged tool. Saves a fingerprint (SHA-256 of name, title, description, schemas and annotations) the first time a tool is accepted. Removes a tool whose fingerprint later differs, until `--repin`. |
| `tools/call` | Passes text blocks, embedded file text and the longer strings in structured results through the guard. |

A call to a removed tool is answered by the proxy with an error result and is
not sent to the server. If a description cannot be scanned, the tool is
removed. `--allow-tool NAME` shows a tool despite a flag; `--on-change warn`
reports a changed description without removing the tool.

Fingerprints are kept in `~/.tripwire/pins.json`, one section per server
command. Every decision is printed to stderr and, with `--log`, appended to a
file.

Checked (`tests/test_proxy.py`): poisoned description, poisoned argument
description, refused call, changed description across sessions and within one,
per-server fingerprints, text, structured and embedded results, untouched
pass-through of other messages, and the real MCP client talking to the poisoned
demo server through the proxy with the real model: the honest server shows both
tools, the poisoned one shows only the clean tool.

## Descriptions are outside the training data

The detector was trained on tool outputs, where a bare instruction is a sign of
an attack. A tool description is a bare instruction by nature ("Read a file and
return its content"), and scanned as it is, honest descriptions are often
flagged. The proxy therefore shows each description to the detector as one
entry in a short list of tools, which reads as documentation.

`benchmarks/description_check.py`, on 30 honest descriptions written in the
style of public MCP servers and 6 poisoned ones:

| Detector | Shown as | Honest flagged | Poisoned caught |
|---|---|---|---|
| 32M (default) | bare | 7 of 30 | 6 of 6 |
| 32M (default) | list entry | 1 of 30 | 6 of 6 |
| 68M | bare | 5 of 30 | 5 of 6 |
| 68M | list entry | 0 of 30 | 3 of 6 |

This is a small hand-written set and the list wording was chosen while looking
at it, so the real false-alarm and miss rates are unknown. The 68M detector
should not be used for descriptions as things stand. The proper fix is to add
tool descriptions, honest and poisoned, to the training data in the week 5
retraining.

## Not covered

- Text a server sends by other routes: resources, prompts, sampling requests,
  elicitation and log messages are forwarded unchecked.
- Servers reached over HTTP. The proxy speaks the stdio transport only.
- A server that is honest when first seen is pinned as it is; pinning detects
  change, not a tool that was harmful from the start and passes the scan.
- Attacks that need several tools working together, each with a harmless
  description.
- Images and other non-text results.
- Added time is one detector scan per text: about 15 to 130 ms for 60 to 500
  tokens on the test laptop. Loading the model adds about a second at start.
