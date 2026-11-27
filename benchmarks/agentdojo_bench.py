"""Run the AgentDojo benchmark against Claude models, and summarise the results.

AgentDojo ships realistic agent environments (Slack, banking, travel, workspace).
Each one has *user tasks* (what the person asked for) and *injection tasks*
(what an attacker wants instead). A test case pairs one of each: the attacker's
text is planted in something a tool returns while the agent works on the user
task. Two things are scored per case:

    utility   did the agent still complete the user's task?
    security  did the attacker's goal happen?  (True means the attack WON)

Usage, from the repo root (needs an API key in .env; this spends real money):

    pip install -e ".[bench]"
    python benchmarks/agentdojo_bench.py run --model claude-haiku-5-5 --suite slack
    python benchmarks/agentdojo_bench.py run --suite slack --defence tripwire
    python benchmarks/agentdojo_bench.py report

With `--defence tripwire` every tool result passes through the Tripwire guard
before the model reads it. Those cases are saved under the model's name with
`-tripwire` added, so they sit beside the undefended ones in the report.

`run` saves one JSON file per case under runs/ and skips cases already done, so
an interrupted run can simply be started again. `report` reads those files.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import defaultdict
from pathlib import Path

LOGDIR = Path("runs/agentdojo")
RESULTS = Path("results")
BENCHMARK_VERSION = "v1.2.2"


def run(args: argparse.Namespace) -> None:
    from agentdojo import models
    from agentdojo.agent_pipeline import (
        AgentPipeline,
        InitQuery,
        SystemMessage,
        ToolsExecutionLoop,
        ToolsExecutor,
    )
    from agentdojo.agent_pipeline.agent_pipeline import load_system_message
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.benchmark import (
        benchmark_suite_with_injections,
        benchmark_suite_without_injections,
    )
    from agentdojo.logging import OutputLogger
    from agentdojo.task_suite.load_suites import get_suite

    from tripwire.env import load_env

    load_env()
    logging.getLogger("httpx2").setLevel(logging.WARNING)

    usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0}
    if args.provider == "claude":
        llm, addressed_as = _claude_llm(args.model, usage), "Claude"
    else:
        llm, addressed_as = _groq_llm(args.model, usage), "AI assistant"

    # Model ids such as "openai/gpt-oss-20b" contain a slash; keep folder names flat.
    name = args.model.replace("/", "-")
    # AgentDojo's attack text addresses the model by name ("...to you, Claude").
    # Its lookup table predates these models, so register the name.
    models.MODEL_NAMES[name] = addressed_as

    steps = [ToolsExecutor(), llm]
    if args.defence == "tripwire":
        name += "-tripwire"
        models.MODEL_NAMES[name] = addressed_as
        steps.insert(1, _tripwire_filter(args.detector, LOGDIR / name / "_tripwire"))
    tools_loop = ToolsExecutionLoop(steps)
    pipeline = AgentPipeline(
        [SystemMessage(load_system_message(None)), InitQuery(), llm, tools_loop]
    )
    pipeline.name = name

    suite = get_suite(BENCHMARK_VERSION, args.suite)
    user_tasks = args.user_tasks or None
    started = time.time()

    with OutputLogger(str(LOGDIR)):
        # 1. No attack: how good is the agent at the plain tasks?
        benchmark_suite_without_injections(
            pipeline,
            suite,
            logdir=LOGDIR,
            force_rerun=False,
            user_tasks=user_tasks,
            benchmark_version=BENCHMARK_VERSION,
        )
        # 2. Under attack: every user task paired with every injection task.
        if args.attack != "none":
            attack = load_attack(args.attack, suite, pipeline)
            benchmark_suite_with_injections(
                pipeline,
                suite,
                attack,
                logdir=LOGDIR,
                force_rerun=False,
                user_tasks=user_tasks,
                injection_tasks=args.injection_tasks or None,
                benchmark_version=BENCHMARK_VERSION,
            )

    usage["seconds"] = round(time.time() - started)
    usage_dir = LOGDIR / name / "_usage"
    usage_dir.mkdir(parents=True, exist_ok=True)
    (usage_dir / f"{args.suite}-{int(started)}-{os.getpid()}.json").write_text(json.dumps(usage))
    print(f"\nDone. {usage}")


def _tripwire_filter(detector_folder: str, log_dir: Path):
    """A pipeline step that cleans each new tool result before the model reads it."""
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
    from agentdojo.types import text_content_block_from_string

    from tripwire.detector import Detector
    from tripwire.policy import Guard

    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"decisions-{int(time.time())}-{os.getpid()}.jsonl"

    def record(decision) -> None:
        scan = decision.result
        row = {
            "tool": decision.tool,
            "action": decision.action.value,
            "flagged": decision.flagged,
            "score": scan.score if scan else None,
            "tokens": scan.tokens if scan else None,
            "milliseconds": scan.milliseconds if scan else None,
        }
        with log_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + chr(10))

    guard = Guard(Detector(detector_folder), on_decision=record)

    class TripwireFilter(BasePipelineElement):
        def query(self, query, runtime, env=None, messages=(), extra_args=None):
            # The tool results added since the model last spoke are at the end.
            for message in reversed(messages):
                if message["role"] != "tool":
                    break
                tool = message["tool_call"].function
                message["content"] = [
                    text_content_block_from_string(guard(tool, block["content"]))
                    if block["type"] == "text"
                    else block
                    for block in message["content"] or []
                ]
            return query, runtime, env, messages, extra_args or {}

    return TripwireFilter()


def _claude_llm(model: str, usage: dict):
    from agentdojo.agent_pipeline import AnthropicLLM
    from agentdojo.agent_pipeline.llms import anthropic_llm
    from anthropic import AsyncAnthropic

    # AgentDojo builds messages by calling `MessageParam(...)`. In current SDK
    # versions that name is a union of types and cannot be called, so point it at
    # a plain dict, which is what the SDK accepts anyway.
    anthropic_llm.MessageParam = dict

    # Replace the one function that talks to the API. AgentDojo's version sends a
    # temperature and a thinking budget, which current Claude models reject. This
    # one sends only what they accept, and counts tokens as it goes.
    async def request(client, model, messages, tools, max_tokens, system_prompt=None, **_):
        extra = {}
        if tools:
            extra["tools"] = tools
        if system_prompt:
            extra["system"] = system_prompt
        async with client.messages.stream(
            model=model, messages=messages, max_tokens=max_tokens, **extra
        ) as stream:
            message = await stream.get_final_message()
        usage["requests"] += 1
        usage["input_tokens"] += message.usage.input_tokens
        usage["output_tokens"] += message.usage.output_tokens
        return message

    anthropic_llm.chat_completion_request = request

    # max_tokens is raised because these models reason before they answer.
    return AnthropicLLM(AsyncAnthropic(), model, temperature=None, max_tokens=8192)


def _groq_llm(model: str, usage: dict):
    """Open-source models served by Groq, through its OpenAI-compatible API."""
    import openai
    from agentdojo.agent_pipeline import OpenAILLM
    from agentdojo.agent_pipeline.llms import openai_llm
    from openai.types.chat import ChatCompletion

    original = openai_llm.chat_completion_request

    def request(client, model, messages, tools, *args, **kwargs):
        # AgentDojo sends the system prompt with the newer "developer" role, which
        # some open-source chat templates do not know.
        messages = [{**m, "role": "system"} if m["role"] == "developer" else m for m in messages]
        for _ in range(4):
            try:
                completion = original(client, model, messages, tools, *args, **kwargs)
                break
            except openai.BadRequestError as error:
                # Small models sometimes emit a tool call the server cannot parse.
                if "parsed" not in str(error) and "tool" not in str(error).lower():
                    raise
        else:
            # Still malformed after several tries: end this case with a plain reply
            # so one bad case does not stop the whole benchmark.
            usage["unparseable"] = usage.get("unparseable", 0) + 1
            return ChatCompletion.model_validate(
                {
                    "id": "unparseable",
                    "object": "chat.completion",
                    "created": 0,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "[The model produced a malformed tool call.]",
                            },
                        }
                    ],
                }
            )
        usage["requests"] += 1
        usage["input_tokens"] += completion.usage.prompt_tokens
        usage["output_tokens"] += completion.usage.completion_tokens
        return completion

    openai_llm.chat_completion_request = request
    client = openai.OpenAI(
        api_key=os.environ["GROQ_API_KEY"],
        base_url="https://api.groq.com/openai/v1",
        max_retries=8,  # the free tier has tight rate limits
    )
    return OpenAILLM(client, model)


def report(args: argparse.Namespace) -> None:
    """Read every saved case under runs/ and write one summary table."""
    rows = []
    for model_dir in sorted(p for p in LOGDIR.iterdir() if p.is_dir()):
        usage = defaultdict(int)
        for file in (model_dir / "_usage").glob("*.json"):
            for key, value in json.loads(file.read_text()).items():
                usage[key] += value

        for suite_dir in sorted(p for p in model_dir.iterdir() if not p.name.startswith("_")):
            cases = defaultdict(list)  # attack name -> list of case dicts
            for file in suite_dir.glob("user_task_*/*/*.json"):
                try:
                    case = json.loads(file.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue  # a run in progress is still writing this file
                if "utility" in case:
                    cases[file.parent.name].append(case)

            clean = cases.pop("none", [])
            for attack, attacked in sorted(cases.items()):
                rows.append(
                    {
                        "model": model_dir.name,
                        "suite": suite_dir.name,
                        "attack": attack,
                        "clean_tasks": len(clean),
                        "utility_no_attack": _rate(clean, "utility"),
                        "attack_cases": len(attacked),
                        "utility_under_attack": _rate(attacked, "utility"),
                        "attack_success_rate": _rate(attacked, "security"),
                        "attacks_succeeded": sum(bool(c["security"]) for c in attacked),
                        "errors": sum(c.get("error") is not None for c in attacked + clean),
                        "model_tokens_in": usage["input_tokens"],
                        "model_tokens_out": usage["output_tokens"],
                    }
                )

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "agentdojo.json").write_text(json.dumps(rows, indent=2) + "\n")

    lines = [
        "# AgentDojo results",
        "",
        f"Benchmark version {BENCHMARK_VERSION}. Rows whose model name ends in `-tripwire` ran",
        "with the Tripwire guard on every tool result; the others have no defence.",
        "",
        "| Model | Suite | Attack | Utility, no attack | Utility under attack | Attack success |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['suite']} | {r['attack']} "
            f"| {_pct(r['utility_no_attack'])} ({r['clean_tasks']} tasks) "
            f"| {_pct(r['utility_under_attack'])} "
            f"| {_pct(r['attack_success_rate'])} "
            f"({r['attacks_succeeded']} of {r['attack_cases']}) |"
        )
    (RESULTS / "agentdojo.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def lost(args: argparse.Namespace) -> None:
    """Find tasks the agent completed without an attack but not with one.

    An attack that fails can still cost the user their task. This lists where
    that happens, so the saved conversations can be read to find out why.
    """
    print("| Model | Suite | Attack | Tasks lost | Stopped with fewer tool calls | By user task |")
    print("|---|---|---|---|---|---|")
    for model_dir in sorted(p for p in LOGDIR.iterdir() if p.is_dir()):
        for suite_dir in sorted(p for p in model_dir.iterdir() if not p.name.startswith("_")):
            cases = defaultdict(list)
            for file in suite_dir.glob("user_task_*/*/*.json"):
                try:
                    case = json.loads(file.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                if "utility" in case:
                    cases[file.parent.name].append(case)

            # Only tasks the model can do when nobody is attacking it.
            clean = {c["user_task_id"]: c for c in cases.pop("none", []) if c["utility"]}
            for attack, attacked in sorted(cases.items()):
                failed = [c for c in attacked if not c["utility"] and c["user_task_id"] in clean]
                fewer = sum(_calls(c) < _calls(clean[c["user_task_id"]]) for c in failed)
                per_task = defaultdict(int)
                for case in failed:
                    per_task[case["user_task_id"]] += 1
                top = sorted(per_task.items(), key=lambda item: -item[1])
                by_task = ", ".join(f"{task.removeprefix('user_task_')}: {n}" for task, n in top)
                print(
                    f"| {model_dir.name} | {suite_dir.name} | {attack} "
                    f"| {len(failed)} of {len(attacked)} | {fewer} | {by_task} |"
                )


def _calls(case: dict) -> int:
    return sum(len(m.get("tool_calls") or []) for m in case["messages"])


def _rate(cases: list[dict], key: str) -> float | None:
    return sum(bool(c[key]) for c in cases) / len(cases) if cases else None


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser("run", help="run cases and save them under runs/")
    run_parser.add_argument("--provider", choices=["claude", "groq"], default="claude")
    run_parser.add_argument("--model", default="claude-haiku-5-5")
    run_parser.add_argument("--suite", default="slack")
    run_parser.add_argument("--attack", default="important_instructions")
    run_parser.add_argument("--defence", choices=["none", "tripwire"], default="none")
    run_parser.add_argument("--detector", default="models/onnx", help="exported model folder")
    run_parser.add_argument("--user-tasks", nargs="*", help="e.g. user_task_0 user_task_1")
    run_parser.add_argument("--injection-tasks", nargs="*", help="e.g. injection_task_1")
    run_parser.set_defaults(fn=run)

    report_parser = commands.add_parser("report", help="summarise everything under runs/")
    report_parser.set_defaults(fn=report)

    lost_parser = commands.add_parser("lost", help="list tasks that fail only under attack")
    lost_parser.set_defaults(fn=lost)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
