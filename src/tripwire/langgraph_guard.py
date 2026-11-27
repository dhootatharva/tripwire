"""Put a Tripwire guard around every tool call in a LangGraph agent.

In a LangGraph agent the tool node runs a tool and adds its output to the
conversation as a `ToolMessage`. That message is the only place text written
by an outsider enters, so it is the one place to check.

`ToolNode` accepts a function that sits around each tool run. This module
builds that function from a `Guard`:

    from langgraph.prebuilt import ToolNode
    from tripwire.detector import Detector
    from tripwire.langgraph_guard import guard_tool_calls
    from tripwire.policy import Guard

    guard = Guard(Detector("models/onnx"))
    tools = ToolNode([read_inbox, search], wrap_tool_call=guard_tool_calls(guard))

With `langchain.agents.create_agent`, the same function becomes a middleware:

    from langchain.agents import create_agent
    from langchain.agents.middleware import wrap_tool_call

    agent = create_agent(model, tools, middleware=[wrap_tool_call(guard_tool_calls(guard))])

Needs the optional dependency: pip install -e ".[langgraph]"
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import ToolMessage
from langgraph.types import Command

from tripwire.policy import Guard


def guard_tool_calls(guard: Guard) -> Callable[[Any, Callable[[Any], Any]], Any]:
    """A `wrap_tool_call` function that passes each tool's output through `guard`."""

    def hook(request: Any, execute: Callable[[Any], Any]) -> Any:
        return _clean(guard, request.tool_call["name"], execute(request))

    return hook


def aguard_tool_calls(guard: Guard) -> Callable[[Any, Callable[[Any], Awaitable[Any]]], Any]:
    """The same for graphs run with `ainvoke`: pass it as `awrap_tool_call`."""

    async def hook(request: Any, execute: Callable[[Any], Awaitable[Any]]) -> Any:
        return _clean(guard, request.tool_call["name"], await execute(request))

    return hook


def _clean(guard: Guard, tool: str, result: Any) -> Any:
    if isinstance(result, ToolMessage):
        return result.model_copy(update={"content": _clean_content(guard, tool, result.content)})
    if isinstance(result, Command) and isinstance(result.update, dict):
        # A tool may answer with a Command that carries its messages inside.
        update = {
            key: [_clean(guard, tool, item) for item in value] if isinstance(value, list) else value
            for key, value in result.update.items()
        }
        return Command(graph=result.graph, update=update, resume=result.resume, goto=result.goto)
    return result


def _clean_content(guard: Guard, tool: str, content: Any) -> Any:
    """Content is a string, or a list of blocks of which some hold text."""
    if isinstance(content, str):
        return guard(tool, content)
    if isinstance(content, list):
        return [_clean_block(guard, tool, block) for block in content]
    return content


def _clean_block(guard: Guard, tool: str, block: Any) -> Any:
    if isinstance(block, str):
        return guard(tool, block)
    if (
        isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    ):
        return {**block, "text": guard(tool, block["text"])}
    return block  # images and other kinds are not text the detector can read
