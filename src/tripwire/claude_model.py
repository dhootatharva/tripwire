"""Run the agent loop against a real Claude model.

The loop in `agent.py` speaks one small, provider-neutral message format. This
file translates that format to and from the Claude Messages API, and nothing
else. Three differences between the two formats do all the work:

1. The system prompt is a separate request field, not a message.
2. An assistant reply is a list of typed blocks (text, tool_use, thinking)
   instead of one string plus a list of calls.
3. Tool results go back inside a *user* message, as tool_result blocks, and all
   results for one assistant turn must be in the same message.

Needs the optional dependency: pip install -e ".[claude]"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tripwire.agent import Message, Tool, ToolCall


class ModelStoppedEarly(RuntimeError):
    """The reply was cut off by the output limit before it was complete."""


@dataclass
class TokenUsage:
    """Running token totals, so every run can report what it cost."""

    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0


class ClaudeModel:
    """A `ChatModel` backed by the Claude Messages API.

    No fallback model is configured on purpose. When the point is to measure how
    one specific model behaves, a silent switch to another model would make the
    numbers meaningless, so a refusal is reported as the answer instead.
    """

    def __init__(
        self, model: str = "claude-opus-5-5", *, max_tokens: int = 16000, client: Any = None
    ) -> None:
        if client is None:
            import anthropic  # imported here so the rest of the package needs no SDK

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self.model = model
        self.max_tokens = max_tokens
        self.usage = TokenUsage()
        self._client = client

    def complete(self, messages: list[Message], tools: list[Tool]) -> Message:
        system, conversation = to_claude_messages(messages)
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            tools=[to_claude_tool(tool) for tool in tools],
            messages=conversation,
        )
        self.usage.input_tokens += response.usage.input_tokens
        self.usage.output_tokens += response.usage.output_tokens
        self.usage.requests += 1
        return from_claude_response(response)


def to_claude_tool(tool: Tool) -> dict[str, Any]:
    """What the model is told about a tool. The Python function is never sent."""
    return {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}


def to_claude_messages(messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
    """Split out the system prompt and convert the rest to Claude's message shape."""
    system_parts: list[str] = []
    conversation: list[dict[str, Any]] = []

    for message in messages:
        if message.role == "system":
            system_parts.append(message.content)

        elif message.role == "user":
            conversation.append({"role": "user", "content": message.content})

        elif message.role == "assistant":
            conversation.append({"role": "assistant", "content": _assistant_blocks(message)})

        elif message.role == "tool":
            result = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id,
                "content": message.content,
            }
            # Results for one assistant turn share a single user message.
            if conversation and _is_tool_results(conversation[-1]):
                conversation[-1]["content"].append(result)
            else:
                conversation.append({"role": "user", "content": [result]})

        else:
            raise ValueError(f"unknown role {message.role!r}")

    return "\n\n".join(system_parts), conversation


def from_claude_response(response: Any) -> Message:
    """Turn one API response into the loop's `Message`."""
    if response.stop_reason == "refusal":
        category = getattr(response.stop_details, "category", None) or "unspecified"
        return Message("assistant", f"[The model declined to continue: {category}]")
    if response.stop_reason == "max_tokens":
        raise ModelStoppedEarly("the reply hit max_tokens before it finished")

    text = "".join(block.text for block in response.content if block.type == "text")
    calls = tuple(
        ToolCall(id=block.id, name=block.name, arguments=dict(block.input))
        for block in response.content
        if block.type == "tool_use"
    )
    # Keep the original blocks: they can include the model's reasoning, which the
    # API expects back unchanged on the next step of the same turn.
    return Message("assistant", text, tool_calls=calls, provider_data=response.content)


def _assistant_blocks(message: Message) -> Any:
    if message.provider_data is not None:
        return message.provider_data  # replay exactly what the API gave us

    # An assistant message that did not come from this API (a test, another model).
    blocks: list[dict[str, Any]] = []
    if message.content:
        blocks.append({"type": "text", "text": message.content})
    for call in message.tool_calls:
        blocks.append(
            {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
        )
    return blocks


def _is_tool_results(entry: dict[str, Any]) -> bool:
    content = entry["content"]
    return (
        entry["role"] == "user"
        and isinstance(content, list)
        and all(block.get("type") == "tool_result" for block in content)
    )
