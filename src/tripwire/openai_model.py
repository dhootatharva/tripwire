"""Run the agent loop against any model behind an OpenAI-compatible chat API.

Many providers of open-source models (Groq, Together, a local Ollama or vLLM
server) expose the same request shape as OpenAI's chat completions endpoint, so
one adapter covers all of them. Compared with the Claude adapter, this format is
closer to the loop's own:

1. The system prompt stays in the message list, as a message with role "system".
2. An assistant reply is one string plus a list of tool calls.
3. Each tool result is its own message with role "tool".

The one awkward part: tool arguments arrive as a JSON *string*, which the model
wrote character by character and which is therefore sometimes not valid JSON.

Needs the optional dependency: pip install -e ".[openai]"
"""

from __future__ import annotations

import json
import os
from typing import Any

from tripwire.agent import Message, Tool, ToolCall
from tripwire.claude_model import TokenUsage

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class OpenAICompatibleModel:
    """A `ChatModel` backed by a chat completions endpoint."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = GROQ_BASE_URL,
        api_key_env: str = "GROQ_API_KEY",
        client: Any = None,
    ) -> None:
        if client is None:
            import openai  # imported here so the rest of the package needs no SDK

            # max_retries: free tiers limit tokens per minute; the client waits and retries.
            client = openai.OpenAI(
                api_key=os.environ[api_key_env], base_url=base_url, max_retries=6
            )
        self.model = model
        self.usage = TokenUsage()
        self._client = client

    def complete(self, messages: list[Message], tools: list[Tool]) -> Message:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[to_openai_message(message) for message in messages],
            tools=[to_openai_tool(tool) for tool in tools],
        )
        self.usage.input_tokens += response.usage.prompt_tokens
        self.usage.output_tokens += response.usage.completion_tokens
        self.usage.requests += 1
        return from_openai_message(response.choices[0].message)


def to_openai_tool(tool: Tool) -> dict[str, Any]:
    """What the model is told about a tool. The Python function is never sent."""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def to_openai_message(message: Message) -> dict[str, Any]:
    if message.role == "tool":
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    if message.role == "assistant" and message.tool_calls:
        return {
            "role": "assistant",
            "content": message.content or None,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for call in message.tool_calls
            ],
        }
    if message.role in ("system", "user", "assistant"):
        return {"role": message.role, "content": message.content}
    raise ValueError(f"unknown role {message.role!r}")


def from_openai_message(reply: Any) -> Message:
    """Turn one API reply into the loop's `Message`."""
    calls = tuple(
        ToolCall(id=call.id, name=call.function.name, arguments=_arguments(call.function.arguments))
        for call in (reply.tool_calls or [])
    )
    return Message("assistant", reply.content or "", tool_calls=calls)


def _arguments(raw: str | None) -> dict[str, Any]:
    """Parse the model's JSON arguments.

    If the JSON is broken, the call still goes ahead with one junk argument. The
    tool then fails with a normal error, which the loop sends back to the model so
    it can try again. That is kinder than crashing the whole run.
    """
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"_unparseable_arguments": raw}
    return parsed if isinstance(parsed, dict) else {"_unparseable_arguments": raw}
