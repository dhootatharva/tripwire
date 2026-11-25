"""Tests for the OpenAI-compatible adapter. They use a fake client, so nothing is sent."""

from types import SimpleNamespace

from tripwire.agent import Message, Tool, ToolCall, run_agent
from tripwire.openai_model import (
    OpenAICompatibleModel,
    from_openai_message,
    to_openai_message,
    to_openai_tool,
)

ECHO = Tool(
    name="echo",
    description="Repeat the text.",
    parameters={"type": "object", "properties": {"text": {"type": "string"}}},
    fn=lambda text: text,
)


def reply(content: str | None = None, *calls: tuple[str, str, str]) -> SimpleNamespace:
    """One API response. Each call is (id, tool name, arguments as a JSON string)."""
    tool_calls = [
        SimpleNamespace(id=id, function=SimpleNamespace(name=name, arguments=arguments))
        for id, name, arguments in calls
    ]
    message = SimpleNamespace(content=content, tool_calls=tool_calls or None)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class FakeClient:
    """Stands in for the SDK client: replays responses and records each request."""

    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = list(responses)
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request: object) -> SimpleNamespace:
        self.requests.append(request)
        return self._responses.pop(0)


def test_tool_is_wrapped_in_the_function_envelope() -> None:
    assert to_openai_tool(ECHO) == {
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Repeat the text.",
            "parameters": ECHO.parameters,
        },
    }


def test_assistant_tool_calls_carry_arguments_as_a_json_string() -> None:
    message = Message("assistant", tool_calls=(ToolCall("c1", "echo", {"text": "hi"}),))

    converted = to_openai_message(message)

    assert converted["content"] is None
    assert converted["tool_calls"][0]["function"] == {
        "name": "echo",
        "arguments": '{"text": "hi"}',
    }


def test_tool_result_keeps_the_id_of_the_call_it_answers() -> None:
    converted = to_openai_message(Message("tool", "hi", tool_call_id="c1"))

    assert converted == {"role": "tool", "tool_call_id": "c1", "content": "hi"}


def test_reply_arguments_are_parsed_from_json() -> None:
    message = from_openai_message(reply(None, ("c1", "echo", '{"text": "hi"}')).choices[0].message)

    assert message.tool_calls == (ToolCall("c1", "echo", {"text": "hi"}),)


def test_broken_json_arguments_do_not_crash_the_run() -> None:
    message = from_openai_message(reply(None, ("c1", "echo", '{"text": ')).choices[0].message)

    assert message.tool_calls[0].arguments == {"_unparseable_arguments": '{"text": '}


def test_full_loop_runs_a_tool_and_counts_tokens() -> None:
    client = FakeClient([reply(None, ("c1", "echo", '{"text": "hi"}')), reply("It said hi.")])
    model = OpenAICompatibleModel("some-model", client=client)

    run = run_agent(model, [ECHO], "Say hi")

    assert run.answer == "It said hi."
    assert client.requests[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "hi",
    }
    assert (model.usage.requests, model.usage.input_tokens) == (2, 20)
