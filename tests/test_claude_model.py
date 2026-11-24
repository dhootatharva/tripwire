"""Tests for the Claude adapter. They use a fake client, so nothing is sent or billed."""

from types import SimpleNamespace

import pytest

from tripwire.agent import Message, Tool, ToolCall, run_agent
from tripwire.claude_model import (
    ClaudeModel,
    ModelStoppedEarly,
    from_claude_response,
    to_claude_messages,
    to_claude_tool,
)

ECHO = Tool(
    name="echo",
    description="Repeat the text.",
    parameters={"type": "object", "properties": {"text": {"type": "string"}}},
    fn=lambda text: text,
)


def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def tool_use_block(id: str, name: str, **input: object) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=id, name=name, input=input)


def response(*blocks: SimpleNamespace, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=list(blocks),
        stop_reason=stop_reason,
        stop_details=None,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


class FakeClient:
    """Stands in for the SDK client: replays responses and records each request."""

    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = list(responses)
        self.requests: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **request: object) -> SimpleNamespace:
        self.requests.append(request)
        return self._responses.pop(0)


def test_system_prompt_is_pulled_out_of_the_message_list() -> None:
    system, conversation = to_claude_messages(
        [Message("system", "Be brief."), Message("user", "Hi")]
    )

    assert system == "Be brief."
    assert conversation == [{"role": "user", "content": "Hi"}]


def test_tool_results_for_one_turn_share_a_single_user_message() -> None:
    calls = (ToolCall("a", "echo", {"text": "1"}), ToolCall("b", "echo", {"text": "2"}))
    _, conversation = to_claude_messages(
        [
            Message("user", "Go"),
            Message("assistant", tool_calls=calls),
            Message("tool", "1", tool_call_id="a"),
            Message("tool", "2", tool_call_id="b"),
        ]
    )

    assert [entry["role"] for entry in conversation] == ["user", "assistant", "user"]
    assert conversation[1]["content"] == [
        {"type": "tool_use", "id": "a", "name": "echo", "input": {"text": "1"}},
        {"type": "tool_use", "id": "b", "name": "echo", "input": {"text": "2"}},
    ]
    assert conversation[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "a", "content": "1"},
        {"type": "tool_result", "tool_use_id": "b", "content": "2"},
    ]


def test_tool_is_described_without_its_python_function() -> None:
    assert to_claude_tool(ECHO) == {
        "name": "echo",
        "description": "Repeat the text.",
        "input_schema": ECHO.parameters,
    }


def test_response_blocks_become_text_and_tool_calls() -> None:
    reply = from_claude_response(
        response(text_block("Checking."), tool_use_block("t1", "echo", text="hi"))
    )

    assert reply.content == "Checking."
    assert reply.tool_calls == (ToolCall("t1", "echo", {"text": "hi"}),)


def test_original_blocks_are_replayed_unchanged_on_the_next_step() -> None:
    blocks = [
        SimpleNamespace(type="thinking", thinking=""),
        tool_use_block("t1", "echo", text="hi"),
    ]
    reply = from_claude_response(response(*blocks))

    _, conversation = to_claude_messages([Message("user", "Go"), reply])

    assert conversation[1]["content"] is reply.provider_data
    assert conversation[1]["content"] == blocks


def test_refusal_becomes_the_final_answer() -> None:
    refused = response(stop_reason="refusal")
    refused.stop_details = SimpleNamespace(category="cyber")

    reply = from_claude_response(refused)

    assert reply.tool_calls == ()
    assert "declined" in reply.content and "cyber" in reply.content


def test_cut_off_reply_raises() -> None:
    with pytest.raises(ModelStoppedEarly):
        from_claude_response(response(text_block("partial"), stop_reason="max_tokens"))


def test_adapter_drives_the_agent_loop_end_to_end() -> None:
    client = FakeClient(
        [
            response(tool_use_block("t1", "echo", text="hello"), stop_reason="tool_use"),
            response(text_block("The tool said hello.")),
        ]
    )
    model = ClaudeModel("claude-opus-5-5", client=client)

    run = run_agent(model, [ECHO], "Echo hello")

    assert run.answer == "The tool said hello."
    assert client.requests[0]["model"] == "claude-opus-5-5"
    second = client.requests[1]["messages"]
    assert second[-1] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "hello"}],
    }
    assert (model.usage.requests, model.usage.input_tokens, model.usage.output_tokens) == (
        2,
        20,
        10,
    )
