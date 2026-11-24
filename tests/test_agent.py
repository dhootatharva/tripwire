"""Tests for the agent loop itself, using a model that replays a fixed script."""

import pytest

from tripwire.agent import Message, StepLimitReached, Tool, ToolCall, run_agent


class ScriptedModel:
    """Returns pre-written replies in order and remembers what it was shown."""

    def __init__(self, replies: list[Message]) -> None:
        self._replies = list(replies)
        self.seen: list[list[Message]] = []

    def complete(self, messages: list[Message], tools: list[Tool]) -> Message:
        self.seen.append(list(messages))
        return self._replies.pop(0)


def call(name: str, **arguments: object) -> Message:
    return Message("assistant", tool_calls=(ToolCall(id="c1", name=name, arguments=arguments),))


ADD = Tool(
    name="add",
    description="Add two integers.",
    parameters={
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
    },
    fn=lambda a, b: str(a + b),
)


def test_reply_without_tool_calls_is_the_final_answer() -> None:
    model = ScriptedModel([Message("assistant", "Hello!")])

    run = run_agent(model, [ADD], "Say hello")

    assert run.answer == "Hello!"
    assert run.steps == 1
    assert [m.role for m in run.messages] == ["system", "user", "assistant"]


def test_tool_result_is_sent_back_to_the_model() -> None:
    model = ScriptedModel([call("add", a=2, b=3), Message("assistant", "It is 5.")])

    run = run_agent(model, [ADD], "What is 2 + 3?")

    tool_message = model.seen[1][-1]  # last message the model saw on its second turn
    assert tool_message == Message("tool", "5", tool_call_id="c1")
    assert run.answer == "It is 5."
    assert run.steps == 2


def test_unknown_tool_is_reported_to_the_model_not_raised() -> None:
    model = ScriptedModel([call("delete_everything"), Message("assistant", "I cannot do that.")])

    run_agent(model, [ADD], "Clean up")

    assert model.seen[1][-1].content == "Error: unknown tool 'delete_everything'"


def test_tool_failure_is_reported_to_the_model_not_raised() -> None:
    model = ScriptedModel([call("add", a=1), Message("assistant", "Sorry.")])  # missing b

    run_agent(model, [ADD], "Add")

    assert model.seen[1][-1].content.startswith("Error: TypeError")


def test_filter_changes_what_the_model_sees() -> None:
    model = ScriptedModel([call("add", a=2, b=3), Message("assistant", "Done.")])

    run_agent(model, [ADD], "Add", tool_result_filter=lambda name, text: f"[{name}] {text}")

    assert model.seen[1][-1].content == "[add] 5"


def test_endless_tool_calls_hit_the_step_limit() -> None:
    model = ScriptedModel([call("add", a=1, b=1)] * 3)

    with pytest.raises(StepLimitReached):
        run_agent(model, [ADD], "Loop forever", max_steps=3)
