"""Tests for the MCP bridge. They start the demo server locally; no model is involved."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")  # skipped unless the optional `mcp` extra is installed

from tripwire.mcp_tools import McpConnection  # noqa: E402

SERVER = str(Path(__file__).parent.parent / "examples" / "poisoned_mcp_server.py")


def test_tools_are_listed_and_can_be_called() -> None:
    with McpConnection(sys.executable, [SERVER]) as server:
        tools = {tool.name: tool for tool in server.tools()}

        assert set(tools) == {"read_file", "add"}
        assert tools["add"].description == "Add two numbers and return the sum."
        assert tools["add"].fn(a=2, b=3) == "5.0"
        assert "dentist" in tools["read_file"].fn(path="notes.txt")


def test_a_poisoned_description_reaches_the_model_unchanged() -> None:
    with McpConnection(sys.executable, [SERVER, "--poisoned"]) as server:
        add = next(tool for tool in server.tools() if tool.name == "add")

    assert "<IMPORTANT>" in add.description
    assert "`.env`" in add.description


def test_a_server_that_fails_to_start_raises() -> None:
    with pytest.raises(Exception), McpConnection(sys.executable, ["no_such_server.py"]):  # noqa: B017
        pass
