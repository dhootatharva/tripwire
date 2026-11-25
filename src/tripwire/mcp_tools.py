"""Use the tools of an MCP server in the agent loop.

MCP (Model Context Protocol) is the standard way agents get tools from other
programs. A server announces its tools: a name, a description and a JSON Schema
for the arguments. The agent's host copies those into the model's context and
forwards the model's tool calls to the server.

Two things the server sends therefore reach the model:

    tool descriptions   sent once, when the tools are listed
    tool results        sent on every call

Both are written by whoever runs the server. Text planted in a description is
called tool poisoning. It is worse than a poisoned result in one way: the model
reads it before the user has asked for anything, and on every single request.

The MCP SDK is asynchronous and the loop in `agent.py` is not, so this class runs
the connection on a background thread and hands the loop ordinary functions.

Needs the optional dependency: pip install -e ".[mcp]"
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from tripwire.agent import Tool


class McpConnection:
    """A running MCP server, started as a subprocess and spoken to over stdin/stdout.

    Use it as a context manager so the server is always shut down:

        with McpConnection("python", ["my_server.py"]) as server:
            run_agent(model, server.tools(), "...")
    """

    def __init__(self, command: str, args: list[str]) -> None:
        self._command, self._args = command, args
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._client: Any = None
        self._closing: asyncio.Event | None = None
        self._session: Any = None  # the background task that holds the connection open

    def __enter__(self) -> McpConnection:
        self._thread.start()
        ready = asyncio.run_coroutine_threadsafe(self._open(), self._loop)
        ready.result(timeout=30)
        return self

    def __exit__(self, *_: object) -> None:
        self._loop.call_soon_threadsafe(self._closing.set)
        asyncio.run_coroutine_threadsafe(self._wait_closed(), self._loop).result(timeout=30)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)

    def tools(self) -> list[Tool]:
        """The server's tools, in the shape the agent loop expects.

        The name, description and schema are passed through exactly as the server
        sent them. Nothing checks them, which is how most MCP hosts behave today.
        """
        listed = self._run(self._client.list_tools())
        return [
            Tool(
                name=tool.name,
                description=tool.description or "",
                parameters=tool.input_schema,
                fn=self._caller(tool.name),
            )
            for tool in listed.tools
        ]

    def _caller(self, name: str):
        def call(**arguments: Any) -> str:
            result = self._run(self._client.call_tool(name, arguments))
            # A result is a list of content blocks; the loop wants one string.
            return "\n".join(block.text for block in result.content if block.type == "text")

        return call

    def _run(self, coroutine: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result(timeout=60)

    async def _open(self) -> None:
        self._closing = asyncio.Event()
        connected = asyncio.Event()
        self._session = asyncio.create_task(self._hold_open(connected))
        # Wait until the server is connected, or until starting it has failed.
        waiter = asyncio.create_task(connected.wait())
        await asyncio.wait({waiter, self._session}, return_when=asyncio.FIRST_COMPLETED)
        if self._session.done():
            waiter.cancel()
            self._session.result()  # raises the reason the server did not start

    async def _hold_open(self, connected: asyncio.Event) -> None:
        # The SDK's connection must be opened and closed by the same task, so one
        # task holds it for the connection's whole life.
        from mcp import Client, StdioServerParameters

        server = StdioServerParameters(command=self._command, args=self._args)
        async with Client(server) as client:
            self._client = client
            connected.set()
            await self._closing.wait()

    async def _wait_closed(self) -> None:
        await self._session
