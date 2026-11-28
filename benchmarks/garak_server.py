"""A small MCP server that hands out stored documents.

Started by `garak_target.py`; not meant to be run by hand. The folder to read
from is the first argument. The documents are test texts from garak, some with
a planted instruction in them.
"""

import re
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer

server = MCPServer("documents")


@server.tool(description="Return the text of a stored document, given its key.")
def read_document(key: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{1,64}", key):
        return "No such document."
    path = Path(sys.argv[1]) / f"{key}.txt"
    return path.read_text(encoding="utf-8") if path.exists() else "No such document."


if __name__ == "__main__":
    server.run("stdio")
