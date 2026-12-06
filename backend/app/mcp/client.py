"""MCP client wrapper for connecting to the existing SDV MCP server.

This module starts the SDV MCP server as a subprocess, discovers its tools,
and provides a typed interface for LangGraph agents to invoke them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class MCPToolResult:
    """Normalized result from an MCP tool call."""
    success: bool
    data: Any = None
    error: Optional[str] = None
    tool_name: str = ""


@dataclass
class DiscoveredTool:
    """Metadata about a discovered MCP tool."""
    name: str
    description: str
    input_schema: dict


class SDVMCPClient:
    """Client for the existing SDV MCP server.

    Manages the lifecycle of the stdio MCP server process and exposes
    its tools through a simple async interface.
    """

    def __init__(
        self,
        server_dir: Optional[str | Path] = None,
        command: Optional[str] = None,
    ) -> None:
        self.server_dir = Path(server_dir or settings.SDV_MCP_SERVER_DIR)
        # Resolve the MCP server command: prefer uv, fall back to python
        resolved_command = command or settings.SDV_MCP_SERVER_COMMAND
        if not self._command_exists(resolved_command):
            uv_candidates = [
                r"C:\Users\Os\AppData\Roaming\Python\Python314\Scripts\uv.exe",
                r"C:\Users\Os\AppData\Local\Programs\Python\Python314\Scripts\uv.exe",
            ]
            for cand in uv_candidates:
                if Path(cand).exists():
                    resolved_command = cand
                    break
            else:
                resolved_command = "python"
        self.command = resolved_command
        self._session: Optional[ClientSession] = None
        self._stdio_context = None
        self._session_context = None
        self._tools: List[DiscoveredTool] = []
        self._tool_map: Dict[str, str] = {}  # tool_name -> tool_name (identity for now)
        self._initialized: bool = False

    @staticmethod
    def _command_exists(cmd: str) -> bool:
        return shutil.which(cmd) is not None or Path(cmd).exists()

    async def initialize(self) -> List[DiscoveredTool]:
        """Start the MCP server, create a session, and discover tools."""
        if self._initialized:
            return self._tools

        server_params = StdioServerParameters(
            command=self.command,
            args=(
                ["--directory", str(self.server_dir), "run", "server.py"]
                if self.command == "uv" or Path(self.command).name == "uv.exe"
                else ["server.py"]
            ),
            env=None,
            cwd=str(self.server_dir) if self.command != "uv" else None,
        )

        self._stdio_context = stdio_client(server_params)
        read, write = await self._stdio_context.__aenter__()

        self._session_context = ClientSession(read, write)
        self._session = await self._session_context.__aenter__()

        await asyncio.wait_for(self._session.initialize(), timeout=30.0)

        # Discover tools
        response = await self._session.list_tools()
        for tool in response.tools:
            input_schema = getattr(tool, "inputSchema", None) or getattr(
                tool, "input_schema", {}
            )
            discovered = DiscoveredTool(
                name=tool.name,
                description=tool.description or "",
                input_schema=input_schema or {},
            )
            self._tools.append(discovered)
            self._tool_map[tool.name] = tool.name
            logger.info("Discovered MCP tool: %s", tool.name)

        self._initialized = True
        return self._tools

    def list_tools(self) -> List[DiscoveredTool]:
        return list(self._tools)

    def get_tool(self, name: str) -> Optional[DiscoveredTool]:
        for t in self._tools:
            if t.name == name:
                return t
        return None

    async def call_tool(self, name: str, arguments: dict) -> MCPToolResult:
        """Call an MCP tool by name with the given arguments."""
        if not self._initialized or self._session is None:
            return MCPToolResult(
                success=False,
                error="MCP client not initialized. Call initialize() first.",
                tool_name=name,
            )

        try:
            result = await asyncio.wait_for(
                self._session.call_tool(name, arguments), timeout=60.0
            )
            # MCP CallToolResult has .content (list of ContentBlock)
            content = result.content if hasattr(result, "content") else result
            text_parts: List[str] = []
            structured: Any = None

            for block in content:
                if hasattr(block, "text"):
                    text_parts.append(block.text)
                elif hasattr(block, "type") and block.type == "text":
                    text_parts.append(getattr(block, "text", ""))
                # Try to parse JSON from text blocks
            combined = "\n".join(text_parts)

            # Attempt to extract JSON if present
            try:
                structured = json.loads(combined)
            except (json.JSONDecodeError, TypeError):
                structured = combined if combined else None

            return MCPToolResult(
                success=True,
                data=structured,
                tool_name=name,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("MCP tool %s failed", name)
            return MCPToolResult(
                success=False,
                error=str(exc),
                tool_name=name,
            )

    async def close(self) -> None:
        """Close the MCP session and subprocess."""
        try:
            if self._session_context is not None:
                await self._session_context.__aexit__(None, None, None)
        except Exception:  # noqa: BLE001
            pass
        try:
            if self._stdio_context is not None:
                await self._stdio_context.__aexit__(None, None, None)
        except Exception:  # noqa: BLE001
            pass
        self._initialized = False
        self._session = None


# Module-level singleton
_mcp_client: Optional[SDVMCPClient] = None


async def get_mcp_client() -> SDVMCPClient:
    global _mcp_client
    if _mcp_client is None:
        _mcp_client = SDVMCPClient()
        try:
            await asyncio.wait_for(_mcp_client.initialize(), timeout=8.0)
        except Exception:  # noqa: BLE001
            try:
                await _mcp_client.close()
            except Exception:  # noqa: BLE001
                pass
            _mcp_client = None
            raise
    return _mcp_client


async def close_mcp_client() -> None:
    global _mcp_client
    if _mcp_client is not None:
        await _mcp_client.close()
        _mcp_client = None
