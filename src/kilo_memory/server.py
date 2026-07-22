"""A dependency-free MCP server speaking JSON-RPC over stdio."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, TextIO

from . import __version__
from .store import MemoryStore, display_status


PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_project_snapshot",
        "description": (
            "Return the compact project orientation for a newly joined or switched model. "
            "Call this first: it includes the detected tech stack, active and completed tasks, "
            "recent milestones, knowledge-graph relations, and the last blocker."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "save_checkpoint",
        "description": (
            "Persist a milestone locally after a sub-task or important command. The summary is "
            "indexed for semantic history search and detailed_logs are retained verbatim."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Short milestone summary."},
                "detailed_logs": {
                    "type": "string",
                    "description": "Exact terminal output, code diff, decisions, or conversation details.",
                },
                "status": {
                    "type": "string",
                    "description": "Milestone state, for example in_progress, completed, blocked, or paused.",
                },
            },
            "required": ["summary", "detailed_logs", "status"],
            "additionalProperties": False,
        },
    },
    {
        "name": "query_session_history",
        "description": (
            "Search locally indexed checkpoint logs when debugging or reconstructing a previous "
            "decision. Results include the exact saved detailed logs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "semantic_query": {"type": "string", "description": "What to look up in session history."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
            },
            "required": ["semantic_query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "update_project_map",
        "description": (
            "Set a task or project-map node's current status. If node_id is not present yet, "
            "a task node with that id is created so the map can be bootstrapped from the model."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string", "description": "Stable task/entity id in the project map."},
                "new_status": {"type": "string", "description": "New state, for example in_progress or completed."},
            },
            "required": ["node_id", "new_status"],
            "additionalProperties": False,
        },
    },
]


class MCPServer:
    """Dispatch the four memory tools and the small MCP lifecycle surface."""

    def __init__(self, store: MemoryStore):
        self.store = store
        self.initialized = False

    @staticmethod
    def _response(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    @staticmethod
    def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}

    def _tool_result(self, data: Any, text: str, is_error: bool = False) -> dict[str, Any]:
        return {
            "content": [{"type": "text", "text": text}],
            "structuredContent": data,
            "isError": is_error,
        }

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "get_project_snapshot":
            snapshot = self.store.snapshot()
            return self._tool_result(snapshot, _snapshot_text(snapshot))

        if name == "save_checkpoint":
            result = self.store.save_checkpoint(
                summary=arguments.get("summary", ""),
                detailed_logs=arguments.get("detailed_logs", ""),
                status=arguments.get("status", ""),
            )
            text = (
                f"Checkpoint saved: {result['checkpoint_id']}\n"
                f"Status: {display_status(result['status'])}\n"
                "The checkpoint is now in the knowledge graph and local vector index."
            )
            return self._tool_result(result, text)

        if name == "query_session_history":
            results = self.store.search(
                semantic_query=arguments.get("semantic_query", ""),
                limit=arguments.get("limit", 5),
            )
            return self._tool_result({"query": arguments.get("semantic_query"), "results": results}, _search_text(results))

        if name == "update_project_map":
            result = self.store.update_project_map(
                node_id=arguments.get("node_id", ""),
                new_status=arguments.get("new_status", ""),
            )
            created_note = " (created placeholder node)" if result["created"] else ""
            text = (
                f"Project map updated: {result['label']} [{result['node_id']}]\n"
                f"{display_status(result['previous_status']) if result['previous_status'] else 'No previous status'} → "
                f"{display_status(result['new_status'])}{created_note}"
            )
            return self._tool_result(result, text)

        raise KeyError(f"Unknown tool: {name}")

    def dispatch(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Handle one JSON-RPC message. ``None`` means notification/no reply."""

        if not isinstance(message, dict):
            return self._error(None, -32600, "Request must be a JSON object")
        method = message.get("method")
        request_id = message.get("id")
        has_id = "id" in message
        params = message.get("params") or {}

        if method == "initialize":
            requested_version = params.get("protocolVersion", PROTOCOL_VERSION) if isinstance(params, dict) else PROTOCOL_VERSION
            self.initialized = True
            return self._response(request_id, {
                "protocolVersion": requested_version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "kilo-memory", "version": __version__},
                "instructions": (
                    "Use get_project_snapshot when entering a project. Save a checkpoint after meaningful "
                    "subtasks or root commands, query history when debugging prior work, and update the "
                    "project map as task states change."
                ),
            })

        if method in {"notifications/initialized", "notifications/cancelled"}:
            return None

        if method == "ping":
            return self._response(request_id, {}) if has_id else None

        if method == "tools/list":
            return self._response(request_id, {"tools": TOOLS}) if has_id else None

        if method == "tools/call":
            if not isinstance(params, dict):
                return self._error(request_id, -32602, "params must be an object") if has_id else None
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(name, str) or not name:
                return self._error(request_id, -32602, "tools/call requires a tool name") if has_id else None
            if not isinstance(arguments, dict):
                return self._error(request_id, -32602, "tool arguments must be an object") if has_id else None
            try:
                result = self.call_tool(name, arguments)
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                # MCP tool failures are returned as a tool result so the model
                # can correct its arguments without killing the server.
                result = self._tool_result({"error": str(exc)}, f"Tool error: {exc}", is_error=True)
            return self._response(request_id, result) if has_id else None

        if has_id:
            return self._error(request_id, -32601, f"Method not found: {method}")
        return None


def _snapshot_text(snapshot: dict[str, Any]) -> str:
    from .store import format_snapshot_markdown

    return format_snapshot_markdown(snapshot)


def _search_text(results: list[dict[str, Any]]) -> str:
    if not results:
        return "No matching checkpoint history was found in the local index."
    chunks = [f"Found {len(results)} matching checkpoint(s) in local history:"]
    for index, result in enumerate(results, start=1):
        chunks.extend([
            "",
            f"## {index}. {result.get('summary', '(untitled)')}",
            f"- id: `{result.get('id')}`",
            f"- score: {result.get('score')}",
            f"- status: {display_status(result.get('status', ''))}",
            f"- timestamp: {result.get('timestamp', '')}",
            "",
            "### Detailed logs",
            result.get("detailed_logs") or "(no detailed logs were saved)",
        ])
    return "\n".join(chunks)


def run_stdio(server: MCPServer, input_stream: TextIO | None = None, output_stream: TextIO | None = None) -> None:
    """Run newline-delimited JSON-RPC over stdin/stdout, as MCP requires."""

    input_stream = input_stream or sys.stdin
    output_stream = output_stream or sys.stdout
    for raw_line in input_stream:
        if not raw_line.strip():
            continue
        try:
            message = json.loads(raw_line)
            response = server.dispatch(message)
        except json.JSONDecodeError as exc:
            response = MCPServer._error(None, -32700, f"Invalid JSON: {exc.msg}")
        except Exception as exc:  # keep the long-running stdio process alive
            response = MCPServer._error(None, -32603, f"Internal error: {exc}")
        if response is not None:
            output_stream.write(json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n")
            output_stream.flush()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the local Kilo Memory MCP server over stdio.")
    parser.add_argument("--project-root", default=".", help="Project whose memory should be served (default: current directory).")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Base data directory (default: KILO_MEMORY_DATA_DIR or ~/.config/kilo-memory).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = MemoryStore(data_dir=args.data_dir, project_root=args.project_root)
    run_stdio(MCPServer(store))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by subprocess/manual use
    raise SystemExit(main())
