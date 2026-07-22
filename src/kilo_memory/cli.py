"""Human-facing CLI for inspecting and seeding the local memory store."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .store import MemoryStore, format_snapshot_markdown


def _json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kilo-memory",
        description="Inspect the private local memory used by the Kilo Memory MCP server.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--project-root", default=".", help="Project directory (default: current directory).")
    parser.add_argument("--data-dir", default=None, help="Base store directory (default: ~/.config/kilo-memory).")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Create the project store and human-readable snapshot.")
    sub.add_parser("snapshot", help="Print the current condensed project snapshot.")
    paths = sub.add_parser("paths", help="Print the local files used by this project.")

    checkpoint = sub.add_parser("checkpoint", help="Save a milestone without an MCP client.")
    checkpoint.add_argument("--summary", required=True)
    checkpoint.add_argument("--status", default="completed")
    checkpoint.add_argument("--detailed-logs", default="", help="Exact logs supplied inline.")
    checkpoint.add_argument("--logs-file", help="Read exact logs from a UTF-8 file; use - for stdin.")

    search = sub.add_parser("search", help="Search saved checkpoints locally.")
    search.add_argument("query", nargs="+", help="Words or a natural-language history query.")
    search.add_argument("--limit", type=int, default=5)

    node = sub.add_parser("node", help="Seed or update knowledge-graph nodes and edges.")
    node_sub = node.add_subparsers(dest="node_command", required=True)
    add = node_sub.add_parser("add", help="Add a node to the project map.")
    add.add_argument("node_id")
    add.add_argument("label")
    add.add_argument("--type", default="task")
    add.add_argument("--status", default="todo")
    update = node_sub.add_parser("update", help="Change a node status.")
    update.add_argument("node_id")
    update.add_argument("new_status")
    edge = node_sub.add_parser("edge", help="Connect two existing nodes.")
    edge.add_argument("source")
    edge.add_argument("relation")
    edge.add_argument("target")

    serve = sub.add_parser("serve", help="Run the MCP stdio server (normally use kilo-memory-mcp).")
    # The command is intentionally present for discoverability. It is handled
    # without recursively invoking a process below.
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        store = MemoryStore(data_dir=args.data_dir, project_root=args.project_root)
        if args.command == "init":
            snapshot = store.snapshot()
            print(f"Initialized local memory for {snapshot['project']['name']}.")
            print(f"Data: {store.data_dir}")
            print(format_snapshot_markdown(snapshot))
            return 0
        if args.command == "snapshot":
            print(format_snapshot_markdown(store.snapshot()))
            return 0
        if args.command == "paths":
            _json(store.paths())
            return 0
        if args.command == "checkpoint":
            logs = args.detailed_logs
            if args.logs_file:
                if args.logs_file == "-":
                    logs = sys.stdin.read()
                else:
                    logs = Path(args.logs_file).read_text(encoding="utf-8")
            _json(store.save_checkpoint(args.summary, logs, args.status))
            return 0
        if args.command == "search":
            _json(store.search(" ".join(args.query), args.limit))
            return 0
        if args.command == "node":
            if args.node_command == "add":
                _json(store.add_node(args.node_id, args.label, args.type, args.status))
            elif args.node_command == "update":
                _json(store.update_project_map(args.node_id, args.new_status))
            elif args.node_command == "edge":
                _json(store.add_edge(args.source, args.relation, args.target))
            return 0
        if args.command == "serve":
            from .server import MCPServer, run_stdio

            run_stdio(MCPServer(store))
            return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"kilo-memory: {exc}", file=sys.stderr)
        return 1
    parser.error("unknown command")
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
