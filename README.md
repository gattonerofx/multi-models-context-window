# Kilo Memory — local MCP session history prototype

A complete, private prototype for overcoming the volatile-memory limitation of
LLMs when a Kilo Code session changes models, reaches an API quota, or crashes.
It implements the four MCP tools in the specification and stores everything on
the local machine:

- **Knowledge graph:** `graph.json` tracks project, tasks, checkpoints, states,
  and relationships.
- **Vector history:** `vectors.json` stores deterministic dense vectors for
  checkpoint text. Search is local and offline; no API key, network call, or
  downloaded model is required.
- **Raw history:** `checkpoints.jsonl` preserves exact summaries and detailed
  terminal logs.
- **Human fallback:** `snapshot.md` and `snapshot.json` are regenerated after
  every write and can be read without an AI client.

The storage format is intentionally simple and inspectable. The embedding
function is a dependency-free feature-hashed local index suitable for a
prototype. It can later be replaced by `bge-small-en-v1.5` through Ollama or
Transformers, or by ChromaDB/LanceDB, without changing the MCP tool contract.

## Requirements

- Python 3.10 or newer
- No runtime dependencies
- No network access

## Install and run

From this repository, the prototype can be run without installation:

```bash
PYTHONPATH=src python -m kilo_memory --project-root . --data-dir ./.kilo-memory init
PYTHONPATH=src python -m kilo_memory --project-root . --data-dir ./.kilo-memory checkpoint \
  --summary "Implemented the memory store" \
  --detailed-logs "Created graph.json, vectors.json, and checkpoints.jsonl." \
  --status completed
PYTHONPATH=src python -m kilo_memory --project-root . --data-dir ./.kilo-memory snapshot
PYTHONPATH=src python -m kilo_memory --project-root . --data-dir ./.kilo-memory search "where is the memory store?"
```

For a normal installation, use an editable install and then the two console
commands become available:

```bash
python -m pip install -e .
kilo-memory --project-root /path/to/project init
kilo-memory-mcp --project-root /path/to/project
```

The default data root is `~/.config/kilo-memory`. Pass `--data-dir` or set
`KILO_MEMORY_DATA_DIR` to choose another location. Each project gets an
isolated directory such as `~/.config/kilo-memory/projects/my-project-<hash>`.
This prevents memory from leaking between repositories.

## MCP / Kilo Code integration

Copy [`kilo.jsonc.example`](kilo.jsonc.example) into the Kilo configuration
used for the project and adjust the path. With an editable install, the
minimal registration is:

```jsonc
{
  "mcpServers": {
    "kilo-memory": {
      "command": "kilo-memory-mcp",
      "args": ["--project-root", "/absolute/path/to/your/project"]
    }
  }
}
```

If the package is not installed, point `command` at `python` and pass
`-m`, `kilo_memory.server`; set `PYTHONPATH` to this checkout's `src`
directory as shown in the example file. The server uses stdin/stdout for
newline-delimited JSON-RPC and sends no logs to stdout, so it is suitable for
an MCP stdio client.

### MCP lifecycle smoke test

This exercises initialization, tool discovery, checkpoint persistence, the
new-model snapshot handshake, semantic history search, and map updates:

```bash
PYTHONPATH=src python - <<'PY'
import json
import os
import subprocess
import tempfile

project = tempfile.mkdtemp(prefix="kilo-project-")
data = tempfile.mkdtemp(prefix="kilo-memory-")
env = {**os.environ, "PYTHONPATH": "src"}
messages = [
    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
        "name": "save_checkpoint",
        "arguments": {"summary": "Docker install is blocked", "detailed_logs": "docker: command not found", "status": "blocked"}
    }},
    {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
        "name": "get_project_snapshot", "arguments": {}
    }},
    {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
        "name": "query_session_history", "arguments": {"semantic_query": "why did Docker fail?"}
    }},
]
wire = "\n".join(json.dumps(message) for message in messages) + "\n"
server = subprocess.run(
    ["python", "-m", "kilo_memory.server", "--project-root", project, "--data-dir", data],
    input=wire, text=True, capture_output=True, env=env, check=True,
)
for line in server.stdout.splitlines():
    print(json.dumps(json.loads(line), indent=2))
PY
```

The client should receive five responses; the notification intentionally has
no response. In Kilo, the model can call `get_project_snapshot()` as its first
action, save milestones after meaningful work, query history when debugging,
and update task state as it progresses.

## MCP tools

| Tool | Required arguments | Result |
| --- | --- | --- |
| `get_project_snapshot()` | none | Condensed project, stack, tasks, milestones, graph relations, and exact last blocker. |
| `save_checkpoint(summary, detailed_logs, status)` | all three strings | Appends raw JSONL, indexes a local vector, creates a graph checkpoint node, and refreshes the fallback snapshot. |
| `query_session_history(semantic_query, limit?)` | query string | Ranked local matches with exact saved detailed logs. `limit` defaults to 5 and is capped at 20. |
| `update_project_map(node_id, new_status)` | both strings | Changes a graph node state. An unknown id creates a task placeholder so a map can be bootstrapped from a model. |

Status values are flexible (`in_progress`, `completed`, `blocked`, `paused`,
`todo`, and natural-language variants are accepted). Checkpoints are append
only, while graph and snapshot writes use atomic replacement to remain
recoverable after a crash.

## CLI helpers

The CLI is useful before an MCP client is connected:

```bash
# Seed entities and relationships for the high-level map
PYTHONPATH=src python -m kilo_memory --project-root . node add feature-a "Feature A" --status in_progress
PYTHONPATH=src python -m kilo_memory --project-root . node add module-b "Module B" --type module --status completed
PYTHONPATH=src python -m kilo_memory --project-root . node edge feature-a depends_on module-b
PYTHONPATH=src python -m kilo_memory --project-root . node update feature-a completed

# Save exact output from a command without putting it in shell history
make test 2>&1 | PYTHONPATH=src python -m kilo_memory --project-root . checkpoint \
  --summary "Ran test suite" --status completed --logs-file -

# Inspect the actual local files
PYTHONPATH=src python -m kilo_memory --project-root . paths
```

Options belong before the subcommand (`--project-root ... snapshot`).

## Test the prototype

The test suite uses only Python's standard library and covers persistence,
vector retrieval, blocker snapshots, graph status transitions, MCP tool
schemas, and the stdio JSON-RPC handshake:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Data and privacy notes

The server reads the configured project root only to identify it and detect
common stack files. It never sends project content over the network. Detailed
logs may contain secrets if a model saves them, so protect the local data
folder using normal filesystem permissions and avoid checkpointing credentials.
The project id is a readable folder slug plus a hash of the absolute project
path; it is not a security boundary.

The prototype does not pretend to provide full language-model understanding:
its local index combines hashed words, character n-grams, and word pairs. This
makes it useful immediately and reliably offline, while keeping the same
`query_session_history` API available for a stronger local embedding backend
in a production deployment.
