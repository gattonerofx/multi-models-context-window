# Overcoming the "Volatile Memory" Limitation of LLMs

Designing a feature like an **interactive session history** is an excellent way
to overcome the "volatile memory" limitation of Large Language Models (LLMs) —
especially when switching between models or hitting API quotas.

The ideal architecture for **Kilo Code** is a **local MCP (Model Context
Protocol) Server** powered by a local **Vector DB** and a **Knowledge Graph**.
This keeps data 100% private, runs entirely on your machine, and seamlessly
exposes your project's state to any AI model you plug into the terminal.

---

## 🏛️ Core Architecture — The 2-Tier Memory

To let the AI get a quick summary (low token usage) while still being able to
drill down into past details, the local database should split data into two
layers.

### High-Level Layer — Knowledge Graph

Tracks project entities and their current state, for example:

- `[Feature A] -> depends on -> [Module B]`
- `[Task X] -> status -> [Incomplete]`

This gives a new model the **big picture** instantly.

### Low-Level Layer — Local Vector DB

Stores raw terminal outputs, precise code diffs, and exact conversation turns
using local embeddings (via **ChromaDB** or **LanceDB**). This layer is queried
only when the model needs deep context.

---

## 🛠️ The 4 Essential MCP Tools

The custom MCP server exposes specific functions (tools) that Kilo Code's
active model can execute autonomously.

### 1. `get_project_snapshot()`

- **When:** Executed immediately by a new model upon entering the session.
- **Returns:** A highly condensed summary of completed tasks, tech stack, and
  the exact blocker where the last model stopped.

### 2. `save_checkpoint(summary, detailed_logs, status)`

- **When:** Executed automatically by the model after completing a sub-task or
  running a critical root command.
- **What it does:** Commits the current milestone to the local graph and logs.

### 3. `query_session_history(semantic_query)`

- **When:** Used when a model hits an error or needs to understand a choice
  made by a previous model.
- **What it does:** Searches the local Vector DB for past context — for example,
  *"Find why Docker installation failed 10 minutes ago."*

### 4. `update_project_map(node_id, new_status)`

- **When:** Used to dynamically shift tasks from `In Progress` to `Completed`.

---

## 🔄 The Switching Workflow

Here is how the interaction flows smoothly when a model runs out of quota.

```text
[Model A (Active)] ──(Saves Checkpoint via MCP)──> [Local MCP Server]
       │                                                   ▲
(Hits Quota Limit)                                         │
       ▼                                                   │
[Model B (New)] ─────(Runs get_project_snapshot)───────────┘
       │
       ▼
[Resumes Task Flawlessly with Full Context]
```

### Continuous Updates

Model A works and periodically logs checkpoints locally.

### The Handshake

Model A hits a quota limit. You switch to Model B inside Kilo Code.

### Instant Onboarding

Model B's first action is calling `get_project_snapshot()`. In under 500
tokens, it knows exactly where it stands and resumes the task without
restarting the conversation.

---

## 💻 Practical Implementation Tips

### 100% Local Embeddings

To save API costs, use a lightweight, local embedding model like
`bge-small-en-v1.5` via **Ollama** or **Transformers.js** directly inside your
MCP server to vectorize data.

### Human-Readable Fallback

Program the server to dump snapshots into structured Markdown or JSONC files
inside a local directory (e.g., `~/.config/kilo-memory/`). This lets you open
and read the project history manually anytime you want.

### Kilo Integration

You simply register your new local server path inside your main `kilo.jsonc`
file under the `mcpServers` block.

---

## ✅ At a Glance

| Tool | Purpose | Triggered By |
| --- | --- | --- |
| `get_project_snapshot()` | Quick orientation for any new model | New model on session start |
| `save_checkpoint(...)` | Persist milestones across crashes / quota switches | Model after sub-task / root command |
| `query_session_history(...)` | Deep lookback into past terminal output / code / history | Model when debugging previous decisions |
| `update_project_map(...)` | Shift task state (`In Progress` → `Completed`) | Model when work completes |

| Layer | Backing Store | Token Cost | Use Case |
| --- | --- | --- | --- |
| Knowledge Graph | Local knowledge graph (e.g. Neo4j / Kùzu property graph, or an RDF triple store) | Very low | Big-picture orientation |
| Vector DB | ChromaDB / LanceDB | Higher (only on demand) | Drill-down retrieval |
