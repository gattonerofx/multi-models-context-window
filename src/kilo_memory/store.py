"""The local persistence and retrieval layer used by the MCP server.

The implementation deliberately has no runtime dependencies.  It is a small,
portable vector index backed by JSON, alongside a JSON knowledge graph and a
JSONL append-only checkpoint log.  The files are easy to inspect and replace
later with ChromaDB, LanceDB, or an embedding model without changing the MCP
surface.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


EMBEDDING_DIMENSION = 384
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_./:@+-]*", re.IGNORECASE)
_STATUS_ALIASES = {
    "in progress": "in_progress",
    "in-progress": "in_progress",
    "in_progress": "in_progress",
    "complete": "completed",
    "done": "completed",
    "incomplete": "incomplete",
    "to do": "todo",
    "to-do": "todo",
}
_ACTIVE_STATUSES = {"active", "in_progress", "blocked", "paused", "pending", "todo", "incomplete"}
_COMPLETED_STATUSES = {"completed", "complete", "done"}


def utc_now() -> str:
    """Return a sortable, timezone-aware timestamp."""

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def normalize_status(value: str) -> str:
    """Make the status stable while accepting natural language from a model."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError("status must be a non-empty string")
    cleaned = re.sub(r"\s+", " ", value.strip().lower())
    return _STATUS_ALIASES.get(cleaned, cleaned.replace(" ", "_"))


def display_status(value: str) -> str:
    return value.replace("_", " ").title()


def _slug(value: str) -> str:
    result = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return result or "project"


def _project_id(project_root: Path) -> str:
    resolved = str(project_root.resolve())
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:10]
    return f"{_slug(project_root.name)[:32]}-{digest}"


def detect_tech_stack(project_root: Path) -> list[str]:
    """Infer a useful, non-invasive tech stack from well-known project files."""

    checks: list[tuple[str, tuple[str, ...]]] = [
        ("Python", ("pyproject.toml", "setup.py", "requirements.txt", "Pipfile")),
        ("Node.js", ("package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml")),
        ("TypeScript", ("tsconfig.json",)),
        ("Rust", ("Cargo.toml", "Cargo.lock")),
        ("Go", ("go.mod", "go.sum")),
        ("Java", ("pom.xml", "build.gradle", "build.gradle.kts")),
        (".NET", ("*.csproj", "*.sln")),
        ("Docker", ("Dockerfile", "docker-compose.yml", "docker-compose.yaml")),
        ("Terraform", ("main.tf", "terraform.tfstate")),
    ]
    found: list[str] = []
    for label, names in checks:
        for name in names:
            if "*" in name:
                if any(project_root.glob(name)):
                    found.append(label)
                    break
            elif (project_root / name).exists():
                found.append(label)
                break
    return found


def _compact(value: str, max_chars: int) -> str:
    value = " ".join(str(value).split())
    if len(value) <= max_chars:
        return value
    return value[: max_chars - 1].rstrip() + "…"


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _hash_feature(feature: str, dimension: int = EMBEDDING_DIMENSION) -> tuple[int, float]:
    digest = hashlib.sha256(feature.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % dimension
    sign = 1.0 if digest[4] & 1 else -1.0
    return bucket, sign


def embed_text(text: str, dimension: int = EMBEDDING_DIMENSION) -> list[float]:
    """Create a deterministic local embedding without a network/model call.

    Word hashes plus character n-grams give the prototype useful lexical and
    small typo/plural tolerance while keeping the data entirely offline.  The
    vector format is intentionally generic so an Ollama/Transformers adapter
    can replace this function later.
    """

    tokens = [token.lower() for token in _TOKEN_RE.findall(text)]
    values = [0.0] * dimension
    features: list[tuple[str, float]] = []
    for token in tokens:
        features.append((f"w:{token}", 1.0))
        if len(token) >= 4:
            padded = f"^{token}$"
            features.extend((f"c:{padded[index:index + 3]}", 0.35) for index in range(len(padded) - 2))
    for left, right in zip(tokens, tokens[1:]):
        features.append((f"b:{left}|{right}", 0.55))
    for feature, weight in features:
        bucket, sign = _hash_feature(feature, dimension)
        values[bucket] += sign * weight
    norm = math.sqrt(sum(value * value for value in values))
    if norm:
        values = [value / norm for value in values]
    return values


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    size = min(len(left), len(right))
    return sum(left[index] * right[index] for index in range(size))


def _lexical_overlap(query: str, text: str) -> float:
    query_terms = set(token.lower() for token in _TOKEN_RE.findall(query))
    text_terms = set(token.lower() for token in _TOKEN_RE.findall(text))
    if not query_terms:
        return 0.0
    return len(query_terms & text_terms) / len(query_terms)


class MemoryStore:
    """Persist project graph, checkpoints, and local vectors for one project."""

    def __init__(self, data_dir: str | Path | None = None, project_root: str | Path | None = None):
        self.project_root = Path(project_root or os.getcwd()).expanduser().resolve()
        base_dir = Path(data_dir or os.environ.get("KILO_MEMORY_DATA_DIR", "~/.config/kilo-memory")).expanduser()
        # A project-scoped directory prevents two repositories from sharing a
        # graph while retaining one convenient ~/.config/kilo-memory root.
        self.project_id = _project_id(self.project_root)
        self.data_dir = base_dir / "projects" / self.project_id
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.graph_path = self.data_dir / "graph.json"
        self.checkpoints_path = self.data_dir / "checkpoints.jsonl"
        self.vectors_path = self.data_dir / "vectors.json"
        self.snapshot_json_path = self.data_dir / "snapshot.json"
        self.snapshot_md_path = self.data_dir / "snapshot.md"
        self._lock = threading.RLock()
        self._graph = self._load_graph()
        self._ensure_project_node()

    def _initial_graph(self) -> dict[str, Any]:
        now = utc_now()
        return {
            "version": 1,
            "project": {
                "id": self.project_id,
                "name": self.project_root.name or "project",
                "root": str(self.project_root),
                "created_at": now,
                "updated_at": now,
                "tech_stack": detect_tech_stack(self.project_root),
            },
            "nodes": {
                "project": {
                    "id": "project",
                    "label": self.project_root.name or "project",
                    "type": "project",
                    "status": "active",
                    "created_at": now,
                    "updated_at": now,
                    "metadata": {"root": str(self.project_root)},
                }
            },
            "edges": [],
        }

    def _load_graph(self) -> dict[str, Any]:
        if not self.graph_path.exists():
            return self._initial_graph()
        try:
            with self.graph_path.open("r", encoding="utf-8") as handle:
                graph = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot read {self.graph_path}: {exc}") from exc
        if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), dict):
            raise RuntimeError(f"Invalid knowledge graph in {self.graph_path}")
        graph.setdefault("version", 1)
        graph.setdefault("edges", [])
        graph.setdefault("project", {})
        return graph

    def _ensure_project_node(self) -> None:
        project = self._graph.setdefault("project", {})
        project.setdefault("id", self.project_id)
        project.setdefault("name", self.project_root.name or "project")
        project["root"] = str(self.project_root)
        project.setdefault("created_at", utc_now())
        project["tech_stack"] = sorted(set(project.get("tech_stack", [])) | set(detect_tech_stack(self.project_root)))
        project["updated_at"] = utc_now()
        node = self._graph.setdefault("nodes", {}).setdefault("project", {
            "id": "project",
            "label": project["name"],
            "type": "project",
            "status": "active",
            "created_at": project["created_at"],
            "metadata": {},
        })
        node.setdefault("metadata", {})
        node["metadata"]["root"] = str(self.project_root)
        self._write_graph()

    def _write_graph(self) -> None:
        _atomic_write(self.graph_path, json.dumps(self._graph, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    def _load_checkpoints(self) -> list[dict[str, Any]]:
        if not self.checkpoints_path.exists():
            return []
        checkpoints: list[dict[str, Any]] = []
        with self.checkpoints_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    # A partially written final line must not make all history
                    # unavailable. Writes are atomic at the record level, but
                    # this is a safe recovery path for manual edits/crashes.
                    continue
                if isinstance(value, dict):
                    checkpoints.append(value)
        return checkpoints

    def _load_vectors(self) -> list[dict[str, Any]]:
        if not self.vectors_path.exists():
            return []
        try:
            with self.vectors_path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot read {self.vectors_path}: {exc}") from exc
        if isinstance(value, dict) and isinstance(value.get("documents"), list):
            return [item for item in value["documents"] if isinstance(item, dict)]
        return []

    def _write_vectors(self, documents: list[dict[str, Any]]) -> None:
        payload = {"version": 1, "dimension": EMBEDDING_DIMENSION, "documents": documents}
        _atomic_write(self.vectors_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    def _graph_status_nodes(self, statuses: Iterable[str]) -> list[dict[str, Any]]:
        wanted = set(statuses)
        return [
            node for node in self._graph.get("nodes", {}).values()
            if node.get("id") != "project" and node.get("status") in wanted
        ]

    def snapshot(self) -> dict[str, Any]:
        """Build the compact high-level view a newly switched model needs."""

        with self._lock:
            checkpoints = self._load_checkpoints()
            project = self._graph.get("project", {})
            nodes = self._graph.get("nodes", {})
            tech_stack = set(project.get("tech_stack", []))
            for node in nodes.values():
                if node.get("type") in {"technology", "tech", "framework"}:
                    tech_stack.add(str(node.get("label", node.get("id", ""))))
                for item in node.get("metadata", {}).get("tech_stack", []):
                    tech_stack.add(str(item))

            completed = [
                {
                    "id": node.get("id"),
                    "label": _compact(node.get("label", node.get("id", "")), 100),
                    "status": display_status(node.get("status", "completed")),
                }
                for node in self._graph_status_nodes(_COMPLETED_STATUSES)[-8:]
                if node.get("type") != "checkpoint"
            ]
            active = [
                {
                    "id": node.get("id"),
                    "label": _compact(node.get("label", node.get("id", "")), 100),
                    "status": display_status(node.get("status", "active")),
                }
                for node in self._graph_status_nodes(_ACTIVE_STATUSES)[-8:]
                if node.get("type") != "checkpoint"
            ]

            latest = checkpoints[-1] if checkpoints else None
            blocked_checkpoint = next(
                (item for item in reversed(checkpoints) if item.get("status") == "blocked"), None
            )
            blocked_node = next(
                (node for node in reversed(list(nodes.values())) if node.get("status") == "blocked"), None
            )
            if blocked_checkpoint:
                blocker = _compact(
                    f"{blocked_checkpoint.get('summary', '')}. {blocked_checkpoint.get('detailed_logs', '')}",
                    360,
                )
            elif blocked_node:
                blocker = f"{blocked_node.get('label', blocked_node.get('id'))} is blocked."
            elif latest and latest.get("status") in {"in_progress", "paused", "incomplete"}:
                blocker = (
                    f"Work stopped after: {_compact(latest.get('summary', ''), 280)} "
                    f"(status: {display_status(latest.get('status', ''))})."
                )
            else:
                blocker = "None recorded — the project is ready for the next task."

            recent = [
                {
                    "id": item.get("id"),
                    "timestamp": item.get("timestamp"),
                    "status": display_status(item.get("status", "")),
                    "summary": _compact(item.get("summary", ""), 180),
                }
                for item in reversed(checkpoints[-3:])
            ]
            relations: list[dict[str, str]] = []
            for edge in self._graph.get("edges", [])[-6:]:
                source = nodes.get(edge.get("source"), {})
                target = nodes.get(edge.get("target"), {})
                if source and target:
                    relations.append({
                        "from": _compact(source.get("label", edge.get("source", "")), 60),
                        "relation": str(edge.get("relation", "related_to")),
                        "to": _compact(target.get("label", edge.get("target", "")), 60),
                    })

            result = {
                "project": {
                    "id": project.get("id", self.project_id),
                    "name": project.get("name", self.project_root.name),
                    "root": project.get("root", str(self.project_root)),
                },
                "tech_stack": sorted(item for item in tech_stack if item),
                "blocker": blocker,
                "completed_tasks": completed,
                "active_tasks": active,
                "recent_milestones": recent,
                "knowledge_graph": relations,
                "last_checkpoint": {
                    "id": latest.get("id"),
                    "timestamp": latest.get("timestamp"),
                    "status": display_status(latest.get("status", "")),
                    "summary": _compact(latest.get("summary", ""), 280),
                } if latest else None,
                "generated_at": utc_now(),
            }
            self._write_snapshot_files(result)
            return result

    def _write_snapshot_files(self, snapshot: dict[str, Any]) -> None:
        _atomic_write(self.snapshot_json_path, json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n")
        _atomic_write(self.snapshot_md_path, format_snapshot_markdown(snapshot) + "\n")

    def save_checkpoint(self, summary: str, detailed_logs: str, status: str) -> dict[str, Any]:
        """Append a checkpoint, index its raw context, and update the graph."""

        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("summary must be a non-empty string")
        if not isinstance(detailed_logs, str):
            raise ValueError("detailed_logs must be a string")
        normalized = normalize_status(status)
        with self._lock:
            timestamp = utc_now()
            checkpoint_id = f"checkpoint-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:8]}"
            checkpoint = {
                "id": checkpoint_id,
                "timestamp": timestamp,
                "summary": summary.strip(),
                "detailed_logs": detailed_logs,
                "status": normalized,
            }
            with self.checkpoints_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(checkpoint, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

            documents = self._load_vectors()
            documents.append({
                "id": checkpoint_id,
                "text": f"{summary.strip()}\n{detailed_logs}",
                "embedding": embed_text(f"{summary.strip()}\n{detailed_logs}"),
                "metadata": {
                    "kind": "checkpoint",
                    "status": normalized,
                    "timestamp": timestamp,
                    "summary": summary.strip(),
                },
            })
            self._write_vectors(documents)

            self._graph["nodes"][checkpoint_id] = {
                "id": checkpoint_id,
                "label": summary.strip(),
                "type": "checkpoint",
                "status": normalized,
                "created_at": timestamp,
                "updated_at": timestamp,
                "metadata": {"summary": summary.strip()},
            }
            self._graph.setdefault("edges", []).append({
                "source": "project",
                "relation": "has_checkpoint",
                "target": checkpoint_id,
                "created_at": timestamp,
            })
            project = self._graph.setdefault("project", {})
            project["updated_at"] = timestamp
            project["last_checkpoint_id"] = checkpoint_id
            self._write_graph()
            current_snapshot = self.snapshot()
            return {
                "checkpoint_id": checkpoint_id,
                "timestamp": timestamp,
                "status": normalized,
                "stored_files": [
                    str(self.checkpoints_path),
                    str(self.vectors_path),
                    str(self.graph_path),
                ],
                "snapshot": current_snapshot,
            }

    def search(self, semantic_query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Search indexed checkpoint context using local vector similarity."""

        if not isinstance(semantic_query, str) or not semantic_query.strip():
            raise ValueError("semantic_query must be a non-empty string")
        try:
            requested_limit = int(limit)
        except (TypeError, ValueError) as exc:
            raise ValueError("limit must be an integer") from exc
        requested_limit = max(1, min(requested_limit, 20))
        query_vector = embed_text(semantic_query)
        with self._lock:
            documents = self._load_vectors()
            scored: list[tuple[float, dict[str, Any]]] = []
            for document in documents:
                text = str(document.get("text", ""))
                vector = document.get("embedding", [])
                cosine = max(0.0, min(1.0, (_cosine(query_vector, vector) + 1.0) / 2.0))
                lexical = _lexical_overlap(semantic_query, text)
                # Exact terms are particularly valuable for debugging commands,
                # while the vector component handles related phrasing.
                score = 0.75 * cosine + 0.25 * lexical
                scored.append((score, document))
            scored.sort(key=lambda item: (item[0], item[1].get("metadata", {}).get("timestamp", "")), reverse=True)
            results: list[dict[str, Any]] = []
            checkpoints = {item.get("id"): item for item in self._load_checkpoints()}
            for score, document in scored[:requested_limit]:
                metadata = document.get("metadata", {})
                checkpoint = checkpoints.get(document.get("id"), {})
                full_logs = str(checkpoint.get("detailed_logs", ""))
                results.append({
                    "id": document.get("id"),
                    "score": round(score, 4),
                    "timestamp": metadata.get("timestamp", checkpoint.get("timestamp")),
                    "status": metadata.get("status", checkpoint.get("status")),
                    "summary": metadata.get("summary", checkpoint.get("summary", "")),
                    "detailed_logs": full_logs,
                })
            return results

    def update_project_map(self, node_id: str, new_status: str) -> dict[str, Any]:
        """Update a graph node; create a task placeholder for easy first use."""

        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError("node_id must be a non-empty string")
        normalized = normalize_status(new_status)
        node_id = node_id.strip()
        with self._lock:
            timestamp = utc_now()
            node = self._graph["nodes"].get(node_id)
            created = node is None
            if node is None:
                node = {
                    "id": node_id,
                    "label": node_id,
                    "type": "task",
                    "status": normalized,
                    "created_at": timestamp,
                    "metadata": {"created_by": "update_project_map"},
                }
                self._graph["nodes"][node_id] = node
            previous = node.get("status")
            node["status"] = normalized
            node["updated_at"] = timestamp
            self._graph["project"]["updated_at"] = timestamp
            self._write_graph()
            self.snapshot()
            return {
                "node_id": node_id,
                "label": node.get("label", node_id),
                "previous_status": previous,
                "new_status": normalized,
                "created": created,
            }

    def add_node(self, node_id: str, label: str, node_type: str = "task", status: str = "todo", metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Human CLI helper for seeding a richer map before model use."""

        if not node_id.strip() or not label.strip():
            raise ValueError("node_id and label must be non-empty")
        normalized = normalize_status(status)
        with self._lock:
            if node_id in self._graph["nodes"]:
                raise ValueError(f"node already exists: {node_id}")
            timestamp = utc_now()
            node = {
                "id": node_id,
                "label": label.strip(),
                "type": node_type.strip() or "task",
                "status": normalized,
                "created_at": timestamp,
                "updated_at": timestamp,
                "metadata": metadata or {},
            }
            self._graph["nodes"][node_id] = node
            self._graph["project"]["updated_at"] = timestamp
            self._write_graph()
            self.snapshot()
            return node

    def add_edge(self, source: str, relation: str, target: str) -> dict[str, str]:
        if not source.strip() or not relation.strip() or not target.strip():
            raise ValueError("source, relation, and target must be non-empty")
        with self._lock:
            if source not in self._graph["nodes"] or target not in self._graph["nodes"]:
                raise ValueError("both edge endpoints must already exist")
            edge = {"source": source, "relation": relation.strip(), "target": target, "created_at": utc_now()}
            self._graph.setdefault("edges", []).append(edge)
            self._graph["project"]["updated_at"] = edge["created_at"]
            self._write_graph()
            self.snapshot()
            return edge

    def paths(self) -> dict[str, str]:
        return {
            "data_dir": str(self.data_dir),
            "graph": str(self.graph_path),
            "checkpoints": str(self.checkpoints_path),
            "vectors": str(self.vectors_path),
            "snapshot_markdown": str(self.snapshot_md_path),
            "snapshot_json": str(self.snapshot_json_path),
        }


def format_snapshot_markdown(snapshot: dict[str, Any]) -> str:
    """Render the model-facing snapshot and the human-readable fallback."""

    project = snapshot.get("project", {})
    tech = ", ".join(snapshot.get("tech_stack", [])) or "Not detected"
    lines = [
        "# Project Snapshot",
        f"- Project: {project.get('name', 'Unnamed')} ",
        f"- Root: `{project.get('root', '')}`",
        f"- Tech stack: {tech}",
        "",
        "## Current blocker",
        str(snapshot.get("blocker", "None recorded.")),
        "",
        "## Active tasks",
    ]
    active = snapshot.get("active_tasks", [])
    if active:
        lines.extend(f"- `{item.get('id')}` — {item.get('label')} ({item.get('status')})" for item in active)
    else:
        lines.append("- None recorded")
    lines.extend(["", "## Completed tasks"])
    completed = snapshot.get("completed_tasks", [])
    if completed:
        lines.extend(f"- `{item.get('id')}` — {item.get('label')} ({item.get('status')})" for item in completed)
    else:
        lines.append("- None recorded")
    lines.extend(["", "## Recent milestones"])
    recent = snapshot.get("recent_milestones", [])
    if recent:
        lines.extend(f"- {item.get('timestamp', '')} — {item.get('summary')} ({item.get('status')})" for item in recent)
    else:
        lines.append("- None recorded")
    relations = snapshot.get("knowledge_graph", [])
    if relations:
        lines.extend(["", "## Knowledge graph"])
        lines.extend(f"- {item.get('from')} — {item.get('relation')} → {item.get('to')}" for item in relations)
    lines.extend(["", f"_Generated: {snapshot.get('generated_at', '')}_"])
    return "\n".join(lines)
