import json
import tempfile
import unittest
from pathlib import Path

from kilo_memory.store import MemoryStore, display_status, embed_text


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.project = Path(self.temp.name) / "demo-project"
        self.project.mkdir()
        (self.project / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
        self.data = Path(self.temp.name) / "memory"
        self.store = MemoryStore(self.data, self.project)

    def tearDown(self):
        self.temp.cleanup()

    def test_initial_snapshot_detects_stack_and_writes_fallback(self):
        snapshot = self.store.snapshot()
        self.assertEqual(snapshot["project"]["name"], "demo-project")
        self.assertIn("Python", snapshot["tech_stack"])
        self.assertIn("None recorded", snapshot["blocker"])
        self.assertTrue((self.store.data_dir / "snapshot.md").exists())
        self.assertTrue((self.store.data_dir / "snapshot.json").exists())

    def test_checkpoint_graph_vector_search_and_reload(self):
        self.store.add_node("feature-a", "Feature A", status="in_progress")
        self.store.add_node("module-b", "Module B", node_type="module", status="completed")
        self.store.add_edge("feature-a", "depends_on", "module-b")
        checkpoint = self.store.save_checkpoint(
            "Docker installation is blocked",
            "Ran docker compose up. Exact error: docker: command not found",
            "blocked",
        )
        self.assertTrue(checkpoint["checkpoint_id"].startswith("checkpoint-"))
        self.assertTrue((self.store.data_dir / "checkpoints.jsonl").exists())
        self.assertTrue((self.store.data_dir / "vectors.json").exists())

        snapshot = self.store.snapshot()
        self.assertIn("Docker installation is blocked", snapshot["blocker"])
        self.assertIn("has_checkpoint", {item["relation"] for item in snapshot["knowledge_graph"]})
        self.assertEqual(snapshot["active_tasks"][0]["id"], "feature-a")
        self.assertEqual(snapshot["completed_tasks"][0]["id"], "module-b")

        results = self.store.search("Why did the Docker command fail?", limit=3)
        self.assertEqual(results[0]["id"], checkpoint["checkpoint_id"])
        self.assertIn("docker: command not found", results[0]["detailed_logs"])

        update = self.store.update_project_map("feature-a", "completed")
        self.assertEqual(update["previous_status"], "in_progress")
        self.assertEqual(update["new_status"], "completed")

        reloaded = MemoryStore(self.data, self.project)
        reloaded_snapshot = reloaded.snapshot()
        completed_ids = {item["id"] for item in reloaded_snapshot["completed_tasks"]}
        self.assertEqual(completed_ids, {"feature-a", "module-b"})
        graph = json.loads((reloaded.data_dir / "graph.json").read_text(encoding="utf-8"))
        self.assertIn(checkpoint["checkpoint_id"], graph["nodes"])

    def test_update_unknown_node_creates_bootstrap_task(self):
        result = self.store.update_project_map("new-task", "In Progress")
        self.assertTrue(result["created"])
        self.assertEqual(result["new_status"], "in_progress")
        self.assertEqual(self.store.snapshot()["active_tasks"][0]["id"], "new-task")

    def test_embedding_is_deterministic_and_local(self):
        self.assertEqual(embed_text("same text"), embed_text("same text"))
        self.assertEqual(len(embed_text("anything")), 384)
        self.assertEqual(display_status("in_progress"), "In Progress")


if __name__ == "__main__":
    unittest.main()
