import io
import json
import tempfile
import unittest
from pathlib import Path

from kilo_memory.server import MCPServer, run_stdio
from kilo_memory.store import MemoryStore


class MCPServerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        project = Path(self.temp.name) / "project"
        project.mkdir()
        self.server = MCPServer(MemoryStore(Path(self.temp.name) / "data", project))

    def tearDown(self):
        self.temp.cleanup()

    def test_tools_and_tool_calls(self):
        initialized = self.server.dispatch({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        })
        self.assertEqual(initialized["result"]["serverInfo"]["name"], "kilo-memory")
        listed = self.server.dispatch({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = {tool["name"] for tool in listed["result"]["tools"]}
        self.assertEqual(names, {
            "get_project_snapshot",
            "save_checkpoint",
            "query_session_history",
            "update_project_map",
        })

        saved = self.server.dispatch({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "save_checkpoint",
                "arguments": {
                    "summary": "Implemented server",
                    "detailed_logs": "All four tools are exposed over stdio.",
                    "status": "completed",
                },
            },
        })
        self.assertFalse(saved["result"]["isError"])
        self.assertIn("Checkpoint saved", saved["result"]["content"][0]["text"])

        snapshot = self.server.dispatch({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "get_project_snapshot", "arguments": {}},
        })
        self.assertIn("Implemented server", snapshot["result"]["content"][0]["text"])
        self.assertIn("generated_at", snapshot["result"]["structuredContent"])

        invalid = self.server.dispatch({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "save_checkpoint", "arguments": {"status": "blocked"}},
        })
        self.assertTrue(invalid["result"]["isError"])

    def test_stdio_ignores_notifications_and_returns_json_lines(self):
        incoming = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            json.dumps({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "update_project_map", "arguments": {"node_id": "task-x", "new_status": "completed"}},
            }),
        ]) + "\n"
        output = io.StringIO()
        run_stdio(self.server, io.StringIO(incoming), output)
        responses = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([response["id"] for response in responses], [1, 2, 3])
        self.assertEqual(len(responses[1]["result"]["tools"]), 4)
        self.assertTrue(responses[2]["result"]["structuredContent"]["created"])


if __name__ == "__main__":
    unittest.main()
