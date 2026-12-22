from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("facade_agent", ROOT / "agent" / "facade_agent.py")
assert SPEC and SPEC.loader
facade_agent = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(facade_agent)


class SSHCommandTests(unittest.TestCase):
    def test_vast_forward_is_removed(self):
        actual = facade_agent.normalize_ssh_command(
            "ssh -p 57195 root@79.101.2.169 -L 8080:localhost:8080"
        )
        self.assertEqual(actual, ["ssh", "-T", "-p", "57195", "root@79.101.2.169"])

    def test_identity_and_proxy_options_are_retained(self):
        actual = facade_agent.normalize_ssh_command(
            "ssh -i ~/.ssh/studio -o StrictHostKeyChecking=accept-new -J jump user@render -L9000:localhost:7860"
        )
        self.assertEqual(
            actual,
            ["ssh", "-T", "-i", "~/.ssh/studio", "-o", "StrictHostKeyChecking=accept-new", "-J", "jump", "user@render"],
        )

    def test_remote_command_is_rejected(self):
        with self.assertRaises(facade_agent.FacadeError):
            facade_agent.normalize_ssh_command("ssh root@example.invalid rm -rf /tmp/x")


class ResolverTests(unittest.TestCase):
    def test_project_name_must_be_unambiguous(self):
        client = object.__new__(facade_agent.FacadeClient)
        client.projects = lambda: [
            {"id": "proj-a", "name": "Film"},
            {"id": "proj-b", "name": "Film"},
        ]
        with self.assertRaises(facade_agent.FacadeError):
            client.resolve_project("Film")
        self.assertEqual(client.resolve_project("proj-b")["id"], "proj-b")

    def test_assets_resolve_by_id_or_exact_role(self):
        project = {
            "assets": [
                {"id": "asset-a", "kind": "picture", "role": "Mara", "name": "mara.png"},
                {"id": "asset-b", "kind": "audio", "role": "Mara Voice", "name": "mara.wav"},
            ]
        }
        self.assertEqual(facade_agent.FacadeClient.resolve_assets(project, ["Mara"], "picture"), ["asset-a"])
        self.assertEqual(facade_agent.FacadeClient.resolve_assets(project, ["asset-b"], "audio"), ["asset-b"])

    def test_schema_and_examples_are_valid_json(self):
        schema = json.loads((ROOT / "agent" / "job.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(schema["title"], "Facade Agent Job")
        for name in ("normal", "yolo"):
            example = json.loads((ROOT / "agent" / "examples" / f"{name}.json").read_text(encoding="utf-8"))
            self.assertEqual(example["mode"], name)

    def test_refresh_parser_command_exists(self):
        args = facade_agent.build_parser().parse_args(["refresh"])
        self.assertIs(args.func, facade_agent.command_refresh)

    def test_doctor_uses_comfy_online_flag(self):
        original_profile = facade_agent._profile
        original_client = facade_agent._client
        class FakeClient:
            def get(self, path):
                if path.endswith("capabilities"):
                    return {"protocol_version": 1}
                return {"comfy": {"online": True}, "queue_depth": 0, "active_render": {}, "lora_catalog": []}
        try:
            facade_agent._profile = lambda args: ("test", {})
            facade_agent._client = lambda args: FakeClient()
            result = facade_agent.command_doctor(object())
            self.assertTrue(result["ok"])
        finally:
            facade_agent._profile = original_profile
            facade_agent._client = original_client

    def test_legacy_server_capabilities_are_inferred(self):
        class FakeClient:
            def get(self, path):
                if path.endswith("capabilities"):
                    raise facade_agent.FacadeError("returned non-JSON data")
                return {"comfy": {"online": True}, "lora_catalog": []}

        caps = facade_agent.negotiate_capabilities(FakeClient())
        self.assertEqual(caps["protocol_version"], 1)
        self.assertFalse(caps["server_declared"])


class SubmissionTests(unittest.TestCase):
    def test_yolo_keeps_soundtrack_and_reference_audio_separate(self):
        project = {
            "id": "proj-a",
            "assets": [
                {"id": "pic-a", "kind": "picture", "role": "Mara", "name": "mara.png"},
                {"id": "aud-a", "kind": "audio", "role": "Mara Voice", "name": "mara.wav"},
            ],
            "shots": [],
        }

        class FakeClient:
            def __init__(self):
                self.payload = None

            def resolve_project(self, value):
                return project

            def get(self, path):
                return {"lora_catalog": [{"common_name": "DreamLens", "filename": "h3/dream.safetensors"}]}

            def resolve_lora(self, value, status=None):
                return "h3/dream.safetensors"

            resolve_assets = staticmethod(facade_agent.FacadeClient.resolve_assets)

            def post(self, path, payload, timeout=120):
                self.payload = payload
                return {
                    "shots": [
                        {"id": "shot-a", "yolo_batch_id": "batch-a"},
                        {"id": "shot-b", "yolo_batch_id": "batch-a"},
                    ]
                }

        client = FakeClient()
        result = facade_agent.submit_yolo(
            client,
            {
                "version": 1,
                "mode": "yolo",
                "project": "proj-a",
                "use_soundtrack": False,
                "shots": [
                    {
                        "prompt": "Mara turns toward camera",
                        "references": ["Mara"],
                        "audio_references": ["Mara Voice"],
                        "lora": "DreamLens",
                    }
                ],
            },
        )
        self.assertFalse(client.payload["use_album_slice"])
        self.assertEqual(client.payload["shots"][0]["picture_asset_ids"], ["pic-a"])
        self.assertEqual(client.payload["shots"][0]["audio_asset_ids"], ["aud-a"])
        self.assertEqual(client.payload["shots"][0]["lora_name"], "h3/dream.safetensors")
        self.assertEqual(result["batch_id"], "batch-a")

    def test_submit_rejects_unknown_job_version_before_connecting(self):
        original_read = facade_agent._read_json
        original_client = facade_agent._client
        try:
            facade_agent._read_json = lambda path: {"version": 2, "mode": "normal"}
            facade_agent._client = lambda args: self.fail("client should not be created")
            with self.assertRaises(facade_agent.FacadeError):
                facade_agent.command_submit(type("Args", (), {"job": "x"})())
        finally:
            facade_agent._read_json = original_read
            facade_agent._client = original_client


if __name__ == "__main__":
    unittest.main()
