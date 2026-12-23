import asyncio
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import app  # noqa: E402
from models import Shot  # noqa: E402


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeCivitaiClient:
    requests = []

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def get(self, url, headers=None):
        self.requests.append((url, headers or {}))
        if "/models/123" in url:
            return FakeResponse({"modelVersions": [{"id": 456}]})
        if "/model-versions/456" in url:
            return FakeResponse({
                "name": "Cinematic v2",
                "model": {"name": "Dream Lens"},
                "files": [
                    {"id": 9, "name": "dream-lens-v2.safetensors", "primary": True},
                ],
            })
        raise AssertionError(f"Unexpected URL: {url}")


class CivitaiLoraTests(unittest.TestCase):
    def test_older_shots_gain_empty_persisted_user_prompt(self):
        shot = Shot(id="shot-old", index=1)
        self.assertEqual(shot.user_prompt, "")

    def test_health_probe_reports_backend_readiness(self):
        self.assertEqual(app.api_health(), {"status": "ok", "service": "facade-studios"})

    def test_safe_filename_blocks_paths_and_normalizes_spaces(self):
        self.assertEqual(
            app._safe_lora_filename("../../My Cinematic LoRA.safetensors"),
            "My-Cinematic-LoRA.safetensors",
        )

    def test_token_is_added_once(self):
        source = "https://civitai.com/api/download/models/456?fileId=9&token=existing"
        self.assertEqual(app._url_with_token(source, "replacement"), source)

    def test_model_page_resolves_primary_file_metadata_and_mirrors(self):
        FakeCivitaiClient.requests = []
        with patch.object(app.httpx, "AsyncClient", FakeCivitaiClient), patch.dict(
            os.environ,
            {
                "CIVITAI_TOKEN": "private-token",
                "CIVITAI_API_TOKEN": "private-token",
                "CIVITAI_API_KEY": "private-token",
            },
            clear=False,
        ):
            candidates, filename, headers, kind, display = asyncio.run(
                app._resolve_lora_download_urls("https://civitai.com/models/123/dream-lens")
            )
        self.assertEqual(kind, "civitai")
        self.assertEqual(filename, "dream-lens-v2.safetensors")
        self.assertEqual(display, "Dream Lens - Cinematic v2")
        self.assertIn("/api/download/models/456?fileId=9&token=private-token", candidates[0])
        self.assertEqual(len(candidates), 3)
        self.assertEqual(headers["Authorization"], "Bearer private-token")
        self.assertTrue(all(request_headers.get("Authorization") == "Bearer private-token" for _, request_headers in FakeCivitaiClient.requests))


if __name__ == "__main__":
    unittest.main()
