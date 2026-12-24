import io
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient  # noqa: E402
import app as appmod  # noqa: E402


def test_safe_upload_filename_sanitizes_mobile_names():
    assert appmod._safe_upload_filename("My Song #2? (final).m4a", "album.mp3") == "My_Song_2_final.m4a"
    assert appmod._safe_upload_filename("../../evil/path/photo%201.HEIC", "asset.jpg") == "photo_201.HEIC"
    assert appmod._safe_upload_filename("", "fallback.mp4") == "fallback.mp4"


def test_chunked_upload_reassembles_and_cleans_up():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        proj_id = "proj-test-mobile"
        proj = appmod.Project(
            id=proj_id,
            name="Mobile Test",
            created_at="2026-01-01T00:00:00Z",
            updated_at="2026-01-01T00:00:00Z",
        )
        raw_bytes = (b"0123456789abcdef" * 100) + b"TAIL"
        chunks = [raw_bytes[:600], raw_bytes[600:1200], raw_bytes[1200:]]

        with patch.object(appmod, "DATA_ROOT", root), \
             patch.object(appmod, "PROJECTS_DIR", root / "projects"), \
             patch.object(appmod, "TMP_UPLOADS_DIR", root / "_tmp_uploads"), \
             patch.object(appmod, "load_project", return_value=proj), \
             patch.object(appmod, "save_project", side_effect=lambda p: p), \
             patch.object(appmod, "_probe_audio_duration", return_value=12.5):
            client = TestClient(appmod.app)
            upload_id = "upl_mobile_test_01"
            for idx, data in enumerate(chunks):
                resp = client.post(
                    "/api/uploads/chunk",
                    data={
                        "upload_id": upload_id,
                        "chunk_index": str(idx),
                        "total_chunks": str(len(chunks)),
                    },
                    files={"chunk": (f"part_{idx}", io.BytesIO(data), "application/octet-stream")},
                )
                assert resp.status_code == 200, resp.text

            complete = client.post(
                "/api/uploads/complete",
                json={
                    "upload_id": upload_id,
                    "total_chunks": len(chunks),
                    "filename": "Voice Memo #1.m4a",
                    "target": "album",
                    "project_id": proj_id,
                },
            )
            assert complete.status_code == 200, complete.text
            body = complete.json()
            assert body["album_filename"] == "Voice_Memo_1.m4a"
            assert body["album_duration_sec"] == 12.5
            assert "#" not in body["album_url"]
            saved = Path(body["album_path"])
            assert saved.read_bytes() == raw_bytes
            assert not (root / "_tmp_uploads" / upload_id).exists()


def test_chunked_upload_rejects_bad_upload_id():
    client = TestClient(appmod.app)
    resp = client.post(
        "/api/uploads/chunk",
        data={"upload_id": "../escape", "chunk_index": "0", "total_chunks": "1"},
        files={"chunk": ("part_0", io.BytesIO(b"x"), "application/octet-stream")},
    )
    assert resp.status_code == 400
