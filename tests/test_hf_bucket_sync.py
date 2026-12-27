import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from huggingface_hub._buckets import BucketFile, sync_bucket_internal
from huggingface_hub.errors import BucketNotFoundError


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from hf_bucket_sync import bucket_uri, download_tree, two_way_sync_tree, upload_tree


class FakeBucketApi:
    """In-memory bucket backend exercised through the real huggingface_hub sync engine."""

    def __init__(self, *, existing_buckets: set[str] | None = None):
        self.buckets: dict[str, dict[str, tuple[bytes, float]]] = {}
        for bucket_id in existing_buckets or set():
            self.buckets.setdefault(bucket_id, {})
        self.endpoint = "https://huggingface.co"
        self.token = None
        self.library_name = None
        self.library_version = None
        self.user_agent = None
        self.headers = {}

    def put_remote(self, bucket_id: str, rel_path: str, content: bytes, mtime: float) -> None:
        self.buckets.setdefault(bucket_id, {})[rel_path] = (content, mtime)

    def _require_bucket(self, bucket_id: str) -> dict[str, tuple[bytes, float]]:
        if bucket_id not in self.buckets:
            request = httpx.Request("GET", f"{self.endpoint}/api/buckets/{bucket_id}")
            response = httpx.Response(404, request=request)
            raise BucketNotFoundError(f"Bucket not found: {bucket_id}", response=response)
        return self.buckets[bucket_id]

    def bucket_info(self, bucket_id: str):
        files = self._require_bucket(bucket_id)
        return SimpleNamespace(total_files=len(files))

    def list_bucket_tree(self, bucket_id: str, prefix: str | None = None, recursive: bool = True):
        files = self._require_bucket(bucket_id)
        for path in sorted(files):
            if prefix and not path.startswith(prefix):
                continue
            content, mtime = files[path]
            iso = datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            yield BucketFile(
                type="file",
                path=path,
                size=len(content),
                xetHash=f"xet-{hash(content) & 0xFFFFFFFF:08x}",
                mtime=iso,
                uploadedAt=iso,
                mode=None,
            )

    def batch_bucket_files(self, bucket_id: str, *, add=None, delete=None):
        files = self.buckets.setdefault(bucket_id, {})
        for local_path, remote_path in add or []:
            src = Path(local_path)
            files[remote_path] = (src.read_bytes(), src.stat().st_mtime)
        for remote_path in delete or []:
            files.pop(remote_path, None)

    def download_bucket_files(self, bucket_id: str, files):
        bucket = self._require_bucket(bucket_id)
        for remote_item, local_dest in files:
            key = remote_item.path if isinstance(remote_item, BucketFile) else str(remote_item)
            content, _mtime = bucket[key]
            dest = Path(local_dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)

    def sync_bucket(self, source=None, dest=None, **kwargs):
        return sync_bucket_internal(source=source, dest=dest, api=self, **kwargs)


def test_bucket_uri_accepts_short_prefix_and_full_names():
    assert bucket_uri("owner/facade") == "hf://buckets/owner/facade"
    assert bucket_uri("owner/facade/studio-a/") == "hf://buckets/owner/facade/studio-a"
    assert bucket_uri("hf://buckets/owner/facade/") == "hf://buckets/owner/facade"


@pytest.mark.parametrize("bad", ["", "   ", "onlyname", "hf://buckets/onlyname", "owner/../escape"])
def test_bucket_uri_rejects_invalid_values(bad: str):
    with pytest.raises(ValueError):
        bucket_uri(bad)


def test_upload_is_incremental_but_detects_same_size_edits(tmp_path: Path):
    api = FakeBucketApi()
    local = tmp_path / "projects"
    local.mkdir()
    project = local / "project.json"
    video = local / "clip.mp4"
    project.write_text("one", encoding="utf-8")
    video.write_bytes(b"video-data")
    os.utime(project, (1_800_000_000, 1_800_000_000))
    os.utime(video, (1_800_000_001, 1_800_000_001))

    first = upload_tree(local, "owner/facade", api=api)
    second = upload_tree(local, "owner/facade", api=api)
    project.write_text("two", encoding="utf-8")  # same byte length, newer mtime
    os.utime(project, (1_800_000_010, 1_800_000_010))
    third = upload_tree(local, "owner/facade", api=api)

    assert (first.copied, first.skipped) == (2, 0)
    assert (second.copied, second.skipped) == (0, 2)
    assert (third.copied, third.skipped) == (1, 1)
    assert api.buckets["owner/facade"]["project.json"][0] == b"two"


def test_upload_excludes_temp_and_partial_files(tmp_path: Path):
    api = FakeBucketApi()
    local = tmp_path / "projects"
    local.mkdir()
    (local / "project.json").write_text("{}", encoding="utf-8")
    (local / "project.json.tmp").write_text("partial", encoding="utf-8")
    (local / ".facade-sync-abc.part").write_bytes(b"partial")

    result = upload_tree(local, "owner/facade", api=api)

    assert result.copied == 1
    assert list(api.buckets["owner/facade"]) == ["project.json"]


def test_download_restores_empty_tree_and_preserves_local_only_files(tmp_path: Path):
    api = FakeBucketApi()
    api.put_remote("owner/facade", "movie/clip.mp4", b"render", 1_800_000_000)
    local = tmp_path / "empty-instance" / "projects"

    first = download_tree("hf://buckets/owner/facade", local, api=api)
    local_only = local / "keep-me.txt"
    local_only.write_text("local", encoding="utf-8")
    second = download_tree("owner/facade", local, api=api)

    assert first.copied == 1
    assert (local / "movie" / "clip.mp4").read_bytes() == b"render"
    assert second.skipped == 1
    assert local_only.read_text(encoding="utf-8") == "local"


def test_download_updates_modified_remote_file(tmp_path: Path):
    api = FakeBucketApi()
    api.put_remote("owner/facade", "project.json", b"one", 1_800_000_000)
    local = tmp_path / "projects"
    download_tree("owner/facade", local, api=api)
    api.put_remote("owner/facade", "project.json", b"two", 1_800_000_010)

    result = download_tree("owner/facade", local, api=api)

    assert result.copied == 1
    assert (local / "project.json").read_bytes() == b"two"


def test_two_way_sync_preserves_newer_local_size_change_and_pulls_remote_updates(tmp_path: Path):
    api = FakeBucketApi()
    local = tmp_path / "projects"
    local.mkdir()

    # Local edit is newer AND a different size than remote.
    local_project = local / "project.json"
    local_project.write_text('{"title":"edited-locally"}', encoding="utf-8")
    os.utime(local_project, (1_800_000_100, 1_800_000_100))
    api.put_remote("owner/facade", "project.json", b'{"t":"old"}', 1_800_000_000)

    # Another file is strictly newer on remote.
    stale_local = local / "notes.txt"
    stale_local.write_text("old note", encoding="utf-8")
    os.utime(stale_local, (1_800_000_000, 1_800_000_000))
    api.put_remote("owner/facade", "notes.txt", b"newer remote note", 1_800_000_050)

    # Remote-only file should be pulled.
    api.put_remote("owner/facade", "remote-only.mp4", b"clip", 1_800_000_020)

    pulled, pushed = two_way_sync_tree(local, "owner/facade", api=api)

    assert pulled.copied == 2
    assert pushed.copied == 1
    assert local_project.read_text(encoding="utf-8") == '{"title":"edited-locally"}'
    assert api.buckets["owner/facade"]["project.json"][0] == b'{"title":"edited-locally"}'
    assert stale_local.read_text(encoding="utf-8") == "newer remote note"
    assert (local / "remote-only.mp4").read_bytes() == b"clip"


def test_upload_and_download_support_bucket_prefix(tmp_path: Path):
    api = FakeBucketApi()
    src = tmp_path / "src"
    src.mkdir()
    (src / "shot.json").write_text("data", encoding="utf-8")
    os.utime(src / "shot.json", (1_800_000_000, 1_800_000_000))

    up = upload_tree(src, "owner/facade/studio-a", api=api)
    assert up.copied == 1
    assert "studio-a/shot.json" in api.buckets["owner/facade"]

    dst = tmp_path / "dst"
    down = download_tree("owner/facade/studio-a", dst, api=api)
    assert down.copied == 1
    assert (dst / "shot.json").read_text(encoding="utf-8") == "data"


def test_download_raises_for_missing_bucket(tmp_path: Path):
    api = FakeBucketApi()
    with pytest.raises(BucketNotFoundError):
        download_tree("owner/does-not-exist", tmp_path / "projects", api=api)
