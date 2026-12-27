import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from hf_bucket_sync import bucket_uri, download_tree, upload_tree


class FakeBucketFS:
    def __init__(self):
        self.files: dict[str, tuple[bytes, float]] = {}
        self._api = self

    @staticmethod
    def _strip_protocol(path: str) -> str:
        return path.removeprefix("hf://")

    def find(self, path: str, **_kwargs):
        root = self._strip_protocol(path).rstrip("/")
        return {
            name: {"size": len(content), "mtime": int(mtime * 1000)}
            for name, (content, mtime) in self.files.items()
            if name == root or name.startswith(f"{root}/")
        }

    def batch_bucket_files(self, bucket_id: str, *, add):
        for local, destination in add:
            source = Path(local)
            remote = f"buckets/{bucket_id}/{destination}"
            self.files[remote] = (source.read_bytes(), source.stat().st_mtime)

    def get_file(self, remote: str, local: str):
        content, _mtime = self.files[self._strip_protocol(remote)]
        Path(local).write_bytes(content)


def test_bucket_uri_accepts_short_and_full_names():
    assert bucket_uri("owner/facade") == "hf://buckets/owner/facade"
    assert bucket_uri("hf://buckets/owner/facade/") == "hf://buckets/owner/facade"


def test_upload_is_incremental_but_detects_same_size_edits(tmp_path: Path):
    fs = FakeBucketFS()
    local = tmp_path / "projects"
    local.mkdir()
    project = local / "project.json"
    video = local / "clip.mp4"
    project.write_text("one", encoding="utf-8")
    video.write_bytes(b"video-data")
    os.utime(project, (1_800_000_000, 1_800_000_000))
    os.utime(video, (1_800_000_001, 1_800_000_001))

    first = upload_tree(local, "owner/facade", fs=fs)
    second = upload_tree(local, "owner/facade", fs=fs)
    project.write_text("two", encoding="utf-8")  # same byte length, new contents
    os.utime(project, (1_800_000_010, 1_800_000_010))
    third = upload_tree(local, "owner/facade", fs=fs)

    assert (first.copied, first.skipped) == (2, 0)
    assert (second.copied, second.skipped) == (0, 2)
    assert (third.copied, third.skipped) == (1, 1)
    assert fs.files["buckets/owner/facade/project.json"][0] == b"two"


def test_download_restores_empty_tree_and_preserves_local_only_files(tmp_path: Path):
    fs = FakeBucketFS()
    fs.files["buckets/owner/facade/movie/clip.mp4"] = (b"render", 1_800_000_000)
    local = tmp_path / "empty-instance" / "projects"

    first = download_tree("hf://buckets/owner/facade", local, fs=fs)
    local_only = local / "keep-me.txt"
    local_only.write_text("local", encoding="utf-8")
    second = download_tree("owner/facade", local, fs=fs)

    assert first.copied == 1
    assert (local / "movie" / "clip.mp4").read_bytes() == b"render"
    assert second.skipped == 1
    assert local_only.read_text(encoding="utf-8") == "local"


def test_download_replaces_changed_same_size_file_atomically(tmp_path: Path):
    fs = FakeBucketFS()
    remote = "buckets/owner/facade/project.json"
    fs.files[remote] = (b"one", 1_800_000_000)
    local = tmp_path / "projects"
    download_tree("owner/facade", local, fs=fs)
    fs.files[remote] = (b"two", 1_800_000_010)

    result = download_tree("owner/facade", local, fs=fs)

    assert result.copied == 1
    assert (local / "project.json").read_bytes() == b"two"
    assert not list(local.rglob(".facade-sync-*.part"))
