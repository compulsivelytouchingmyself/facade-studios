"""Non-destructive local tree synchronization for Hugging Face Buckets.

This deliberately uses the Python filesystem API instead of invoking ``hf
sync``.  Hugging Face currently ships more than one ``hf`` executable, and
the Python-package CLI does not expose the standalone CLI's ``sync`` command.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from huggingface_hub import HfFileSystem


@dataclass(frozen=True)
class SyncStats:
    copied: int = 0
    skipped: int = 0
    bytes_copied: int = 0


def bucket_uri(target: str) -> str:
    """Normalize ``owner/bucket`` or a full bucket URI."""
    cleaned = target.strip()
    if not cleaned:
        raise ValueError("No Hugging Face bucket configured (for example owner/bucketname).")
    if cleaned.startswith("hf://buckets/"):
        normalized = cleaned
    elif "/" in cleaned:
        normalized = f"hf://buckets/{cleaned.lstrip('/')}"
    else:
        raise ValueError("Bucket target must be hf://buckets/username/bucketname or username/bucketname")
    parts = PurePosixPath(normalized.removeprefix("hf://buckets/")).parts
    if len(parts) < 2 or any(part in {"", ".", ".."} for part in parts):
        raise ValueError("Bucket target must include both a username and bucket name")
    return normalized.rstrip("/")


def _filesystem() -> HfFileSystem:
    # HF_TOKEN is what Vast injects. Keep the aliases for hand-built hosts.
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    )
    return HfFileSystem(token=token or None)


def _remote_root(fs: Any, remote: str) -> str:
    return str(fs._strip_protocol(bucket_uri(remote))).rstrip("/")


def _bucket_id(remote: str) -> str:
    return bucket_uri(remote).removeprefix("hf://buckets/")


def _remote_files(fs: Any, remote: str) -> dict[str, dict[str, Any]]:
    """Return files beneath a bucket root; an empty bucket is an empty tree."""
    try:
        found = fs.find(remote, withdirs=False, detail=True, refresh=True)
    except FileNotFoundError:
        return {}
    if isinstance(found, dict):
        return {str(path).rstrip("/"): (info or {}) for path, info in found.items()}
    return {str(path).rstrip("/"): {} for path in found}


def _remote_mtime(remote_info: dict[str, Any]) -> float | None:
    value = remote_info.get("mtime")
    if isinstance(value, datetime):
        return value.timestamp()
    if isinstance(value, (int, float)):
        # Bucket metadata uses milliseconds; tolerate seconds from test/fsspec backends.
        return float(value) / 1000.0 if value > 100_000_000_000 else float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def _same_file(local: Path, remote_info: dict[str, Any]) -> bool:
    """Skip only when both size and modification time identify the same file."""
    size = remote_info.get("size")
    remote_mtime = _remote_mtime(remote_info)
    if not isinstance(size, int) or remote_mtime is None:
        return False
    stat = local.stat()
    return size == stat.st_size and abs(remote_mtime - stat.st_mtime) < 0.002


def upload_tree(local_root: Path, remote: str, *, fs: Any | None = None) -> SyncStats:
    """Copy every local file to a bucket without deleting remote-only files."""
    fs = fs or _filesystem()
    local_root = Path(local_root)
    local_root.mkdir(parents=True, exist_ok=True)
    remote = bucket_uri(remote)
    root = _remote_root(fs, remote)
    existing = _remote_files(fs, remote)
    copied = skipped = bytes_copied = 0
    additions: list[tuple[Path, str]] = []

    for local in sorted(path for path in local_root.rglob("*") if path.is_file()):
        if local.name.startswith(".facade-sync-") and local.name.endswith(".part"):
            continue
        relative = local.relative_to(local_root).as_posix()
        destination = f"{root}/{relative}"
        if destination in existing and _same_file(local, existing[destination]):
            skipped += 1
            continue
        additions.append((local, relative))
        copied += 1
        bytes_copied += local.stat().st_size

    if additions:
        # Passing the original local paths through HfApi preserves bucket mtime/mode
        # metadata, which makes subsequent syncs genuinely incremental.
        fs._api.batch_bucket_files(_bucket_id(remote), add=additions)

    return SyncStats(copied=copied, skipped=skipped, bytes_copied=bytes_copied)


def download_tree(remote: str, local_root: Path, *, fs: Any | None = None) -> SyncStats:
    """Restore every bucket file locally without deleting local-only files."""
    fs = fs or _filesystem()
    remote = bucket_uri(remote)
    root = _remote_root(fs, remote)
    local_root = Path(local_root)
    local_root.mkdir(parents=True, exist_ok=True)
    copied = skipped = bytes_copied = 0

    for source, info in sorted(_remote_files(fs, remote).items()):
        prefix = f"{root}/"
        if not source.startswith(prefix):
            continue
        relative = PurePosixPath(source[len(prefix) :])
        if not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
            continue
        destination = local_root.joinpath(*relative.parts)
        resolved = destination.resolve()
        if local_root.resolve() not in resolved.parents:
            raise ValueError(f"Refusing bucket path outside restore root: {source}")
        if destination.is_file() and _same_file(destination, info):
            skipped += 1
            continue

        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f".facade-sync-{uuid.uuid4().hex}.part")
        try:
            fs.get_file(source, str(partial))
            remote_mtime = _remote_mtime(info)
            if remote_mtime is not None:
                os.utime(partial, (remote_mtime, remote_mtime))
            os.replace(partial, destination)
        finally:
            partial.unlink(missing_ok=True)
        copied += 1
        size = info.get("size")
        bytes_copied += size if isinstance(size, int) else destination.stat().st_size

    return SyncStats(copied=copied, skipped=skipped, bytes_copied=bytes_copied)
