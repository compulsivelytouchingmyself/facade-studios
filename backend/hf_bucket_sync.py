"""Non-destructive local tree synchronization for Hugging Face Buckets.

Uses ``HfApi.sync_bucket`` — the exact same sync engine behind ``hf sync`` /
``hf buckets sync`` — in-process so sync semantics match the official CLI
without depending on PATH or subprocess lookup.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from huggingface_hub import HfApi


_SYNC_EXCLUDES = ("*.tmp", ".facade-sync-*.part")


@dataclass(frozen=True)
class SyncStats:
    copied: int = 0
    skipped: int = 0
    bytes_copied: int = 0


def bucket_uri(target: str) -> str:
    """Normalize ``owner/bucket`` (or ``owner/bucket/prefix``) or a full bucket URI."""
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


def _api() -> HfApi:
    # HF_TOKEN is what Vast injects. Keep the aliases for hand-built hosts.
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    )
    return HfApi(token=token or None)


def upload_tree(
    local_root: Path,
    remote: str,
    *,
    api: Any | None = None,
    ignore_sizes: bool = False,
) -> SyncStats:
    """Copy local files to a bucket without deleting remote-only files."""
    local_root = Path(local_root)
    local_root.mkdir(parents=True, exist_ok=True)
    plan = (api or _api()).sync_bucket(
        str(local_root),
        bucket_uri(remote),
        delete=False,
        ignore_sizes=ignore_sizes,
        exclude=list(_SYNC_EXCLUDES),
        quiet=True,
    )
    summary = plan.summary()
    return SyncStats(
        copied=int(summary["uploads"]),
        skipped=int(summary["skips"]),
        bytes_copied=int(summary["total_size"]),
    )


def download_tree(
    remote: str,
    local_root: Path,
    *,
    api: Any | None = None,
    ignore_sizes: bool = False,
) -> SyncStats:
    """Restore bucket files locally without deleting local-only files."""
    local_root = Path(local_root)
    local_root.mkdir(parents=True, exist_ok=True)
    plan = (api or _api()).sync_bucket(
        bucket_uri(remote),
        str(local_root),
        delete=False,
        ignore_sizes=ignore_sizes,
        exclude=list(_SYNC_EXCLUDES),
        quiet=True,
    )
    summary = plan.summary()
    return SyncStats(
        copied=int(summary["downloads"]),
        skipped=int(summary["skips"]),
        bytes_copied=int(summary["total_size"]),
    )


def two_way_sync_tree(
    local_root: Path,
    remote: str,
    *,
    api: Any | None = None,
) -> tuple[SyncStats, SyncStats]:
    """Non-destructive two-way sync that preserves newer local files.

    Pulls remote-only and strictly remote-newer files first (``ignore_sizes=True``
    so a size-changed local edit is never clobbered by an older remote copy),
    then pushes local-only, newer local, and size-changed local files back.
    """
    client = api or _api()
    pulled = download_tree(remote, local_root, api=client, ignore_sizes=True)
    pushed = upload_tree(local_root, remote, api=client, ignore_sizes=False)
    return pulled, pushed
