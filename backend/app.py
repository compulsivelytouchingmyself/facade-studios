"""Facade Studios — FastAPI backend and headless ComfyUI orchestrator."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import signal
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from color_matcher import run_color_match_pipeline
import generation_modes as modes
import cast_refs
from comfy_runner import (
    COMFY_DIR,
    COMFY_OUTPUT_DIR,
    COMFY_URLS,
    build_h3_workflow_graph,
    comfy_health,
    comfy_object_info,
    compute_take_overlap_frames,
    extract_last_frame_ffmpeg,
    extract_tail_clip_ffmpeg,
    h3_continuation_frame_count,
    h3_engine_health,
    h3_prefixstream_health,
    h3_upscaler_health,
    h3_frame_count,
    interrupt_comfy,
    ensure_comfy_ready,
    ensure_h3_engine_ready,
    ensure_h3_upscaler_ready,
    plan_shot_audio_and_frames,
    probe_video_frame_count,
    resolution_from_mp,
    slice_audio_ffmpeg,
    stage_file_to_comfy_input,
    submit_and_wait,
)
from models import (
    ApproveTakeRequest,
    AssetItem,
    AutoSliceRequest,
    CreateProjectRequest,
    CreateShotRequest,
    CreativeExpandRequest,
    DownloadLoraRequest,
    LoraConfig,
    Project,
    RenderShotRequest,
    RewritePromptRequest,
    Shot,
    ShotSections,
    StudioSettings,
    TakeResult,
    RestoreStudioRequest,
    UpdateLoraCatalogRequest,
    UpdateProjectSettingsRequest,
    UpdateStudioSettingsRequest,
    YoloRunRequest,
)
from lora_catalog import (
    CatalogEntry,
    mandatory_keywords_for_files,
    resolve_common_name,
    split_yolo_lora_directive,
    split_yolo_lora_directives,
    sync_catalog,
    upsert_catalog_entry,
    validate_common_name,
)
from hf_bucket_sync import bucket_uri, download_tree, two_way_sync_tree, upload_tree
from prompt_rewriter import (
    COMFY_REWRITER_FL2VA,
    COMFY_REWRITER_REF2VA,
    COMFY_REWRITER_REPO,
    compile_sections_to_prompt,
    CreativeEditError,
    creative_expand_prompt,
    enforce_exclusive_audio,
    rewrite_prompt,
)


logger = logging.getLogger(__name__)

PROMPT_REWRITER_BASE_URL = os.environ.get("H3_LLM_BASE_URL", "http://127.0.0.1:8001/v1").rstrip("/")
PROMPT_REWRITER_BACKEND = os.environ.get("H3_PROMPT_REWRITER_BACKEND", "comfy").strip().lower()
CREATIVE_BASE_URL = os.environ.get("H3_CREATIVE_LLM_BASE_URL", "http://127.0.0.1:8012/v1").rstrip("/")

DATA_ROOT = Path(os.environ.get("H3_DATA_ROOT", "/workspace/h3.user.data")).expanduser()
PROJECTS_DIR = DATA_ROOT / "projects"
OUTPUTS_DIR = DATA_ROOT / "outputs"
TMP_UPLOADS_DIR = DATA_ROOT / "_tmp_uploads"
FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
LORAS_ROOT = Path(os.environ.get("H3_LORA_DIR", str(DATA_ROOT / "lora"))).expanduser()
LORA_CATALOG_PATH = LORAS_ROOT / "LORA_CATALOG.md"
STUDIO_SETTINGS_PATH = DATA_ROOT / "studio-settings.json"

render_queue: asyncio.Queue[dict] = asyncio.Queue()
cancelled_shots: set[str] = set()
stop_all_epoch: int = 0
active_render_info: dict[str, str] = {"project_id": "", "shot_id": "", "take_id": "", "state": "idle"}
assembly_status: dict[str, dict] = {}
color_match_status: dict[str, dict] = {}
hf_sync_lock = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_lora_name(name: str) -> str:
    """Ensure LoRAs inside unified LORAS_ROOT carry the ComfyUI `h3_studio/` prefix."""
    clean = (name or "").strip().replace("\\", "/")
    if not clean:
        return ""
    if "/" not in clean and (LORAS_ROOT / clean).is_file():
        return f"h3_studio/{clean}"
    return clean


def _catalog_entries() -> list[CatalogEntry]:
    entries = sync_catalog(LORA_CATALOG_PATH, LORAS_ROOT)
    normalized: list[CatalogEntry] = []
    for entry in entries:
        fixed_name = _normalize_lora_name(entry.filename)
        if fixed_name != entry.filename:
            normalized.append(CatalogEntry(entry.common_name, fixed_name, entry.mandatory_keywords, entry.default_strength))
        else:
            normalized.append(entry)
    return normalized


def _with_lora_keywords(prompt: str, lora_names: list[str]) -> str:
    """Prefix exact LoRA instructions after rewriting, at final render assembly."""
    normalized_names = [_normalize_lora_name(name) for name in lora_names]
    keywords = mandatory_keywords_for_files(_catalog_entries(), normalized_names)
    if not keywords:
        return prompt
    return f"Mandatory LoRA Keywords: {keywords}\n\n{prompt.strip()}"


SCENE_ID_SEP = "--"


def _project_dir(project_id: str) -> Path:
    """Resolve both root projects (`projects/<id>`) and scene subfolders (`projects/<parent>/scenes/<scene>`)."""
    direct = PROJECTS_DIR / project_id
    if direct.exists() or SCENE_ID_SEP not in project_id:
        return direct
    parent_id, scene_slug = project_id.split(SCENE_ID_SEP, 1)
    return PROJECTS_DIR / parent_id / "scenes" / scene_slug


def _project_media_rel(project_id: str) -> str:
    """Return URL path segment relative to /media/projects/ for both root projects and scene subfolders."""
    if SCENE_ID_SEP in project_id and not (PROJECTS_DIR / project_id).exists():
        parent_id, scene_slug = project_id.split(SCENE_ID_SEP, 1)
        return f"{parent_id}/scenes/{scene_slug}"
    return project_id


def _project_json(project_id: str) -> Path:
    return _project_dir(project_id) / "project.json"


def load_project(project_id: str) -> Project:
    p = _project_json(project_id)
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"Project {project_id!r} not found")
    return Project.model_validate_json(p.read_text(encoding="utf-8"))


_project_save_locks_guard = threading.Lock()
_project_save_locks: dict[str, threading.Lock] = {}


def _get_project_lock(project_id: str) -> threading.Lock:
    with _project_save_locks_guard:
        lock = _project_save_locks.get(project_id)
        if lock is None:
            lock = threading.Lock()
            _project_save_locks[project_id] = lock
        return lock


def save_project(proj: Project) -> Project:
    with _get_project_lock(proj.id):
        proj.updated_at = _now_iso()
        p = _project_json(proj.id)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = proj.model_dump_json(indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix="project.json.", suffix=".tmp", dir=p.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp_name, 0o664)
            os.replace(tmp_name, p)
        except Exception:
            try:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
            except OSError:
                pass
            raise
    return proj


_studio_settings_lock = threading.Lock()


def load_studio_settings() -> StudioSettings:
    if STUDIO_SETTINGS_PATH.is_file():
        try:
            return StudioSettings.model_validate_json(STUDIO_SETTINGS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass

    # One-time compatibility bridge for installations that stored machine-wide
    # backup/model choices on the most recently edited project.
    projects = list_projects() if "list_projects" in globals() else []
    if projects:
        recent = projects[0]
        return StudioSettings(
            hf_sync_repo=recent.hf_sync_repo,
            hf_sync_enabled=recent.hf_sync_enabled,
            creative_model=recent.creative_model,
            last_hf_sync_at=recent.last_hf_sync_at,
            last_hf_sync_status=recent.last_hf_sync_status,
        )
    return StudioSettings()


def save_studio_settings(settings: StudioSettings) -> StudioSettings:
    with _studio_settings_lock:
        STUDIO_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = settings.model_dump_json(indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix="studio-settings.json.", suffix=".tmp", dir=STUDIO_SETTINGS_PATH.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp_name, 0o664)
            os.replace(tmp_name, STUDIO_SETTINGS_PATH)
        except Exception:
            try:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
            except OSError:
                pass
            raise
    return settings


def _probe_all_gpu_stats() -> list[dict]:
    """Query live utilization, temperature, power, and memory for every attached NVIDIA GPU."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        if not out:
            return []

        def _num(val: str, default: float = 0.0) -> float:
            try:
                return float(val)
            except Exception:
                return default

        gpus: list[dict] = []
        meminfo_cache: Optional[dict[str, float]] = None
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if not parts:
                continue
            gpu_idx = int(_num(parts[0], len(gpus)))
            gpu_name = parts[1] if len(parts) > 1 else f"NVIDIA GPU {gpu_idx}"
            gpu_util = _num(parts[2]) if len(parts) > 2 else 0.0
            mem_used_mb = _num(parts[3], -1.0) if len(parts) > 3 else -1.0
            mem_total_mb = _num(parts[4], -1.0) if len(parts) > 4 else -1.0
            temp_c = _num(parts[5]) if len(parts) > 5 else 0.0
            power_w = _num(parts[6]) if len(parts) > 6 else 0.0

            # GB10 unified memory often reports N/A in nvidia-smi; fall back to /proc/meminfo
            if mem_total_mb <= 0 and Path("/proc/meminfo").is_file():
                if meminfo_cache is None:
                    meminfo_cache = {}
                    for mline in Path("/proc/meminfo").read_text().splitlines():
                        if ":" in mline:
                            k, v = mline.split(":", 1)
                            meminfo_cache[k.strip()] = float(v.strip().split()[0]) / 1024.0
                mem_total_mb = meminfo_cache.get("MemTotal", 0.0)
                mem_avail_mb = meminfo_cache.get("MemAvailable", 0.0)
                mem_used_mb = max(0.0, mem_total_mb - mem_avail_mb)

            gpus.append({
                "index": gpu_idx,
                "name": gpu_name,
                "gpu_util": round(gpu_util, 1),
                "mem_used_gb": round(max(0.0, mem_used_mb) / 1024.0, 1),
                "mem_total_gb": round(max(0.0, mem_total_mb) / 1024.0, 1),
                "temp_c": round(temp_c, 0),
                "power_w": round(power_w, 1),
            })
        return gpus
    except Exception:
        return []


def _probe_gpu_stats() -> Optional[dict]:
    """Return primary GPU stats (backwards-compatible single-GPU payload)."""
    gpus = _probe_all_gpu_stats()
    return gpus[0] if gpus else None


def _resolve_hf_bucket_uri(target: str) -> str:
    return bucket_uri(target)


def _sync_studio_to_hf(settings: Optional[StudioSettings] = None) -> StudioSettings:
    """Push the entire Studio project store using machine-wide backup settings."""
    settings = settings or load_studio_settings()
    bucket_dest = _resolve_hf_bucket_uri(settings.hf_sync_repo)
    with hf_sync_lock:
        stats = upload_tree(PROJECTS_DIR, bucket_dest)
    settings.last_hf_sync_at = _now_iso()
    settings.last_hf_sync_status = (
        f"Pushed local projects to {bucket_dest} "
        f"({stats.copied} copied, {stats.skipped} unchanged)"
    )
    return save_studio_settings(settings)


def _pull_studio_from_hf(settings: Optional[StudioSettings] = None) -> StudioSettings:
    """Restore projects into an empty or populated Studio without requiring a project first."""
    settings = settings or load_studio_settings()
    bucket_src = _resolve_hf_bucket_uri(settings.hf_sync_repo)
    with hf_sync_lock:
        stats = download_tree(bucket_src, PROJECTS_DIR)
    settings.last_hf_sync_at = _now_iso()
    settings.last_hf_sync_status = (
        f"Restored projects from {bucket_src} "
        f"({stats.copied} copied, {stats.skipped} unchanged)"
    )
    return save_studio_settings(settings)


def _two_way_sync_studio_hf(settings: Optional[StudioSettings] = None) -> StudioSettings:
    """Non-destructive two-way sync: pull bucket -> local first, then push local -> bucket."""
    settings = settings or load_studio_settings()
    bucket_uri = _resolve_hf_bucket_uri(settings.hf_sync_repo)
    with hf_sync_lock:
        pulled, pushed = two_way_sync_tree(PROJECTS_DIR, bucket_uri)

    settings.last_hf_sync_at = _now_iso()
    settings.last_hf_sync_status = (
        f"Two-way synced with {bucket_uri} "
        f"({pulled.copied} restored, {pushed.copied} uploaded)"
    )
    return save_studio_settings(settings)


def _sync_project_to_hf_sync(project_id: str) -> Project:
    """Compatibility wrapper for older project-scoped callers."""
    proj = load_project(project_id)
    settings = load_studio_settings()
    if not settings.hf_sync_repo and proj.hf_sync_repo:
        settings.hf_sync_repo = proj.hf_sync_repo
        settings.hf_sync_enabled = proj.hf_sync_enabled
    synced = _sync_studio_to_hf(settings)
    proj.last_hf_sync_at = synced.last_hf_sync_at
    proj.last_hf_sync_status = synced.last_hf_sync_status
    return save_project(proj)


def _pull_projects_from_hf_sync(project_id: str) -> Project:
    proj = load_project(project_id)
    settings = load_studio_settings()
    if not settings.hf_sync_repo and proj.hf_sync_repo:
        settings.hf_sync_repo = proj.hf_sync_repo
    synced = _pull_studio_from_hf(settings)
    proj = load_project(project_id)
    proj.last_hf_sync_at = synced.last_hf_sync_at
    proj.last_hf_sync_status = synced.last_hf_sync_status
    return save_project(proj)


def _two_way_sync_hf_sync(project_id: str) -> Project:
    proj = load_project(project_id)
    settings = load_studio_settings()
    if not settings.hf_sync_repo and proj.hf_sync_repo:
        settings.hf_sync_repo = proj.hf_sync_repo
    synced = _two_way_sync_studio_hf(settings)
    proj = load_project(project_id)
    proj.last_hf_sync_at = synced.last_hf_sync_at
    proj.last_hf_sync_status = synced.last_hf_sync_status
    return save_project(proj)


def _probe_audio_duration(path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ]
    try:
        out = subprocess.check_output(cmd, text=True).strip()
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Audio upload requires ffprobe, but FFmpeg is not installed in this runtime."
        ) from exc
    return float(out)


def _mux_soundtrack_onto_take(video_src: Path, audio_src: Path, dst_mp4: Path, start_sec: float) -> None:
    """Replace a take's generated audio with the exact sample-aligned soundtrack segment."""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    start = max(0.0, float(start_sec))
    af_args = ["-af", f"atrim=start={start:.6f},asetpts=PTS-STARTPTS"] if start > 0 else []
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(video_src),
            "-i", str(audio_src),
            "-map", "0:v:0", "-map", "1:a:0",
            *af_args,
            "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest",
            str(dst_mp4),
        ],
        check=True,
        capture_output=True,
    )


async def _render_single_shot(
    project_id: str,
    shot_id: str,
    job_epoch: Optional[int] = None,
    comfy_url: Optional[str] = None,
    only_take_id: Optional[str] = None,
) -> Optional[str]:
    """Render queued take(s) for one shot on `comfy_url`; supports parallel per-take workers."""
    if job_epoch is not None and job_epoch != stop_all_epoch:
        return None
    await ensure_h3_engine_ready(comfy_url)
    cancelled_shots.discard(shot_id)
    proj = load_project(project_id)
    shot = next((s for s in proj.shots if s.id == shot_id), None)
    if shot is None:
        return None

    shot.status = "rendering"
    save_project(proj)

    width, height = resolution_from_mp(shot.megapixels, shot.aspect_ratio)
    prompt_text = shot.raw_prompt.strip() or compile_sections_to_prompt(shot.sections)

    asset_map = {a.id: a for a in proj.assets}
    binding = cast_refs.resolve(proj, shot.user_prompt or shot.yolo_original_prompt, shot.picture_asset_ids)
    if binding.key != shot.reference_key:
        raise HTTPException(422, "References changed. Run Upscale with H3 Prompt AI again.")
    pic_rels = [stage_file_to_comfy_input(path, f"{project_id}/refs") for path in binding.paths]

    prefixstream_ready = False
    try:
        ps_health = await h3_prefixstream_health(comfy_url=comfy_url)
        prefixstream_ready = bool(ps_health.get("node_registered"))
    except Exception:
        prefixstream_ready = False

    # Resolve continuation mode & exact parent timing BEFORE slicing album audio so
    # `<Audio 1>` aligns frame-for-frame with the overlap prefix and full H3 lattice clip.
    cont_rel: Optional[str] = None
    cont_latent_path: Optional[str] = None
    continuation_engine: Optional[Literal["latent", "video"]] = None
    parent_clip_start_sec: Optional[float] = None
    parent_frame_count: Optional[int] = None
    if shot.mode == "continue" and shot.parent_shot_id and shot.parent_take_id:
        parent_shot = next((s for s in proj.shots if s.id == shot.parent_shot_id), None)
        if parent_shot:
            parent_take = next((t for t in parent_shot.takes if t.id == shot.parent_take_id), None)
            if (
                prefixstream_ready
                and parent_take
                and parent_take.latent_path
                and Path(parent_take.latent_path).is_file()
            ):
                cont_latent_path = str(parent_take.latent_path)
                continuation_engine = "latent"
                if parent_take.clip_start_sec is not None:
                    parent_clip_start_sec = float(parent_take.clip_start_sec)
                elif parent_shot.mode == "continue":
                    parent_clip_start_sec = max(
                        0.0, float(parent_shot.start_sec) - (max(0, int(parent_shot.overlap_frames)) / 24.0)
                    )
                else:
                    parent_clip_start_sec = max(0.0, float(parent_shot.start_sec))
                if parent_take.frame_count and int(parent_take.frame_count) > 0:
                    parent_frame_count = int(parent_take.frame_count)
                elif parent_take.video_path and Path(parent_take.video_path).is_file():
                    try:
                        parent_frame_count = probe_video_frame_count(Path(parent_take.video_path))
                    except Exception:
                        parent_frame_count = None
                if not parent_frame_count:
                    parent_frame_count = (
                        h3_continuation_frame_count(parent_shot.duration_sec, parent_shot.overlap_frames)
                        if parent_shot.mode == "continue"
                        else h3_frame_count(parent_shot.duration_sec)
                    )
            elif parent_take and parent_take.video_path and Path(parent_take.video_path).is_file():
                tail_mp4 = _project_dir(project_id) / "shots" / shot.id / "parent_tail.mp4"
                parent_overlap = compute_take_overlap_frames(
                    parent_shot.mode,
                    parent_shot.start_sec,
                    parent_shot.overlap_frames,
                    parent_take.clip_start_sec,
                )
                parent_content_frames = max(1, round(float(parent_shot.duration_sec) * 24))
                parent_end_frame = parent_overlap + parent_content_frames
                extract_tail_clip_ffmpeg(
                    Path(parent_take.video_path),
                    tail_mp4,
                    shot.overlap_frames,
                    end_frame=parent_end_frame,
                )
                cont_rel = stage_file_to_comfy_input(tail_mp4, f"{project_id}/{shot.id}", force=True)
                continuation_engine = "video"

    # Compute exact H3 lattice frames and soundtrack alignment window (covering both
    # any continuation overlap prefix and trailing 5+17k lattice frames).
    timing_plan = plan_shot_audio_and_frames(
        shot_start_sec=shot.start_sec,
        shot_duration_sec=shot.duration_sec,
        continuation_engine=continuation_engine,
        overlap_frames=shot.overlap_frames,
        parent_clip_start_sec=parent_clip_start_sec,
        parent_frame_count=parent_frame_count,
    )
    frames = int(timing_plan["frames"])
    clip_start_sec = float(timing_plan["clip_start_sec"])
    audio_duration_sec = float(timing_plan["audio_duration_sec"])

    aud_rels: list[str] = []
    if shot.use_album_slice and proj.album_path and Path(proj.album_path).is_file():
        slice_wav = _project_dir(project_id) / "shots" / shot.id / "album_slice.wav"
        slice_audio_ffmpeg(Path(proj.album_path), slice_wav, clip_start_sec, audio_duration_sec)
        aud_rels.append(stage_file_to_comfy_input(slice_wav, f"{project_id}/{shot.id}", force=True))

    for aid in shot.audio_asset_ids:
        asset = asset_map.get(aid)
        if asset and Path(asset.path).is_file():
            aud_rels.append(stage_file_to_comfy_input(asset.path, f"{project_id}/refs"))

    vid_rels: list[str] = []
    for aid in shot.video_asset_ids:
        asset = asset_map.get(aid)
        if asset and Path(asset.path).is_file():
            vid_rels.append(stage_file_to_comfy_input(asset.path, f"{project_id}/refs"))

    prompt_text = enforce_exclusive_audio(prompt_text, len(aud_rels))
    prompt_text = _with_lora_keywords(
        prompt_text,
        [lora.name for lora in shot.loras if lora.enabled],
    )

    audio_loader_type = "VHS_LoadAudioUpload"
    try:
        info = await comfy_object_info("VHS_LoadAudioUpload", comfy_url=comfy_url)
        if "VHS_LoadAudioUpload" not in info:
            audio_loader_type = "LoadAudio"
    except Exception:
        pass

    first_completed_id: Optional[str] = None
    initial_approved_take_id = shot.approved_take_id
    if only_take_id:
        target_take_ids = [only_take_id]
    else:
        target_take_ids = [t.id for t in shot.takes if t.status == "queued"]
    for t in shot.takes:
        if t.status == "completed":
            first_completed_id = first_completed_id or t.id

    for take_id in target_take_ids:
        # Re-read the latest project state before each take so we never mutate
        # a detached TakeResult from an earlier Pydantic load.
        latest_proj = load_project(project_id)
        latest_shot = next((s for s in latest_proj.shots if s.id == shot_id), None)
        approved_now = latest_shot.approved_take_id if latest_shot else None
        if (
            (job_epoch is not None and job_epoch != stop_all_epoch)
            or shot_id in cancelled_shots
            or (approved_now and approved_now != initial_approved_take_id)
        ):
            for rem in latest_shot.takes if latest_shot else shot.takes:
                if rem.status in ("queued", "running"):
                    rem.status = "cancelled"
                    rem.error = "Cancelled: winning take already approved"
            save_project(latest_proj)
            return approved_now or first_completed_id

        if latest_shot is None:
            return first_completed_id
        proj = latest_proj
        shot = latest_shot

        take = next((t for t in shot.takes if t.id == take_id), None)
        if take is None or take.status != "queued":
            continue

        take.status = "running"
        take.started_at = _now_iso()
        # Freeze the exact final prompt on the individual take before handing
        # it to ComfyUI. Later shot edits and rerolls cannot rewrite history.
        take.generation_prompt = prompt_text
        save_project(proj)
        active_render_info.update({
            "project_id": project_id,
            "shot_id": shot_id,
            "take_id": take.id,
            "state": "rendering",
        })
        t0 = time.monotonic()
        try:
            if shot.generation_mode or modes.enabled():
                if shot.generation_mode and not modes.enabled():
                    raise RuntimeError("This shot requires the GB10 generation profile.")
                # Re-apply the host profile for legacy shots too. This makes
                # old queued shots use the clean GB10 base and normal LoRA.
                modes.configure(shot, shot.generation_mode)
                # A pre-upgrade manager runs its old update code until the next invocation.
                await asyncio.to_thread(modes.provision, COMFY_DIR / "models")
            graph = build_h3_workflow_graph(
                prompt_text=prompt_text,
                seed=take.seed,
                width=width,
                height=height,
                frames=frames,
                steps=shot.steps,
                sampler=shot.sampler,
                scheduler=shot.scheduler,
                model_name=shot.model_name,
                use_sparse_attention=shot.use_sparse_attention,
                loras=modes.with_acceleration(shot.generation_mode, [
                    {**l.model_dump(), "name": _normalize_lora_name(l.name)}
                    for l in shot.loras
                ]),
                picture_rel_paths=pic_rels,
                audio_rel_paths=aud_rels,
                video_rel_paths=vid_rels,
                filename_prefix=f"h3studio/{project_id}/{shot.id}/{take.id}",
                continuation_video_rel=cont_rel,
                continuation_latent_path=cont_latent_path,
                save_latent_enabled=prefixstream_ready,
                overlap_frames=shot.overlap_frames,
                audio_loader_type=audio_loader_type,
                use_latent_upscale=shot.use_latent_upscale,
                latent_upscale_megapixels=shot.latent_upscale_megapixels,
                latent_upscale_sharpness=shot.latent_upscale_sharpness,
            )
            outputs = await submit_and_wait(graph, comfy_url=comfy_url)
            out_src = outputs[0]
            take_dir = _project_dir(project_id) / "shots" / shot.id
            take_dir.mkdir(parents=True, exist_ok=True)
            dst_mp4 = take_dir / f"{take.id}.mp4"
            if shot.use_album_slice and proj.album_path and Path(proj.album_path).is_file():
                _mux_soundtrack_onto_take(Path(out_src), Path(proj.album_path), dst_mp4, clip_start_sec)
            else:
                shutil.copy2(out_src, dst_mp4)
            # Persist Pass-1 AV latent alongside the take when PrefixStream saved one.
            if prefixstream_ready:
                saved_latent_src = COMFY_OUTPUT_DIR / f"h3studio/{project_id}/{shot.id}/{take.id}_latent_00001.safetensors"
                if saved_latent_src.is_file():
                    dst_latent = take_dir / f"{take.id}.safetensors"
                    shutil.copy2(saved_latent_src, dst_latent)
                    try:
                        saved_latent_src.unlink()
                    except OSError:
                        pass
                    take.latent_path = str(dst_latent)
            take.continuation_engine = continuation_engine
            take.clip_start_sec = round(clip_start_sec, 6)
            try:
                take.frame_count = probe_video_frame_count(dst_mp4)
            except Exception:
                take.frame_count = frames
            last_png = take_dir / f"{take.id}_last.png"
            extract_last_frame_ffmpeg(dst_mp4, last_png)

            take.video_path = str(dst_mp4)
            take.video_url = f"/media/projects/{_project_media_rel(project_id)}/shots/{shot.id}/{take.id}.mp4"
            take.last_frame_path = str(last_png)
            take.last_frame_url = f"/media/projects/{_project_media_rel(project_id)}/shots/{shot.id}/{take.id}_last.png"
            take.status = "completed"
            take.duration_ms = int((time.monotonic() - t0) * 1000)
            first_completed_id = first_completed_id or take.id
        except Exception as exc:
            if shot_id in cancelled_shots:
                take.status = "cancelled"
                take.error = "Cancelled: winning take already approved"
            else:
                take.status = "failed"
                take.error = str(exc)

        # Re-read in case approve_take ran concurrently during submit_and_wait
        latest_proj = load_project(project_id)
        latest_shot = next((s for s in latest_proj.shots if s.id == shot_id), None)
        if latest_shot:
            for idx_t, t_item in enumerate(latest_shot.takes):
                if t_item.id == take.id:
                    latest_shot.takes[idx_t] = take
                    break
            proj = latest_proj
            shot = latest_shot
        save_project(proj)

    if shot_id not in cancelled_shots:
        still_pending = any(t.status in ("queued", "running") for t in shot.takes)
        if still_pending and only_take_id:
            shot.status = "rendering"
        elif shot.approved_take_id:
            shot.status = "approved"
        else:
            any_ok = any(t.status == "completed" for t in shot.takes)
            shot.status = "ready" if any_ok else "failed"
        save_project(proj)
    return shot.approved_take_id or first_completed_id


async def _run_yolo_batch(
    project_id: str,
    shot_ids: list[str],
    auto_assemble: bool,
    job_epoch: Optional[int] = None,
    comfy_url: Optional[str] = None,
) -> None:
    """Execute a full YOLO continuous chain: enhance prompt -> 1 take -> approve -> chain overlap."""
    first_proj = load_project(project_id)
    first_shot = next((s for s in first_proj.shots if s.id == shot_ids[0]), None) if shot_ids else None
    prev_shot_id: Optional[str] = first_shot.parent_shot_id if first_shot else None
    prev_take_id: Optional[str] = first_shot.parent_take_id if first_shot else None

    for idx, sid in enumerate(shot_ids):
        if job_epoch is not None and job_epoch != stop_all_epoch:
            return
        proj = load_project(project_id)
        shot = next((s for s in proj.shots if s.id == sid), None)
        if not shot:
            continue

        if prev_shot_id and prev_take_id:
            shot.mode = "continue"
            shot.parent_shot_id = prev_shot_id
            shot.parent_take_id = prev_take_id
        else:
            shot.mode = "cut"

        # Auto-enhance the user's plain idea using the prompt rewriter
        idea = (
            shot.user_prompt or shot.yolo_original_prompt
            or shot.raw_prompt
            or shot.sections.detailed_description
            or shot.title
        ).strip()
        asset_map = {a.id: a for a in proj.assets}
        binding = cast_refs.resolve(proj, idea, shot.picture_asset_ids)
        aud_roles: list[str] = []
        if shot.use_album_slice and proj.album_filename:
            aud_roles.append(f"Album slice ({shot.start_sec:.1f}s-{shot.start_sec + shot.duration_sec:.1f}s)")
        for aid in shot.audio_asset_ids:
            asset = asset_map.get(aid)
            if asset:
                aud_roles.append(asset.role or asset.name)

        already_enhanced = shot.yolo_prompt_enhanced or bool(
            shot.sections.subject_definitions.strip() and shot.sections.detailed_description.strip()
        )
        if not already_enhanced or binding.key != shot.reference_key:
            active_render_info.update({
                "project_id": project_id,
                "shot_id": sid,
                "take_id": "enhancing-prompt",
                "state": "rendering",
            })
            try:
                await _ensure_prompt_rewriter_ready()
                sections, compiled, source = await rewrite_prompt(
                    idea=binding.idea,
                    dialogue=shot.dialogue,
                    task="ref2av",
                    duration_sec=shot.duration_sec,
                    aspect_ratio=shot.aspect_ratio,
                    mode=shot.mode,
                    overlap_frames=shot.overlap_frames,
                    picture_roles=binding.roles,
                    picture_paths=binding.paths,
                    audio_roles=aud_roles,
                    llm_base_url="comfy://native" if PROMPT_REWRITER_BACKEND == "comfy" else None,
                )
                shot.sections = sections
                shot.raw_prompt = binding.finalize(sections, compiled)
                shot.reference_key = binding.key
                shot.yolo_prompt_enhanced = True
                shot.prompt_rewrite_source = source
            except Exception:
                if binding.key or shot.reference_key:
                    raise
                logger.exception("YOLO prompt rewrite failed for project %s shot %s", project_id, sid)
        save_project(proj)

        take_id = await _render_single_shot(project_id, sid, job_epoch=job_epoch, comfy_url=comfy_url)
        if (job_epoch is not None and job_epoch != stop_all_epoch) or not take_id:
            return

        # Auto-approve the single take and carry forward into the next shot
        proj = load_project(project_id)
        shot = next((s for s in proj.shots if s.id == sid), None)
        if shot:
            shot.approved_take_id = take_id
            shot.status = "approved"
            save_project(proj)
            studio_settings = load_studio_settings()
            if studio_settings.hf_sync_enabled and studio_settings.hf_sync_repo.strip():
                try:
                    await asyncio.to_thread(_sync_studio_to_hf, studio_settings)
                except Exception as sync_exc:
                    latest = load_project(project_id)
                    latest.last_hf_sync_status = f"Sync error: {sync_exc}"
                    save_project(latest)
        prev_shot_id = sid
        prev_take_id = take_id

    if auto_assemble:
        try:
            assemble_feature(project_id)
        except Exception:
            pass

active_workers: dict[str, dict[str, str]] = {}


def _refresh_active_render_info() -> None:
    if active_workers:
        first = next(iter(active_workers.values()))
        active_render_info.update(first)
    else:
        active_render_info.update({"project_id": "", "shot_id": "", "take_id": "", "state": "idle"})


async def _render_worker(comfy_url: str) -> None:
    """Background worker pinned to one ComfyUI GPU endpoint."""
    while True:
        job = await render_queue.get()
        try:
            kind = job.get("kind", "normal")
            project_id = job["project_id"]
            job_epoch = job.get("epoch")
            if job_epoch is not None and job_epoch != stop_all_epoch:
                continue
            active_workers[comfy_url] = {
                "project_id": project_id,
                "shot_id": job.get("shot_id", ""),
                "take_id": job.get("take_id", ""),
                "state": "rendering",
            }
            _refresh_active_render_info()
            if kind == "yolo":
                await _run_yolo_batch(
                    project_id=project_id,
                    shot_ids=job["shot_ids"],
                    auto_assemble=bool(job.get("auto_assemble", True)),
                    job_epoch=job_epoch,
                    comfy_url=comfy_url,
                )
            elif kind == "take":
                await _render_single_shot(
                    project_id,
                    job["shot_id"],
                    job_epoch=job_epoch,
                    comfy_url=comfy_url,
                    only_take_id=job.get("take_id"),
                )
            else:
                await _render_single_shot(project_id, job["shot_id"], job_epoch=job_epoch, comfy_url=comfy_url)
            if job_epoch is not None and job_epoch != stop_all_epoch:
                continue
            proj = load_project(project_id)
            studio_settings = load_studio_settings()
            should_sync_studio = bool(studio_settings.hf_sync_enabled and studio_settings.hf_sync_repo.strip())
            sync_project_ids: set[str] = set()
            if proj.sync_after_render and proj.hf_sync_repo.strip():
                sync_project_ids.add(proj.id)
            for project_dir in PROJECTS_DIR.iterdir() if PROJECTS_DIR.is_dir() else []:
                project_file = project_dir / "project.json"
                if not project_file.is_file():
                    continue
                try:
                    pending = Project.model_validate_json(project_file.read_text(encoding="utf-8"))
                    if pending.sync_after_render and pending.hf_sync_repo.strip():
                        sync_project_ids.add(pending.id)
                except Exception:
                    continue
            if should_sync_studio:
                try:
                    await asyncio.to_thread(_sync_studio_to_hf, studio_settings)
                except Exception as sync_exc:
                    studio_settings.last_hf_sync_status = f"Sync error: {sync_exc}"
                    save_studio_settings(studio_settings)
            for sync_project_id in sync_project_ids:
                try:
                    await asyncio.to_thread(_sync_project_to_hf_sync, sync_project_id)
                    synced = load_project(sync_project_id)
                    synced.sync_after_render = False
                    save_project(synced)
                except Exception as sync_exc:
                    p_latest = load_project(sync_project_id)
                    p_latest.last_hf_sync_status = f"Sync error: {sync_exc}"
                    save_project(p_latest)
        except Exception as exc:
            logger.exception("Render job failed")
            try:
                failed = load_project(job["project_id"])
                for item in failed.shots:
                    if item.id in job.get("shot_ids", [job.get("shot_id")]):
                        for take in item.takes:
                            if take.status in {"queued", "running"} and job.get("take_id", take.id) == take.id:
                                take.status = "failed"
                                take.error = str(exc)
                                item.status = "failed"
                save_project(failed)
            except Exception:
                logger.exception("Could not record failed render")
        finally:
            active_workers.pop(comfy_url, None)
            _refresh_active_render_info()
            render_queue.task_done()


def _recover_interrupted_renders() -> None:
    # The single Studio process owns an in-memory queue. After restart no
    # worker can collect the old jobs, even if ComfyUI finishes independently.
    for pattern in ("*/project.json", "*/scenes/*/project.json"):
        for path in PROJECTS_DIR.glob(pattern):
            try:
                project = Project.model_validate_json(path.read_text(encoding="utf-8"))
                if _project_json(project.id) != path:
                    continue
                changed = False
                for shot in project.shots:
                    pending = [t for t in shot.takes if t.status in ("queued", "running")]
                    if not pending and shot.status != "rendering":
                        continue
                    for take in pending:
                        take.status = "failed"
                        take.error = ("Studio restarted before recording completion. "
                                      "Check ComfyUI output for this take before retrying.")
                    if shot.approved_take_id:
                        shot.status = "approved"
                    elif any(t.status == "completed" for t in shot.takes):
                        shot.status = "ready"
                    else:
                        shot.status = "failed"
                    changed = True
                if changed:
                    save_project(project)
            except Exception:
                logger.exception("Could not recover interrupted renders in %s", path)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    _recover_interrupted_renders()
    _catalog_entries()
    workers = [asyncio.create_task(_render_worker(url)) for url in COMFY_URLS]
    yield
    for w in workers:
        w.cancel()


app = FastAPI(title="Facade Studios", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
LORAS_ROOT.mkdir(parents=True, exist_ok=True)
app.mount("/media/projects", StaticFiles(directory=str(PROJECTS_DIR)), name="media_projects")


@app.get("/api/agent/v1/capabilities")
def agent_capabilities():
    """Stable negotiation surface for the separately installed agent workstation."""
    return {
        "protocol": "facade-agent",
        "protocol_version": 1,
        "minimum_client_version": "0.1.0",
        "transport": "localhost HTTP over an authenticated SSH connection",
        "features": {
            "named_connection_profiles": True,
            "projects": True,
            "project_wide_prompt": True,
            "soundtrack_upload": True,
            "reference_uploads": ["picture", "audio", "video"],
            "normal_multi_take": True,
            "yolo_continuous_chain": True,
            "yolo_inline_lora_separator": "/////",
            "prompt_rewrite": True,
            "lora_catalog": True,
            "lora_mandatory_keywords": True,
            "civitai_lora_import": True,
            "take_review_and_download": True,
            "take_approval": True,
            "continuation": True,
            "assembly": True,
        },
        "limits": {
            "takes_per_normal_render": {"minimum": 1, "maximum": 8},
            "shot_duration_seconds": {"minimum": 2, "maximum": 15},
            "expected_generation_minutes_per_take": {"minimum": 10, "maximum": 20},
        },
        "safety_boundary": {
            "client_may_control": [
                "projects", "references", "soundtracks", "prompts", "loras",
                "render queues", "takes", "approvals", "continuations", "assembly",
            ],
            "client_may_not_control": [
                "ComfyUI nodes", "workflow JSON", "model files", "server processes", "remote shell",
            ],
        },
    }


async def _openai_engine_health(base_url: str) -> dict:
    """Cheap readiness probe for either local llama-server."""
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            response = await client.get(f"{base_url}/models")
        response.raise_for_status()
        models = response.json().get("data", [])
        return {"online": True, "models": [item.get("id", "") for item in models]}
    except Exception as exc:
        return {"online": False, "error": str(exc)}


async def _prompt_rewriter_health() -> dict:
    if PROMPT_REWRITER_BACKEND != "comfy":
        return await _openai_engine_health(PROMPT_REWRITER_BASE_URL)
    model_dir = COMFY_DIR / "models" / "text_encoders"
    missing = [
        name for name in (COMFY_REWRITER_REF2VA, COMFY_REWRITER_FL2VA)
        if not (model_dir / name).is_file()
    ]
    if missing:
        return {"online": False, "backend": "comfy", "error": f"Missing native prompt model: {', '.join(missing)}"}
    try:
        clip_loader, text_generate, preview_any = await asyncio.gather(
            comfy_object_info("CLIPLoader"),
            comfy_object_info("TextGenerateV2"),
            comfy_object_info("PreviewAny"),
        )
        missing_nodes = [
            name for name, info in (
                ("CLIPLoader", clip_loader),
                ("TextGenerateV2", text_generate),
                ("PreviewAny", preview_any),
            )
            if name not in info
        ]
        if missing_nodes:
            return {
                "online": False,
                "backend": "comfy",
                "error": f"ComfyUI native text-generation node(s) unavailable: {', '.join(missing_nodes)}",
            }
    except Exception as exc:
        return {"online": False, "backend": "comfy", "error": str(exc)}
    return {
        "online": True,
        "backend": "comfy",
        "models": [COMFY_REWRITER_REF2VA, COMFY_REWRITER_FL2VA],
    }


@app.get("/api/system/status")
async def system_status():
    comfy, upscaler, prefixstream, prompt_rewriter, creative_expander = await asyncio.gather(
        h3_engine_health(),
        h3_upscaler_health(),
        h3_prefixstream_health(),
        _prompt_rewriter_health(),
        _openai_engine_health(CREATIVE_BASE_URL),
    )
    models_dir = COMFY_DIR / "models"
    available_unets = sorted(
        p.name for p in (models_dir / "diffusion_models").glob("*.safetensors")
    ) if (models_dir / "diffusion_models").is_dir() else []
    available_set: set[str] = set()
    # Always scan the unified user LoRA dir directly (Path.rglob does not follow symlinks).
    if LORAS_ROOT.is_dir():
        for p in LORAS_ROOT.rglob("*.safetensors"):
            if _is_valid_safetensors(p):
                rel = p.relative_to(LORAS_ROOT).as_posix()
                available_set.add(f"h3_studio/{rel}")
    comfy_loras_root = models_dir / "loras"
    if comfy_loras_root.is_dir():
        for p in comfy_loras_root.rglob("*.safetensors"):
            rel = p.relative_to(comfy_loras_root).as_posix()
            if rel.startswith(("h3_studio/", modes.SYSTEM_DIR + "/")):
                continue
            if _is_valid_safetensors(p):
                available_set.add(rel)
    available_loras = sorted(available_set)
    catalog = _catalog_entries()
    gpus = _probe_all_gpu_stats()
    return {
        "comfy": comfy,
        "engines": {
            "h3": comfy,
            "upscaler": upscaler,
            "prefixstream": prefixstream,
            "prompt_rewriter": prompt_rewriter,
            "creative_expander": creative_expander,
        },
        "gpu": gpus[0] if gpus else None,
        "gpus": gpus,
        "comfy_urls": COMFY_URLS,
        "queue_depth": render_queue.qsize(),
        "active_render": active_render_info,
        "gb10_modes": modes.enabled(),
        "available_unets": available_unets,
        "available_loras": available_loras,
        "lora_catalog": [
            {
                "common_name": entry.common_name,
                "filename": entry.filename,
                "mandatory_keywords": entry.mandatory_keywords,
                "default_strength": entry.default_strength,
            }
            for entry in catalog
        ],
        "lora_catalog_path": str(LORA_CATALOG_PATH),
        "assembly": assembly_status,
        "data_root": str(DATA_ROOT),
        "projects_dir": str(PROJECTS_DIR),
        "outputs_dir": str(OUTPUTS_DIR),
        "loras_dir": str(LORAS_ROOT),
    }


@app.get("/api/health")
def api_health():
    """Fast process-readiness probe used by installers and the source updater."""
    return {"status": "ok", "service": "facade-studios"}


@app.get("/api/projects", response_model=list[Project])
def list_projects():
    items: list[Project] = []
    if PROJECTS_DIR.is_dir():
        for pdir in sorted(PROJECTS_DIR.iterdir()):
            if not pdir.is_dir():
                continue
            pjson = pdir / "project.json"
            if pjson.is_file():
                try:
                    items.append(Project.model_validate_json(pjson.read_text(encoding="utf-8")))
                except Exception:
                    pass
            scenes_dir = pdir / "scenes"
            if scenes_dir.is_dir():
                for sdir in sorted(scenes_dir.iterdir()):
                    sjson = sdir / "project.json"
                    if sjson.is_file():
                        try:
                            items.append(Project.model_validate_json(sjson.read_text(encoding="utf-8")))
                        except Exception:
                            pass
    items.sort(key=lambda x: x.updated_at, reverse=True)
    return items


@app.get("/api/studio/settings", response_model=StudioSettings)
def get_studio_settings():
    return load_studio_settings()


@app.patch("/api/studio/settings", response_model=StudioSettings)
def update_studio_settings(req: UpdateStudioSettingsRequest):
    settings = load_studio_settings()
    if req.hf_sync_repo is not None:
        settings.hf_sync_repo = req.hf_sync_repo.strip()
    if req.hf_sync_enabled is not None:
        settings.hf_sync_enabled = req.hf_sync_enabled
    if req.creative_model is not None:
        settings.creative_model = req.creative_model
    return save_studio_settings(settings)


@app.post("/api/studio/restore-hf")
async def restore_studio_hf(req: RestoreStudioRequest):
    """Bootstrap a completely empty instance directly from its Studio bucket."""
    settings = load_studio_settings()
    settings.hf_sync_repo = req.hf_sync_repo.strip()
    save_studio_settings(settings)
    try:
        restored = await asyncio.to_thread(_pull_studio_from_hf, settings)
        projects = list_projects()
        return {"settings": restored, "project_count": len(projects), "projects": projects}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/studio/sync-hf", response_model=StudioSettings)
async def sync_studio_hf():
    try:
        return await asyncio.to_thread(_sync_studio_to_hf)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/studio/pull-hf", response_model=StudioSettings)
async def pull_studio_hf():
    try:
        return await asyncio.to_thread(_pull_studio_from_hf)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/studio/sync-hf-both", response_model=StudioSettings)
async def sync_studio_hf_both():
    try:
        return await asyncio.to_thread(_two_way_sync_studio_hf)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _slugify_project_id(name: str, base_dir: Path | None = None) -> str:
    """Derive a clean, unique, filesystem-safe slug from a project or scene name."""
    target_dir = base_dir if base_dir is not None else PROJECTS_DIR
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", (name or "").strip().lower()).strip("-_")
    base = cleaned[:60] or "untitled-film"
    candidate = base
    suffix = 2
    while (target_dir / candidate).exists():
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


@app.post("/api/projects", response_model=Project)
def create_project(req: CreateProjectRequest):
    display_name = req.name.strip() or "Untitled Film"
    now = _now_iso()
    parent_id = (req.parent_project_id or "").strip()
    if parent_id:
        # Unwrap if user clicked "+ Scene" while inside an existing scene — nest under the root project.
        parent = load_project(parent_id)
        root_id = parent.parent_project_id or parent.id
        root = load_project(root_id) if root_id != parent.id else parent
        scenes_dir = _project_dir(root_id) / "scenes"
        scenes_dir.mkdir(parents=True, exist_ok=True)
        scene_slug = _slugify_project_id(display_name, base_dir=scenes_dir)
        pid = f"{root_id}{SCENE_ID_SEP}{scene_slug}"
        proj = Project(
            id=pid,
            name=f"{root.name} / {display_name}",
            parent_project_id=root_id,
            scene_name=display_name,
            created_at=now,
            updated_at=now,
            hf_sync_repo=root.hf_sync_repo,
            hf_sync_enabled=root.hf_sync_enabled,
            project_prompt=root.project_prompt,
            reference_scope=root.reference_scope,
            locked_seed=root.locked_seed,
            takes_per_render=root.takes_per_render,
        )
        # Scene assets need local paths so previews and portable backups work.
        members = {aid for entry in root.cast for aid in entry.pictures}
        if members:
            directory = _project_dir(pid) / "assets"
            directory.mkdir(parents=True, exist_ok=True)
            for asset in root.assets:
                if asset.id in members:
                    target = directory / Path(asset.filename).name
                    shutil.copy2(asset.path, target)
                    proj.assets.append(asset.model_copy(update={"path": str(target)}))
            proj.cast = root.cast
        return save_project(proj)

    pid = _slugify_project_id(display_name)
    proj = Project(id=pid, name=display_name, created_at=now, updated_at=now)
    return save_project(proj)


@app.get("/api/projects/{project_id}", response_model=Project)
def get_project(project_id: str):
    return load_project(project_id)


@app.patch("/api/projects/{project_id}/settings", response_model=Project)
def update_project_settings(project_id: str, req: UpdateProjectSettingsRequest):
    proj = load_project(project_id)
    if req.hf_sync_repo is not None:
        proj.hf_sync_repo = req.hf_sync_repo.strip()
    if req.hf_sync_enabled is not None:
        proj.hf_sync_enabled = req.hf_sync_enabled
    if req.takes_per_render is not None:
        proj.takes_per_render = req.takes_per_render
    if req.cast is not None:
        cast_refs.validate(proj, req.cast)
        proj.cast = req.cast
    if req.project_prompt is not None:
        proj.project_prompt = req.project_prompt.strip()
    if req.reference_scope is not None:
        proj.reference_scope = req.reference_scope
    if req.creative_model is not None:
        proj.creative_model = req.creative_model
    if req.clear_locked_seed:
        proj.locked_seed = None
    elif req.locked_seed is not None:
        proj.locked_seed = req.locked_seed
    return save_project(proj)


@app.post("/api/projects/{project_id}/sync-hf", response_model=Project)
async def sync_project_hf(project_id: str):
    try:
        synced = await asyncio.to_thread(_sync_project_to_hf_sync, project_id)
        if active_render_info.get("state") == "rendering":
            synced = load_project(project_id)
            synced.sync_after_render = True
            synced.last_hf_sync_status = "Current files synced; final rendered clips will sync when this render chain finishes."
            return save_project(synced)
        return synced
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/projects/{project_id}/pull-hf", response_model=Project)
async def pull_project_hf(project_id: str):
    try:
        return await asyncio.to_thread(_pull_projects_from_hf_sync, project_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/projects/{project_id}/sync-hf-both", response_model=Project)
async def sync_project_hf_both(project_id: str):
    try:
        synced = await asyncio.to_thread(_two_way_sync_hf_sync, project_id)
        if active_render_info.get("state") == "rendering":
            synced = load_project(project_id)
            synced.sync_after_render = True
            synced.last_hf_sync_status = "Two-way synced; final rendered clips will push when this render chain finishes."
            return save_project(synced)
        return synced
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


_SAFE_UPLOAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")


def _safe_upload_filename(raw_name: str | None, fallback: str) -> str:
    """Sanitize mobile/desktop filenames so URLs and filesystems never break on `#`, `?`, `%`, or spaces."""
    base = Path(raw_name or fallback).name
    stem = Path(base).stem
    ext = Path(base).suffix
    clean_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or Path(fallback).stem
    clean_ext = re.sub(r"[^A-Za-z0-9.]+", "", ext)[:12]
    if clean_ext and not clean_ext.startswith("."):
        clean_ext = f".{clean_ext}"
    if not clean_ext:
        clean_ext = Path(fallback).suffix
    return f"{clean_stem[:100]}{clean_ext}"


def _maybe_convert_heic_to_jpeg(path: Path) -> Path:
    """Convert iPhone HEIC/HEIF images to JPEG when FFmpeg can decode them."""
    if path.suffix.lower() not in {".heic", ".heif"}:
        return path
    dst = path.with_suffix(".jpg")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(path), "-frames:v", "1", "-q:v", "2", str(dst)],
            check=True,
            capture_output=True,
            timeout=30,
        )
        if dst.is_file() and dst.stat().st_size > 0:
            path.unlink(missing_ok=True)
            return dst
    except Exception:
        pass
    return path


def _finalize_album_upload(project_id: str, dst: Path, fname: str) -> Project:
    proj = load_project(project_id)
    dur = _probe_audio_duration(dst)
    proj.album_filename = fname
    proj.album_path = str(dst)
    proj.album_url = f"/media/projects/{_project_media_rel(project_id)}/album/{fname}"
    proj.album_duration_sec = dur
    return save_project(proj)


def _finalize_asset_upload(project_id: str, kind: str, role: str, dst: Path, orig: str, aid: str) -> Project:
    proj = load_project(project_id)
    if kind == "picture":
        converted = _maybe_convert_heic_to_jpeg(dst)
        if converted != dst:
            dst = converted
            orig = f"{Path(orig).stem}.jpg"
    width = height = None
    dur = None
    if kind == "picture":
        try:
            with Image.open(dst) as im:
                width, height = im.size
        except Exception:
            pass
    elif kind in {"audio", "video"}:
        try:
            dur = _probe_audio_duration(dst)
        except Exception:
            pass

    proj.assets.append(AssetItem(
        id=aid,
        kind=kind,  # type: ignore[arg-type]
        name=orig,
        filename=dst.name,
        path=str(dst),
        role=role,
        width=width,
        height=height,
        duration_sec=dur,
    ))
    # When reference_scope is "project", auto-attach every new reference to all existing shots.
    if proj.reference_scope == "project" and role != cast_refs.LIBRARY_ROLE:
        field = {"picture": "picture_asset_ids", "audio": "audio_asset_ids", "video": "video_asset_ids"}[kind]
        for s in proj.shots:
            lst = getattr(s, field)
            if aid not in lst:
                lst.append(aid)
    return save_project(proj)


@app.post("/api/projects/{project_id}/references/toggle", response_model=Project)
def toggle_project_reference(project_id: str, payload: dict):
    """Toggle a reference asset either on one shot or across the entire project depending on reference_scope."""
    proj = load_project(project_id)
    kind = str(payload.get("kind") or "")
    asset_id = str(payload.get("asset_id") or "")
    shot_id = str(payload.get("shot_id") or "")
    if kind not in {"picture", "audio", "video"}:
        raise HTTPException(status_code=400, detail="kind must be picture, audio, or video")
    if not asset_id:
        raise HTTPException(status_code=400, detail="asset_id is required")
    field = {"picture": "picture_asset_ids", "audio": "audio_asset_ids", "video": "video_asset_ids"}[kind]

    if proj.reference_scope == "project":
        # Determine target state from active shot (if provided) or majority presence across shots
        anchor = next((s for s in proj.shots if s.id == shot_id), proj.shots[0] if proj.shots else None)
        currently_attached = bool(anchor and asset_id in getattr(anchor, field))
        for s in proj.shots:
            lst = getattr(s, field)
            if currently_attached:
                setattr(s, field, [x for x in lst if x != asset_id])
            elif asset_id not in lst:
                lst.append(asset_id)
    else:
        shot = next((s for s in proj.shots if s.id == shot_id), None)
        if not shot:
            raise HTTPException(status_code=404, detail="Shot not found")
        lst = getattr(shot, field)
        if asset_id in lst:
            setattr(shot, field, [x for x in lst if x != asset_id])
        else:
            lst.append(asset_id)
    return save_project(proj)


@app.post("/api/uploads/chunk")
async def upload_chunk(
    upload_id: str = Form(...),
    chunk_index: int = Form(...),
    total_chunks: int = Form(...),
    chunk: UploadFile = File(...),
):
    """Receive one slice of a resumable/mobile-friendly chunked upload."""
    if not _SAFE_UPLOAD_ID_RE.match(upload_id):
        raise HTTPException(status_code=400, detail="Invalid upload_id")
    if chunk_index < 0 or total_chunks < 1 or chunk_index >= total_chunks:
        raise HTTPException(status_code=400, detail="Invalid chunk bounds")
    chunk_dir = TMP_UPLOADS_DIR / upload_id
    chunk_dir.mkdir(parents=True, exist_ok=True)
    part_path = chunk_dir / f"part_{chunk_index:06d}"
    with part_path.open("wb") as handle:
        while data := await chunk.read(1024 * 1024):
            handle.write(data)
    return {"status": "ok", "upload_id": upload_id, "chunk_index": chunk_index, "total_chunks": total_chunks}


@app.post("/api/uploads/complete")
def complete_chunked_upload(payload: dict):
    """Assemble uploaded chunks and attach the resulting file to the project."""
    upload_id = str(payload.get("upload_id") or "")
    if not _SAFE_UPLOAD_ID_RE.match(upload_id):
        raise HTTPException(status_code=400, detail="Invalid upload_id")
    try:
        total_chunks = int(payload.get("total_chunks") or 0)
    except Exception:
        total_chunks = 0
    if total_chunks < 1:
        raise HTTPException(status_code=400, detail="total_chunks must be >= 1")

    project_id = str(payload.get("project_id") or "")
    target = str(payload.get("target") or "")
    if not project_id:
        raise HTTPException(status_code=400, detail="project_id is required")
    if target not in {"album", "asset", "color_match"}:
        raise HTTPException(status_code=400, detail="target must be album, asset, or color_match")

    load_project(project_id)
    chunk_dir = TMP_UPLOADS_DIR / upload_id
    if not chunk_dir.is_dir():
        raise HTTPException(status_code=404, detail="Upload session not found or expired")

    parts = [chunk_dir / f"part_{i:06d}" for i in range(total_chunks)]
    missing = [i for i, p in enumerate(parts) if not p.is_file()]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing upload chunk(s): {missing[:5]}")

    raw_name = str(payload.get("filename") or "")
    kind = str(payload.get("kind") or "")
    role = str(payload.get("role") or "")

    aid = f"asset-{uuid.uuid4().hex[:8]}"
    if target == "album":
        fname = _safe_upload_filename(raw_name, "album.mp3")
        dst_dir = _project_dir(project_id) / "album"
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / fname
    elif target == "asset":
        if kind not in {"picture", "audio", "video"}:
            raise HTTPException(status_code=400, detail="kind must be picture, audio, or video")
        fallback_ext = {"picture": ".jpg", "audio": ".mp3", "video": ".mp4"}[kind]
        fname = _safe_upload_filename(raw_name, f"asset_{uuid.uuid4().hex[:6]}{fallback_ext}")
        dst_dir = _project_dir(project_id) / "assets"
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"{aid}_{fname}"
    else:
        fname = _safe_upload_filename(raw_name, "source.mp4")
        dst_dir = _project_dir(project_id) / "color_match"
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / "uploaded_source.mp4"

    with dst.open("wb") as out_handle:
        for p in parts:
            with p.open("rb") as in_handle:
                shutil.copyfileobj(in_handle, out_handle, length=1024 * 1024)

    shutil.rmtree(chunk_dir, ignore_errors=True)

    if target == "album":
        return _finalize_album_upload(project_id, dst, fname)
    if target == "asset":
        return _finalize_asset_upload(project_id, kind, role, dst, fname, aid)
    return {"status": "ok", "filename": fname, "path": str(dst)}


@app.post("/api/projects/{project_id}/album", response_model=Project)
async def upload_album(project_id: str, file: UploadFile = File(...)):
    load_project(project_id)
    assets_dir = _project_dir(project_id) / "album"
    assets_dir.mkdir(parents=True, exist_ok=True)
    fname = _safe_upload_filename(file.filename, "album.mp3")
    dst = assets_dir / fname
    with dst.open("wb") as handle:
        while chunk := await file.read(1024 * 1024):
            handle.write(chunk)
    return _finalize_album_upload(project_id, dst, fname)


def _make_proxy_video(src: Path, dst: Path) -> bool:
    """Create a lightweight CPU-encoded 480p H.264 faststart proxy for fast browser/mobile playback."""
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.stem}.tmp{dst.suffix}")
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(src),
                "-vf", "scale=-2:480",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "64k", "-ac", "2",
                "-movflags", "+faststart",
                str(tmp),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
        if tmp.is_file() and tmp.stat().st_size > 0:
            os.replace(tmp, dst)
            return True
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return False


@app.get("/api/projects/{project_id}/shots/{shot_id}/takes/{take_id}/preview")
async def take_video_preview(project_id: str, shot_id: str, take_id: str):
    """Serve a cached 480p browser proxy for fast playback (falls back to full-res if FFmpeg fails)."""
    proj = load_project(project_id)
    shot = next((s for s in proj.shots if s.id == shot_id), None)
    if not shot:
        raise HTTPException(status_code=404, detail="Shot not found")
    take = next((t for t in shot.takes if t.id == take_id), None)
    if not take or not take.video_path:
        raise HTTPException(status_code=404, detail="Take video not found")
    src = Path(take.video_path)
    if not src.is_file():
        raise HTTPException(status_code=404, detail="Take video file missing on disk")
    proxy = src.with_name(f"{src.stem}_proxy480.mp4")
    if not proxy.is_file() or proxy.stat().st_mtime < src.stat().st_mtime:
        ok = await asyncio.to_thread(_make_proxy_video, src, proxy)
        if not ok:
            return FileResponse(src, media_type="video/mp4")
    return FileResponse(proxy, media_type="video/mp4")


@app.get("/api/projects/{project_id}/shots/{shot_id}/audio-preview")
async def shot_audio_preview(project_id: str, shot_id: str):
    """Return the exact album slice assigned to a shot as a scrub-friendly audio file."""
    proj = load_project(project_id)
    shot = next((item for item in proj.shots if item.id == shot_id), None)
    if shot is None:
        raise HTTPException(status_code=404, detail="Shot not found")
    if not proj.album_path or not Path(proj.album_path).is_file():
        raise HTTPException(status_code=404, detail="No album audio is loaded")

    album_src = Path(proj.album_path)
    start_ms = round(shot.start_sec * 1000)
    duration_ms = round(shot.duration_sec * 1000)
    preview_dir = _project_dir(project_id) / "shots" / shot.id
    preview_path = preview_dir / f"audio_preview_{start_ms}_{duration_ms}.wav"
    stale = not preview_path.is_file() or preview_path.stat().st_mtime_ns < album_src.stat().st_mtime_ns
    if stale:
        await asyncio.to_thread(
            slice_audio_ffmpeg,
            album_src,
            preview_path,
            shot.start_sec,
            shot.duration_sec,
        )
    return FileResponse(
        preview_path,
        media_type="audio/wav",
        filename=f"{shot.title or shot.id}_audio_preview.wav",
    )


@app.post("/api/projects/{project_id}/auto-slice", response_model=Project)
def auto_slice_album(project_id: str, req: AutoSliceRequest):
    proj = load_project(project_id)
    if proj.album_duration_sec <= 0:
        raise HTTPException(status_code=400, detail="Upload an album audio track first.")
    step = max(3.0, min(15.0, float(req.shot_duration_sec)))
    cursor = 0.0
    idx = len(proj.shots) + 1
    created = 0
    while cursor < proj.album_duration_sec - 0.5:
        if req.max_shots and created >= req.max_shots:
            break
        dur = min(step, proj.album_duration_sec - cursor)
        if dur < 2.0:
            break
        sid = f"shot-{uuid.uuid4().hex[:8]}"
        shot = Shot(
            id=sid,
            index=idx,
            title=f"Shot {idx:03d}",
            start_sec=round(cursor, 2),
            duration_sec=round(dur, 2),
            mode="cut",
        )
        proj.shots.append(modes.configure(shot, "production" if modes.enabled() else None))
        cursor += dur
        idx += 1
        created += 1
    return save_project(proj)


@app.post("/api/projects/{project_id}/assets/upload", response_model=Project)
async def upload_asset(
    project_id: str,
    kind: str = Form(...),
    role: str = Form(""),
    file: UploadFile = File(...),
):
    load_project(project_id)
    if kind not in {"picture", "audio", "video"}:
        raise HTTPException(status_code=400, detail="kind must be picture, audio, or video")
    assets_dir = _project_dir(project_id) / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    fallback_ext = {"picture": ".jpg", "audio": ".mp3", "video": ".mp4"}[kind]
    orig = _safe_upload_filename(file.filename, f"asset_{uuid.uuid4().hex[:6]}{fallback_ext}")
    aid = f"asset-{uuid.uuid4().hex[:8]}"
    dst = assets_dir / f"{aid}_{orig}"
    with dst.open("wb") as handle:
        while chunk := await file.read(1024 * 1024):
            handle.write(chunk)
    return _finalize_asset_upload(project_id, kind, role, dst, orig, aid)


@app.post("/api/projects/{project_id}/shots", response_model=Project)
def create_shot(project_id: str, req: CreateShotRequest):
    proj = load_project(project_id)
    idx = len(proj.shots) + 1
    if req.start_sec is not None:
        start = req.start_sec
    elif proj.shots:
        last = proj.shots[-1]
        start = round(last.start_sec + last.duration_sec, 2)
    else:
        start = 0.0

    if proj.reference_scope == "project":
        registered = {aid for entry in proj.cast for aid in entry.pictures}
        inherited_pics = [a.id for a in proj.assets if a.kind == "picture"
                          and a.role != cast_refs.LIBRARY_ROLE and a.id not in registered]
        inherited_auds = [a.id for a in proj.assets if a.kind == "audio"]
        inherited_vids = [a.id for a in proj.assets if a.kind == "video"]
    else:
        # Inherit picture assets from previous shot for visual continuity
        inherited_pics = list(proj.shots[-1].picture_asset_ids) if proj.shots else []
        inherited_auds = []
        inherited_vids = []
    shot = Shot(
        id=f"shot-{uuid.uuid4().hex[:8]}",
        index=idx,
        title=req.title or f"Shot {idx:03d}",
        start_sec=start,
        duration_sec=min(15.0, max(2.0, req.duration_sec)),
        mode=req.mode,
        parent_shot_id=req.parent_shot_id,
        parent_take_id=req.parent_take_id,
        overlap_frames=req.overlap_frames,
        picture_asset_ids=inherited_pics,
        audio_asset_ids=inherited_auds,
        video_asset_ids=inherited_vids,
    )
    proj.shots.append(modes.configure(shot, "production" if modes.enabled() else None))
    return save_project(proj)


@app.patch("/api/projects/{project_id}/shots/{shot_id}", response_model=Project)
def update_shot(project_id: str, shot_id: str, updated: Shot):
    proj = load_project(project_id)
    for i, s in enumerate(proj.shots):
        if s.id == shot_id:
            if updated.generation_mode:
                if not modes.enabled() and updated.generation_mode != s.generation_mode:
                    raise HTTPException(400, "GB10 generation modes are unavailable on this host.")
                modes.configure(updated, updated.generation_mode)
            updated.id = shot_id
            # Never let a prompt/settings edit overwrite server-side render history
            updated.takes = s.takes
            updated.approved_take_id = s.approved_take_id
            updated.status = s.status
            if not updated.raw_prompt.strip() and any([
                updated.sections.subject_definitions,
                updated.sections.detailed_description,
            ]):
                updated.raw_prompt = compile_sections_to_prompt(updated.sections)
            proj.shots[i] = updated
            return save_project(proj)
    raise HTTPException(status_code=404, detail="Shot not found")


CREATIVE_MODELS = {
    "standard": ("unsloth/gemma-3-4b-it-GGUF", "gemma-3-4b-it-Q4_K_M.gguf"),
    "abliterated": ("bartowski/mlabonne_gemma-3-4b-it-abliterated-GGUF", "mlabonne_gemma-3-4b-it-abliterated-Q4_K_M.gguf"),
}
_creative_launch_lock = threading.Lock()
_prompt_launch_lock = threading.Lock()


def _find_llama_server(rewriter_dir: Path) -> Path:
    """Locate the installed llama-server binary across env override, runtime archive, and PATH."""
    candidates: list[Path] = []
    env_bin = (os.environ.get("H3_LLAMA_SERVER") or "").strip()
    if env_bin:
        candidates.append(Path(env_bin).expanduser())
    candidates.append(rewriter_dir / "llama-server")
    # Installer extracts llama.cpp to <rewriter_dir>/runtime/<release>/llama-<release>/llama-server
    candidates.extend(sorted(rewriter_dir.glob("runtime/*/llama-*/llama-server"), reverse=True))
    candidates.extend(sorted(rewriter_dir.glob("runtime/*/llama-server"), reverse=True))
    which_bin = shutil.which("llama-server")
    if which_bin:
        candidates.append(Path(which_bin))

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        f"llama-server executable not found. Checked H3_LLAMA_SERVER, {rewriter_dir}/llama-server, "
        f"{rewriter_dir}/runtime/*/llama-*/llama-server, and PATH. Re-run deploy/remote_setup_gb10.sh."
    )


def _start_prompt_rewriter() -> str:
    """Start the structured H3 prompt server through Supervisor or directly."""
    if shutil.which("supervisorctl"):
        status = subprocess.run(
            ["supervisorctl", "status", "h3-prompt-rewriter"],
            capture_output=True, text=True, check=False, timeout=20,
        )
        if "no such process" not in (status.stdout or "").lower():
            action = "restart" if "RUNNING" in (status.stdout or "") else "start"
            result = subprocess.run(
                ["supervisorctl", action, "h3-prompt-rewriter"],
                capture_output=True, text=True, check=False, timeout=90,
            )
            if result.returncode == 0:
                return f"Supervisor {action} requested for h3-prompt-rewriter"

    with _prompt_launch_lock:
        rewriter_dir = Path(os.environ.get("H3_REWRITER_DIR", "/workspace/h3-rewriter")).expanduser()
        model_dir = Path(
            os.environ.get("H3_PROMPT_MODEL_DIR")
            or os.environ.get("H3_CREATIVE_MODEL_DIR")
            or str(rewriter_dir / "models")
        ).expanduser()
        model = model_dir / "MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-Ref2VA-Q5_K_M.gguf"
        mmproj = model_dir / "mmproj-MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-Ref2VA-F16.gguf"
        if not model.is_file() or not mmproj.is_file():
            raise FileNotFoundError(f"prompt rewriter model or mmproj is missing from {model_dir}")
        llama_server = _find_llama_server(rewriter_dir)
        port = str(urlparse(PROMPT_REWRITER_BASE_URL).port or 8001)
        command = [
            str(llama_server), "--model", str(model), "--mmproj", str(mmproj),
            "--host", "127.0.0.1", "--port", port, "--alias", "h3-ref2va-rewriter",
            "--ctx-size", "32768", "--parallel", "1", "--gpu-layers", "all",
            "--load-mode", "none", "--flash-attn", "on", "--batch-size", "1024",
            "--ubatch-size", "256", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--jinja",
        ]
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{llama_server.parent}:/usr/local/cuda/lib64:{env.get('LD_LIBRARY_PATH', '')}"
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        log_dir = Path(os.environ.get("FACADE_WORKSPACE", "/workspace/facade")) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir / "prompt-rewriter.log").open("ab") as log:
            proc = subprocess.Popen(
                command, cwd=str(llama_server.parent), env=env,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        return f"started prompt rewriter process {proc.pid}"


async def _ensure_prompt_rewriter_ready(timeout_sec: float = 120.0) -> None:
    if PROMPT_REWRITER_BACKEND == "comfy":
        health = await _prompt_rewriter_health()
        if health.get("online"):
            return
        await ensure_comfy_ready(timeout_sec=timeout_sec)
        model_dir = COMFY_DIR / "models" / "text_encoders"
        model_dir.mkdir(parents=True, exist_ok=True)

        def _download_native_models() -> None:
            from huggingface_hub import hf_hub_download

            with _prompt_launch_lock:
                for filename in (COMFY_REWRITER_REF2VA, COMFY_REWRITER_FL2VA):
                    target = model_dir / filename
                    if target.is_file() and target.stat().st_size > 1024 * 1024:
                        continue
                    hf_hub_download(
                        repo_id=COMFY_REWRITER_REPO,
                        filename=filename,
                        local_dir=str(model_dir),
                    )

        await asyncio.to_thread(_download_native_models)
        health = await _prompt_rewriter_health()
        if health.get("online"):
            return
        raise RuntimeError(str(health.get("error") or "native ComfyUI prompt rewriter is unavailable"))

    health = await _openai_engine_health(PROMPT_REWRITER_BASE_URL)
    if health.get("online"):
        return
    detail = await asyncio.to_thread(_start_prompt_rewriter)
    deadline = time.monotonic() + timeout_sec
    last_error = str(health.get("error") or "no response")
    while time.monotonic() < deadline:
        await asyncio.sleep(1.5)
        health = await _openai_engine_health(PROMPT_REWRITER_BASE_URL)
        if health.get("online"):
            return
        last_error = str(health.get("error") or last_error)
    raise RuntimeError(f"{detail}, but Prompt AI did not become healthy: {last_error}")


def _switch_creative_expander_model(mode: str) -> tuple[bool, bool]:
    """Download the chosen Gemma 3 GGUF and start/restart the selected server."""
    repo, filename = CREATIVE_MODELS[mode]
    rewriter_dir = Path(os.environ.get("H3_REWRITER_DIR", "/workspace/h3-rewriter")).expanduser()
    model_dir = Path(os.environ.get("H3_CREATIVE_MODEL_DIR", str(rewriter_dir / "models"))).expanduser()
    model_dir.mkdir(parents=True, exist_ok=True)
    target_path = model_dir / filename
    downloaded = False
    if not target_path.is_file() or target_path.stat().st_size < 1024 * 1024:
        from huggingface_hub import hf_hub_download

        hf_hub_download(repo_id=repo, filename=filename, local_dir=str(model_dir))
        downloaded = True

    port = str(urlparse(CREATIVE_BASE_URL).port or 8012)
    restarted = False
    conf_path = Path("/etc/supervisor/conf.d/h3-prompt-rewriter.conf")
    managed = os.environ.get("H3_CREATIVE_MANAGED", "").strip().lower() in {"1", "true", "yes"}
    conf_text = conf_path.read_text(encoding="utf-8") if conf_path.is_file() else ""
    has_supervisor_program = "[program:h3-creative-expander]" in conf_text
    if not managed and has_supervisor_program and shutil.which("supervisorctl"):
        new_text = re.sub(
            r"(\[program:h3-creative-expander\][\s\S]*?--model\s+)(\S+)",
            lambda m: f"{m.group(1)}{target_path}",
            conf_text,
            count=1,
        )
        new_text = re.sub(
            r"(\[program:h3-creative-expander\][\s\S]*?--port\s+)(\d+)",
            lambda m: f"{m.group(1)}{port}",
            new_text,
            count=1,
        )
        if new_text != conf_text:
            conf_path.write_text(new_text, encoding="utf-8")
            subprocess.run(["supervisorctl", "reread"], check=False, capture_output=True, timeout=30)
            subprocess.run(["supervisorctl", "update"], check=False, capture_output=True, timeout=30)
            subprocess.run(["supervisorctl", "restart", "h3-creative-expander"], check=False, capture_output=True, timeout=60)
            restarted = True
        else:
            res = subprocess.run(["supervisorctl", "start", "h3-creative-expander"], check=False, capture_output=True, text=True, timeout=60)
            if res.returncode != 0:
                subprocess.run(["supervisorctl", "restart", "h3-creative-expander"], check=False, capture_output=True, timeout=60)
            restarted = True
    else:
        with _creative_launch_lock:
            pid_path = Path(os.environ.get("H3_CREATIVE_PID_FILE", "/workspace/facade/creative-expander.pid"))
            if pid_path.is_file():
                try:
                    old_pid = int(pid_path.read_text(encoding="utf-8").strip())
                    os.kill(old_pid, signal.SIGTERM)
                    time.sleep(0.5)
                except (ValueError, ProcessLookupError, PermissionError, OSError):
                    pass
            llama_server = _find_llama_server(rewriter_dir)
            command = [
                str(llama_server), "--model", str(target_path),
                "--host", "127.0.0.1", "--port", port,
                "--alias", "gemma-3-4b-creative", "--ctx-size", "4096",
                "--parallel", "1", "--gpu-layers", "all", "--flash-attn", "on",
            ]
            env = os.environ.copy()
            existing_ld = env.get("LD_LIBRARY_PATH", "")
            cuda_ld = f"{llama_server.parent}:/usr/local/cuda/lib64"
            env["LD_LIBRARY_PATH"] = f"{cuda_ld}:{existing_ld}" if existing_ld else cuda_ld
            env.setdefault("CUDA_VISIBLE_DEVICES", "0")
            log_dir = Path(os.environ.get("FACADE_WORKSPACE", "/workspace/facade")) / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            with (log_dir / "creative-expander.log").open("ab") as log:
                proc = subprocess.Popen(
                    command,
                    cwd=str(llama_server.parent),
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            pid_path.parent.mkdir(parents=True, exist_ok=True)
            pid_path.write_text(str(proc.pid), encoding="utf-8")
            restarted = True
    return downloaded, restarted


async def _ensure_creative_expander_ready(mode: Optional[str] = None, timeout_sec: float = 90.0) -> None:
    """Health-check Gemma, self-start the configured worker, then wait before surfacing an error."""
    chosen = mode or load_studio_settings().creative_model
    health_url = f"{CREATIVE_BASE_URL}/models"
    async with httpx.AsyncClient(timeout=3.0) as client:
        try:
            response = await client.get(health_url)
            if response.status_code < 500:
                return
        except Exception:
            pass
    try:
        await asyncio.to_thread(_switch_creative_expander_model, chosen)
    except Exception as exc:
        raise RuntimeError(f"automatic Gemma launch failed: {exc}") from exc
    deadline = time.monotonic() + timeout_sec
    last_error = "no response"
    while time.monotonic() < deadline:
        await asyncio.sleep(1.5)
        async with httpx.AsyncClient(timeout=3.0) as client:
            try:
                response = await client.get(health_url)
                if response.status_code < 500:
                    return
                last_error = f"HTTP {response.status_code}"
            except Exception as exc:
                last_error = str(exc)
    raise RuntimeError(f"Gemma was started but did not become healthy at {CREATIVE_BASE_URL}: {last_error}")


@app.post("/api/system/engines/{engine}/start")
async def start_engine(engine: str):
    """Start/repair an engine on demand and return its proven health state."""
    try:
        if engine == "h3":
            health = await ensure_h3_engine_ready(timeout_sec=180.0)
        elif engine == "upscaler":
            health = await ensure_h3_upscaler_ready(timeout_sec=180.0)
        elif engine == "prompt_rewriter":
            await _ensure_prompt_rewriter_ready()
            health = await _prompt_rewriter_health()
        elif engine == "creative_expander":
            await _ensure_creative_expander_ready()
            health = await _openai_engine_health(CREATIVE_BASE_URL)
        else:
            raise HTTPException(status_code=404, detail=f"Unknown engine: {engine}")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not start {engine}: {exc}") from exc
    return {"engine": engine, "health": health}


@app.post("/api/projects/{project_id}/creative-model")
async def set_project_creative_model(project_id: str, payload: dict):
    """Compatibility route; creative model selection is machine-wide."""
    mode = str(payload.get("mode") or "").strip().lower()
    if mode not in CREATIVE_MODELS:
        raise HTTPException(status_code=400, detail="mode must be 'standard' or 'abliterated'")
    proj = load_project(project_id)
    try:
        downloaded, restarted = await asyncio.to_thread(_switch_creative_expander_model, mode)
        await _ensure_creative_expander_ready(mode)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to switch creative model: {exc}")
    proj.creative_model = mode  # type: ignore[assignment]
    saved = save_project(proj)
    settings = load_studio_settings()
    settings.creative_model = mode  # type: ignore[assignment]
    save_studio_settings(settings)
    return {
        "project": saved,
        "mode": mode,
        "filename": CREATIVE_MODELS[mode][1],
        "downloaded": downloaded,
        "restarted": restarted,
    }


@app.post("/api/studio/creative-model")
async def set_studio_creative_model(payload: dict):
    mode = str(payload.get("mode") or "").strip().lower()
    if mode not in CREATIVE_MODELS:
        raise HTTPException(status_code=400, detail="mode must be 'standard' or 'abliterated'")
    try:
        downloaded, restarted = await asyncio.to_thread(_switch_creative_expander_model, mode)
        await _ensure_creative_expander_ready(mode)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to start creative model: {exc}")
    settings = load_studio_settings()
    settings.creative_model = mode  # type: ignore[assignment]
    save_studio_settings(settings)
    return {
        "settings": settings,
        "mode": mode,
        "filename": CREATIVE_MODELS[mode][1],
        "downloaded": downloaded,
        "restarted": restarted,
    }


@app.post("/api/prompt/creative-expand")
async def api_creative_expand_prompt(req: CreativeExpandRequest):
    """Expand a brief shot idea with Gemma 3 (token-capped) before H3 structural formatting."""
    if not req.idea.strip():
        raise HTTPException(status_code=400, detail="Enter a shot idea first.")
    project_prompt = ""
    previous_prompt = req.previous_prompt.strip()
    if req.project_id:
        project = load_project(req.project_id)
        project_prompt = project.project_prompt.strip()
        if not previous_prompt and req.shot_id and project.shots:
            ordered = sorted(project.shots, key=lambda s: s.index)
            for idx, s in enumerate(ordered):
                if s.id == req.shot_id and idx > 0:
                    prev = ordered[idx - 1]
                    previous_prompt = (prev.user_prompt or prev.yolo_original_prompt or prev.raw_prompt or "").strip()
                    break
    try:
        await _ensure_creative_expander_ready()
        expanded = await creative_expand_prompt(
            idea=req.idea,
            dialogue=req.dialogue,
            project_prompt=project_prompt,
            previous_prompt=previous_prompt,
            duration_sec=req.duration_sec,
            aspect_ratio=req.aspect_ratio,
            mode=req.mode,
            picture_roles=req.picture_roles,
            audio_roles=req.audio_roles,
            video_roles=req.video_roles,
            lora_names=req.lora_names,
            max_tokens=req.max_tokens,
        )
        return {"expanded_prompt": expanded, "source": "gemma3", "max_tokens": req.max_tokens}
    except CreativeEditError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Creative expander could not be started or reached at {CREATIVE_BASE_URL}: {exc}")


@app.post("/api/prompt/rewrite")
async def api_rewrite_prompt(req: RewritePromptRequest):
    picture_paths: list[str] = []
    project = load_project(req.project_id) if req.project_id else None
    binding = cast_refs.resolve(project, req.idea, req.picture_asset_ids) if project else None
    if len(req.picture_roles) > 9 or (not project and (cast_refs.TAG.search(req.idea) or len(req.picture_asset_ids) > 9)):
        raise HTTPException(422, "Named references require a project and at most nine pictures.")
    if binding:
        picture_paths = binding.paths
    try:
        await _ensure_prompt_rewriter_ready()
    except Exception as exc:
        # Keep the deterministic formatter available, while the engine monitor
        # exposes the failed Prompt AI service and its Start button for repair.
        logger.warning("Prompt AI could not be auto-started; using structured fallback: %s", exc)
    sections, compiled, source = await rewrite_prompt(
        idea=binding.idea if binding else req.idea,
        dialogue=req.dialogue,
        task="ref2av" if binding and binding.key else req.task,
        duration_sec=req.duration_sec,
        aspect_ratio=req.aspect_ratio,
        mode=req.mode,
        overlap_frames=req.overlap_frames,
        picture_roles=binding.roles if binding and binding.paths else req.picture_roles,
        picture_paths=picture_paths,
        audio_roles=req.audio_roles,
        llm_base_url=(
            req.llm_base_url
            or ("comfy://native" if PROMPT_REWRITER_BACKEND == "comfy" else None)
        ),
        llm_model=req.llm_model,
        llm_api_key=req.llm_api_key,
    )
    if binding:
        compiled = binding.finalize(sections, compiled)
    return {"sections": sections, "compiled_prompt": compiled, "source": source,
            "reference_key": binding.key if binding else ""}


@app.post("/api/projects/{project_id}/shots/{shot_id}/render", response_model=Project)
async def queue_shot_render(project_id: str, shot_id: str, req: RenderShotRequest):
    proj = load_project(project_id)
    shot = next((s for s in proj.shots if s.id == shot_id), None)
    if not shot:
        raise HTTPException(status_code=404, detail="Shot not found")

    binding = cast_refs.resolve(proj, shot.user_prompt or shot.yolo_original_prompt, shot.picture_asset_ids)
    if not shot.yolo_batch_id and binding.key != shot.reference_key:
        raise HTTPException(422, "Run Upscale with H3 Prompt AI to apply your reference changes before rendering.")
    seed_is_locked = req.base_seed is None and proj.locked_seed is not None
    base_seed = (
        req.base_seed
        if req.base_seed is not None
        else (proj.locked_seed if proj.locked_seed is not None else random.randint(1, 2**31 - 1))
    )
    is_yolo_shot = bool(shot.yolo_batch_id) or any(t.id.startswith("yolo-") for t in shot.takes)
    if is_yolo_shot:
        shot.takes.append(
            TakeResult(id=f"yolo-{uuid.uuid4().hex[:6]}", seed=base_seed, status="queued")
        )
        shot.approved_take_id = None
        shot.status = "rendering"

        ordered = sorted(proj.shots, key=lambda item: item.index)
        if shot.yolo_batch_id:
            remaining = [
                item for item in ordered
                if item.yolo_batch_id == shot.yolo_batch_id and item.index >= shot.index
            ]
        else:
            # Compatibility for YOLO batches created before batch IDs were persisted.
            remaining = []
            started = False
            for item in ordered:
                if item.id == shot.id:
                    started = True
                if not started:
                    continue
                if not any(t.id.startswith("yolo-") for t in item.takes):
                    break
                if item.id == shot.id or not item.approved_take_id:
                    remaining.append(item)

        save_project(proj)
        await render_queue.put({
            "kind": "yolo",
            "project_id": project_id,
            "shot_ids": [item.id for item in remaining],
            "auto_assemble": shot.yolo_auto_assemble,
            "epoch": stop_all_epoch,
        })
        return proj

    n = max(1, min(8, int(req.num_takes)))
    start_idx = len(shot.takes)
    new_takes = [
        TakeResult(
            id=f"take-{start_idx + i + 1}-{uuid.uuid4().hex[:6]}",
            seed=base_seed if seed_is_locked else base_seed + i * 1000,
            status="queued",
        )
        for i in range(n)
    ]
    shot.takes.extend(new_takes)
    shot.status = "rendering"
    save_project(proj)
    # Dispatch one job per take so multi-GPU workers render takes in parallel.
    for take in new_takes:
        await render_queue.put({
            "kind": "take",
            "project_id": project_id,
            "shot_id": shot_id,
            "take_id": take.id,
            "epoch": stop_all_epoch,
        })
    return proj


@app.post("/api/projects/{project_id}/yolo-run", response_model=Project)
async def queue_yolo_run(project_id: str, req: YoloRunRequest):
    if req.generation_mode and not modes.enabled():
        raise HTTPException(400, "GB10 generation modes are unavailable on this host.")
    generation_mode = (req.generation_mode or "production") if modes.enabled() else None
    if not req.shots:
        raise HTTPException(status_code=400, detail="Add at least one shot for YOLO mode.")
    proj = load_project(project_id)
    cursor = round(proj.shots[-1].start_sec + proj.shots[-1].duration_sec, 2) if proj.shots else 0.0
    base_idx = len(proj.shots) + 1
    created_ids: list[str] = []
    batch_id = f"yolo-batch-{uuid.uuid4().hex[:8]}"

    for i, item in enumerate(req.shots):
        sid = f"shot-{uuid.uuid4().hex[:8]}"
        dur = min(15.0, max(2.0, float(item.duration_sec)))
        idea, inline_common_names = split_yolo_lora_directives(item.idea)
        cast_refs.resolve(proj, idea, item.picture_asset_ids)
        selected_loras: list[str] = []
        seen_loras: set[str] = set()
        catalog = _catalog_entries()
        strength_by_file = {e.filename.casefold(): e.default_strength for e in catalog}
        if inline_common_names:
            for cname in inline_common_names:
                catalog_entry = resolve_common_name(catalog, cname)
                if catalog_entry and catalog_entry.filename.casefold() not in seen_loras:
                    seen_loras.add(catalog_entry.filename.casefold())
                    selected_loras.append(catalog_entry.filename)
        else:
            for raw_name in [*(item.lora_names or []), item.lora_name]:
                clean_name = (raw_name or "").strip()
                if clean_name and clean_name.casefold() not in seen_loras:
                    seen_loras.add(clean_name.casefold())
                    selected_loras.append(clean_name)
        loras = [
            LoraConfig(
                name=_normalize_lora_name(fname),
                strength=strength_by_file.get(_normalize_lora_name(fname).casefold(), item.lora_strength),
                enabled=True,
            )
            for fname in selected_loras
        ]
        shot = Shot(
            id=sid,
            index=base_idx + i,
            title=(item.title or f"YOLO {base_idx + i:03d}").strip(),
            start_sec=cursor,
            duration_sec=dur,
            mode="cut" if i == 0 else "continue",
            overlap_frames=req.overlap_frames,
            megapixels=req.megapixels,
            aspect_ratio=req.aspect_ratio,
            steps=req.steps,
            loras=loras,
            picture_asset_ids=list(item.picture_asset_ids),
            audio_asset_ids=list(item.audio_asset_ids),
            video_asset_ids=list(item.video_asset_ids),
            use_album_slice=req.use_album_slice,
            raw_prompt=idea,
            yolo_batch_id=batch_id,
            yolo_original_prompt=idea,
            yolo_auto_assemble=req.auto_assemble,
            takes=[
                TakeResult(
                    id=f"yolo-{uuid.uuid4().hex[:6]}",
                    seed=proj.locked_seed if proj.locked_seed is not None else random.randint(1, 2**31 - 1),
                    status="queued",
                )
            ],
            status="rendering",
        )
        proj.shots.append(modes.configure(shot, generation_mode))
        created_ids.append(sid)
        cursor = round(cursor + dur, 2)

    save_project(proj)
    await render_queue.put({
        "kind": "yolo",
        "project_id": project_id,
        "shot_ids": created_ids,
        "auto_assemble": req.auto_assemble,
        "epoch": stop_all_epoch,
    })
    return proj


@app.post("/api/render/stop-all")
async def stop_all_renders():
    """Master kill switch: interrupt ComfyUI, drain queue, and cancel all queued/running takes."""
    global stop_all_epoch
    stop_all_epoch += 1

    drained_jobs = 0
    while not render_queue.empty():
        try:
            render_queue.get_nowait()
            render_queue.task_done()
            drained_jobs += 1
        except asyncio.QueueEmpty:
            break

    active_shot_id = active_render_info.get("shot_id", "")
    if active_shot_id:
        cancelled_shots.add(active_shot_id)

    await interrupt_comfy()

    cancelled_takes = 0
    projects_updated = 0
    for pdir in sorted(PROJECTS_DIR.iterdir()) if PROJECTS_DIR.is_dir() else []:
        pjson = pdir / "project.json"
        if not pjson.is_file():
            continue
        try:
            proj = Project.model_validate_json(pjson.read_text(encoding="utf-8"))
        except Exception:
            continue
        changed = False
        for shot in proj.shots:
            shot_had_active = False
            for take in shot.takes:
                if take.status in ("queued", "running"):
                    take.status = "cancelled"
                    take.error = "Stopped by user (Stop All)"
                    cancelled_takes += 1
                    shot_had_active = True
                    changed = True
            if shot_had_active:
                cancelled_shots.add(shot.id)
            if shot.status == "rendering" or shot_had_active:
                if shot.approved_take_id:
                    shot.status = "approved"
                elif any(t.status == "completed" for t in shot.takes):
                    shot.status = "ready"
                else:
                    shot.status = "failed"
                changed = True
        if changed:
            save_project(proj)
            projects_updated += 1

    active_render_info.update({"project_id": "", "shot_id": "", "take_id": "", "state": "idle"})
    return {
        "status": "stopped",
        "cancelled_takes": cancelled_takes,
        "drained_jobs": drained_jobs,
        "projects_updated": projects_updated,
    }


@app.delete("/api/projects/{project_id}/shots/{shot_id}/takes/{take_id}", response_model=Project)
def delete_take(project_id: str, shot_id: str, take_id: str):
    """Remove a failed/cancelled/unwanted take card and its disk artifacts."""
    proj = load_project(project_id)
    shot = next((s for s in proj.shots if s.id == shot_id), None)
    if not shot:
        raise HTTPException(status_code=404, detail="Shot not found")
    target = next((t for t in shot.takes if t.id == take_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Take not found")
    if target.status == "running":
        raise HTTPException(status_code=409, detail="Cannot dismiss a take that is currently running.")

    for raw_path in (target.video_path, target.last_frame_path, target.upscaled_video_path):
        if raw_path:
            p = Path(raw_path)
            p.unlink(missing_ok=True)
            if p.suffix.lower() == ".mp4":
                p.with_name(f"{p.stem}_proxy480.mp4").unlink(missing_ok=True)

    shot.takes = [t for t in shot.takes if t.id != take_id]
    if shot.approved_take_id == take_id:
        shot.approved_take_id = None

    if shot.approved_take_id:
        shot.status = "approved"
    elif any(t.status == "completed" for t in shot.takes):
        shot.status = "ready"
    elif any(t.status in {"queued", "running"} for t in shot.takes):
        shot.status = "rendering"
    elif any(t.status == "failed" for t in shot.takes):
        shot.status = "failed"
    else:
        shot.status = "draft"

    return save_project(proj)


@app.post("/api/projects/{project_id}/shots/{shot_id}/approve", response_model=Project)
async def approve_take(project_id: str, shot_id: str, req: ApproveTakeRequest):
    proj = load_project(project_id)
    shot = next((s for s in proj.shots if s.id == shot_id), None)
    if not shot:
        raise HTTPException(status_code=404, detail="Shot not found")
    take = next((t for t in shot.takes if t.id == req.take_id and t.status == "completed"), None)
    if not take:
        raise HTTPException(status_code=400, detail="Completed take not found")

    shot.approved_take_id = take.id
    shot.status = "approved"

    # Cancel any remaining queued or running takes on this shot
    had_pending = False
    for t in shot.takes:
        if t.id != take.id and t.status in ("queued", "running"):
            t.status = "cancelled"
            t.error = "Cancelled: winning take approved"
            had_pending = True

    if had_pending or active_render_info.get("shot_id") == shot_id:
        cancelled_shots.add(shot_id)
        if active_render_info.get("shot_id") == shot_id and active_render_info.get("state") == "rendering":
            await interrupt_comfy()

    return save_project(proj)


def _probe_video_frame_count(path: Path) -> int:
    """Return the decoded video frame count, preferring ffprobe's counted value."""
    output = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-count_frames",
            "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames,nb_frames",
            "-of", "json", str(path),
        ],
        text=True,
    )
    streams = json.loads(output).get("streams", [])
    if streams:
        for key in ("nb_read_frames", "nb_frames"):
            value = streams[0].get(key)
            if value and value != "N/A":
                return int(value)
    raise RuntimeError(f"Could not count video frames in {path}")


def _has_audio_stream(path: Path) -> bool:
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path),
            ],
            text=True,
        ).strip()
        return bool(out)
    except Exception:
        return False


def _run_ffmpeg(cmd: list[str], label: str = "FFmpeg") -> subprocess.CompletedProcess:
    """Run FFmpeg and surface the actual stderr tail on failure instead of a bare exit code."""
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err_lines = [line.strip() for line in (proc.stderr or "").splitlines() if line.strip()]
        tail = " | ".join(err_lines[-8:]) if err_lines else f"exit code {proc.returncode}"
        raise RuntimeError(f"{label} failed ({proc.returncode}): {tail}")
    return proc


def _probe_video_dimensions(path: Path) -> Optional[tuple[int, int]]:
    """Return (width, height) of the first video stream, or None if unavailable."""
    try:
        output = subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "json", str(path),
            ],
            text=True,
        )
        streams = json.loads(output).get("streams", [])
        if streams:
            w = int(streams[0].get("width") or 0)
            h = int(streams[0].get("height") or 0)
            if w > 0 and h > 0:
                return w, h
    except Exception:
        pass
    return None


def _normalize_assembly_clip(
    src: Path,
    dst: Path,
    shot: Shot,
    fps: int = 24,
    keep_audio: bool = False,
    end_trim_frames: int = 0,
    target_size: Optional[tuple[int, int]] = None,
    take: Optional[TakeResult] = None,
) -> None:
    """Remove a continuation prefix and produce exactly one shot's timeline frames."""
    total_frames = _probe_video_frame_count(src)
    base_overlap = compute_take_overlap_frames(
        shot.mode,
        shot.start_sec,
        shot.overlap_frames,
        take.clip_start_sec if take is not None else None,
        fps=fps,
    )
    overlap = max(0, base_overlap + int(shot.seam_trim_frames)) if shot.mode == "continue" else 0
    start_frame = min(overlap, max(0, total_frames - 1))
    available_frames = max(1, total_frames - start_frame)
    base_content_frames = max(1, round(float(shot.duration_sec) * fps))
    target_content_frames = max(1, base_content_frames + int(end_trim_frames))
    kept_frames = min(available_frames, target_content_frames)
    end_frame = start_frame + kept_frames

    # When no end trim is requested on older renders that included overlap inside duration,
    # stretch only those legacy post-overlap frames so repaired masters keep their promised length.
    timeline_scale = 1.0 if int(end_trim_frames) != 0 else (base_content_frames / float(kept_frames))
    out_frames = kept_frames if int(end_trim_frames) != 0 else base_content_frames
    vf_parts = [
        f"trim=start_frame={start_frame}:end_frame={end_frame}",
        f"setpts={timeline_scale:.12f}*(PTS-STARTPTS)",
        f"fps={fps}",
    ]
    if target_size and target_size[0] > 0 and target_size[1] > 0:
        tw, th = target_size
        vf_parts.extend([
            f"scale={tw}:{th}:force_original_aspect_ratio=decrease",
            f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2",
            "setsar=1",
        ])
    else:
        vf_parts.append("setsar=1")
    video_filter = ",".join(vf_parts)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-i", str(src)]
    if keep_audio:
        start_sec = start_frame / float(fps)
        end_sec = end_frame / float(fps)
        target_sec = out_frames / float(fps)
        if _has_audio_stream(src):
            audio_filter = (
                f"atrim=start={start_sec:.6f}:end={end_sec:.6f},"
                "asetpts=PTS-STARTPTS,"
                "aformat=sample_rates=48000:channel_layouts=stereo"
            )
            cmd.extend([
                "-vf", video_filter,
                "-af", audio_filter,
                "-map", "0:v:0", "-map", "0:a:0",
                "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-ar", "48000",
                "-t", f"{target_sec:.6f}",
            ])
        else:
            cmd.extend([
                "-f", "lavfi", "-t", f"{target_sec:.6f}",
                "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-vf", video_filter,
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-ar", "48000",
                "-shortest",
            ])
    else:
        cmd.extend(["-an", "-vf", video_filter])
    cmd.extend([
        "-frames:v", str(out_frames),
        "-c:v", "libx264", "-preset", "fast", "-crf", "12",
        "-pix_fmt", "yuv420p", "-r", str(fps),
        str(dst),
    ])
    _run_ffmpeg(cmd, label=f"Normalize shot {shot.index + 1}")


def _set_assembly_state(project_id: str, **fields) -> dict:
    current = assembly_status.get(project_id, {
        "state": "idle",
        "percent": 0,
        "step": "",
        "video_url": None,
        "error": None,
    })
    updated = {**current, **fields}
    assembly_status[project_id] = updated
    return updated


@app.post("/api/projects/{project_id}/shots/{shot_id}/seam-preview")
def preview_shot_seam(project_id: str, shot_id: str, payload: dict):
    """Render a fast ~3s preview of the transition from the previous approved shot into this shot."""
    proj = load_project(project_id)
    ordered = sorted(proj.shots, key=lambda x: x.index)
    pos = next((i for i, s in enumerate(ordered) if s.id == shot_id), -1)
    if pos <= 0:
        raise HTTPException(status_code=400, detail="Seam preview requires a previous shot before this one.")
    prev_shot = ordered[pos - 1]
    shot = ordered[pos]

    trim_val = max(-60, min(60, int(payload.get("seam_trim_frames", shot.seam_trim_frames))))
    end_trim_val = max(-60, min(60, int(payload.get("seam_end_trim_frames", shot.seam_end_trim_frames))))
    xfade_val = max(0, min(48, int(payload.get("seam_crossfade_frames", shot.seam_crossfade_frames))))
    shot.seam_trim_frames = trim_val
    shot.seam_end_trim_frames = end_trim_val
    shot.seam_crossfade_frames = xfade_val
    save_project(proj)

    prev_take = next((t for t in prev_shot.takes if t.id == prev_shot.approved_take_id), None)
    cur_take = next((t for t in shot.takes if t.id == shot.approved_take_id), None)
    if not prev_take or not prev_take.video_path or not Path(prev_take.video_path).is_file():
        raise HTTPException(status_code=400, detail="Approve a take on the previous shot first.")
    if not cur_take or not cur_take.video_path or not Path(cur_take.video_path).is_file():
        raise HTTPException(status_code=400, detail="Approve a take on this shot first.")

    fps = 24
    window_frames = 36  # 1.5s on each side of the cut
    prev_src = Path(prev_take.video_path)
    cur_src = Path(cur_take.video_path)
    prev_total = _probe_video_frame_count(prev_src)
    cur_total = _probe_video_frame_count(cur_src)

    prev_base_overlap = compute_take_overlap_frames(
        prev_shot.mode,
        prev_shot.start_sec,
        prev_shot.overlap_frames,
        prev_take.clip_start_sec,
        fps=fps,
    )
    prev_overlap = max(0, prev_base_overlap + int(prev_shot.seam_trim_frames)) if prev_shot.mode == "continue" else 0
    prev_base_end = prev_overlap + max(1, round(float(prev_shot.duration_sec) * fps))
    prev_end = max(prev_overlap + 2, min(prev_total, prev_base_end + end_trim_val))
    prev_start = max(prev_overlap, prev_end - window_frames)

    cur_base_overlap = compute_take_overlap_frames(
        shot.mode,
        shot.start_sec,
        shot.overlap_frames,
        cur_take.clip_start_sec,
        fps=fps,
    )
    effective_overlap = max(0, cur_base_overlap + trim_val) if shot.mode == "continue" else 0
    cur_start = min(effective_overlap, max(0, cur_total - 1))
    cur_end = min(cur_total, cur_start + window_frames)

    seam_dir = _project_dir(project_id) / "shots" / shot.id
    seam_dir.mkdir(parents=True, exist_ok=True)
    p1 = seam_dir / "_seam_prev.mp4"
    p2 = seam_dir / "_seam_cur.mp4"
    out_mp4 = seam_dir / "seam_preview.mp4"

    dims = [d for src in (prev_src, cur_src) if (d := _probe_video_dimensions(src)) is not None]
    target_size: Optional[tuple[int, int]] = None
    if dims:
        max_w = max(w for w, _ in dims)
        max_h = max(h for _, h in dims)
        target_size = (max_w + (max_w % 2), max_h + (max_h % 2))

    def _cut_piece(src: Path, dst: Path, f_start: int, f_end: int) -> None:
        vf_parts = [f"trim=start_frame={f_start}:end_frame={f_end}", "setpts=PTS-STARTPTS", f"fps={fps}"]
        if target_size and target_size[0] > 0 and target_size[1] > 0:
            tw, th = target_size
            vf_parts.extend([
                f"scale={tw}:{th}:force_original_aspect_ratio=decrease",
                f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2",
                "setsar=1",
            ])
        else:
            vf_parts.append("setsar=1")
        vf = ",".join(vf_parts)
        t_start = f_start / float(fps)
        t_end = f_end / float(fps)
        dur = max(0.05, t_end - t_start)
        cmd = ["ffmpeg", "-y", "-i", str(src)]
        if _has_audio_stream(src):
            af = (
                f"atrim=start={t_start:.6f}:end={t_end:.6f},"
                "asetpts=PTS-STARTPTS,"
                "aformat=sample_rates=48000:channel_layouts=stereo"
            )
            cmd.extend(["-vf", vf, "-af", af, "-map", "0:v:0", "-map", "0:a:0", "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-ar", "48000", "-t", f"{dur:.6f}"])
        else:
            cmd.extend(["-f", "lavfi", "-t", f"{dur:.6f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000", "-vf", vf, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-ar", "48000", "-shortest"])
        cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(fps), str(dst)])
        _run_ffmpeg(cmd, label="Cut seam preview piece")

    _cut_piece(prev_src, p1, prev_start, prev_end)
    _cut_piece(cur_src, p2, cur_start, cur_end)
    v_norm = (
        f"[0:v:0]settb=AVTB,fps={fps},setsar=1,format=yuv420p[vn0];"
        f"[1:v:0]settb=AVTB,fps={fps},setsar=1,format=yuv420p[vn1];"
        f"[0:a:0]aformat=sample_rates=48000:channel_layouts=stereo[an0];"
        f"[1:a:0]aformat=sample_rates=48000:channel_layouts=stereo[an1];"
    )
    if xfade_val > 0:
        p1_dur = max(0.1, (prev_end - prev_start) / float(fps))
        xf_dur = min(p1_dur * 0.4, xfade_val / float(fps))
        xf_offset = max(0.0, p1_dur - xf_dur)
        fc = (
            f"{v_norm}"
            f"[vn0][vn1]xfade=transition=fade:duration={xf_dur:.6f}:offset={xf_offset:.6f}[vout];"
            f"[an0][an1]acrossfade=d={xf_dur:.6f}:c1=tri:c2=tri[aout]"
        )
    else:
        fc = f"{v_norm}[vn0][vn1]concat=n=2:v=1:a=0[vout];[an0][an1]concat=n=2:v=0:a=1[aout]"
    _run_ffmpeg(
        [
            "ffmpeg", "-y", "-i", str(p1), "-i", str(p2),
            "-filter_complex", fc,
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            str(out_mp4),
        ],
        label="Render seam preview",
    )
    p1.unlink(missing_ok=True)
    p2.unlink(missing_ok=True)
    return {
        "preview_url": f"/media/projects/{_project_media_rel(project_id)}/shots/{shot.id}/seam_preview.mp4?v={int(time.time() * 1000)}",
        "seam_trim_frames": trim_val,
        "seam_end_trim_frames": end_trim_val,
        "seam_crossfade_frames": xfade_val,
        "effective_overlap": effective_overlap,
    }


@app.post("/api/projects/{project_id}/assemble", response_model=Project)
def assemble_feature(project_id: str):
    proj = load_project(project_id)
    approved_clips: list[tuple[Shot, Path, TakeResult]] = []
    for s in sorted(proj.shots, key=lambda x: x.index):
        if not s.approved_take_id:
            continue
        t = next((tk for tk in s.takes if tk.id == s.approved_take_id), None)
        if t and t.video_path and Path(t.video_path).is_file():
            approved_clips.append((s, Path(t.video_path), t))
    if not approved_clips:
        _set_assembly_state(project_id, state="failed", percent=0, step="No approved takes to assemble.", error="No approved takes to assemble.")
        raise HTTPException(status_code=400, detail="No approved takes to assemble.")

    total = len(approved_clips)
    _set_assembly_state(project_id, state="running", percent=2, step=f"Preparing {total} approved clip(s)…", video_url=None, error=None)

    try:
        out_dir = _project_dir(project_id) / "final"
        out_dir.mkdir(parents=True, exist_ok=True)
        segment_dir = out_dir / "segments"
        normalized_clips: list[Path] = []
        has_soundtrack = bool(proj.album_path and Path(proj.album_path).is_file())
        dims = [d for _, clip, _ in approved_clips if (d := _probe_video_dimensions(clip)) is not None]
        target_size: Optional[tuple[int, int]] = None
        if dims:
            max_w = max(w for w, _ in dims)
            max_h = max(h for _, h in dims)
            target_size = (max_w + (max_w % 2), max_h + (max_h % 2))
        for idx, (shot, clip, take) in enumerate(approved_clips):
            pct = 5 + int((idx / max(1, total)) * 75)
            _set_assembly_state(project_id, state="running", percent=pct, step=f"Normalizing shot {idx + 1}/{total} ({shot.title})…")
            normalized = segment_dir / f"{idx:04d}-{shot.id}.mp4"
            next_end_trim = 0
            if idx + 1 < total and approved_clips[idx + 1][0].mode == "continue":
                next_end_trim = int(approved_clips[idx + 1][0].seam_end_trim_frames)
            _normalize_assembly_clip(
                clip,
                normalized,
                shot,
                keep_audio=not has_soundtrack,
                end_trim_frames=next_end_trim,
                target_size=target_size,
                take=take,
            )
            normalized_clips.append(normalized)

        _set_assembly_state(project_id, state="running", percent=84, step="Concatenating clips…")
        # Concatenate via filter_complex when preserving clip audio so AAC priming
        # samples never overlap/garble at segment boundaries.
        if has_soundtrack:
            concat_txt = out_dir / "concat.txt"
            concat_txt.write_text(
                "".join(f"file '{c.as_posix()}'\n" for c in normalized_clips),
                encoding="utf-8",
            )
            video_only = out_dir / "master_video_only.mp4"
            _run_ffmpeg(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(video_only)],
                label="Concat video-only master",
            )
            master = out_dir / "master_feature.mp4"
            _set_assembly_state(project_id, state="running", percent=92, step="Muxing soundtrack audio…")
            soundtrack_start = max(0.0, float(approved_clips[0][0].start_sec))
            af_args = ["-af", f"atrim=start={soundtrack_start:.6f},asetpts=PTS-STARTPTS"] if soundtrack_start > 0 else []
            _run_ffmpeg(
                [
                    "ffmpeg", "-y",
                    "-i", str(video_only),
                    "-i", str(proj.album_path),
                    "-map", "0:v:0", "-map", "1:a:0",
                    *af_args,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest",
                    str(master),
                ],
                label="Mux soundtrack audio",
            )
        else:
            master = out_dir / "master_feature.mp4"
            inputs: list[str] = []
            for clip_path in normalized_clips:
                inputs.extend(["-i", str(clip_path)])
            fps = 24
            xfades = [
                max(0, min(48, int(approved_clips[i][0].seam_crossfade_frames))) if i > 0 and approved_clips[i][0].mode == "continue" else 0
                for i in range(len(normalized_clips))
            ]
            if any(x > 0 for x in xfades) and len(normalized_clips) > 1:
                durations = [_probe_video_frame_count(p) / float(fps) for p in normalized_clips]
                parts: list[str] = []
                # Normalize every video/audio input to a single timebase, SAR, pixel format, and sample layout.
                for i in range(len(normalized_clips)):
                    parts.append(f"[{i}:v:0]settb=AVTB,fps={fps},setsar=1,format=yuv420p[vn{i}]")
                    parts.append(f"[{i}:a:0]aformat=sample_rates=48000:channel_layouts=stereo[an{i}]")
                v_prev = "[vn0]"
                a_prev = "[an0]"
                cum_dur = durations[0]
                for i in range(1, len(normalized_clips)):
                    xf = xfades[i]
                    is_last = i == len(normalized_clips) - 1
                    v_out = "[vout]" if is_last else f"[vx{i}]"
                    a_out = "[aout]" if is_last else f"[ax{i}]"
                    if xf > 0:
                        xf_dur = min(durations[i - 1] * 0.4, durations[i] * 0.4, xf / float(fps))
                        offset = max(0.0, cum_dur - xf_dur)
                        parts.append(f"{v_prev}[vn{i}]xfade=transition=fade:duration={xf_dur:.6f}:offset={offset:.6f},settb=AVTB,fps={fps},format=yuv420p{v_out}")
                        parts.append(f"{a_prev}[an{i}]acrossfade=d={xf_dur:.6f}:c1=tri:c2=tri{a_out}")
                        cum_dur = cum_dur + durations[i] - xf_dur
                    else:
                        parts.append(f"{v_prev}[vn{i}]concat=n=2:v=1:a=0,settb=AVTB,fps={fps},format=yuv420p{v_out}")
                        parts.append(f"{a_prev}[an{i}]concat=n=2:v=0:a=1{a_out}")
                        cum_dur += durations[i]
                    v_prev = v_out
                    a_prev = a_out
                filter_complex = ";".join(parts)
            else:
                v_norm = "".join(f"[{i}:v:0]settb=AVTB,fps={fps},setsar=1,format=yuv420p[vn{i}];" for i in range(len(normalized_clips)))
                a_norm = "".join(f"[{i}:a:0]aformat=sample_rates=48000:channel_layouts=stereo[an{i}];" for i in range(len(normalized_clips)))
                v_labels = "".join(f"[vn{i}]" for i in range(len(normalized_clips)))
                a_labels = "".join(f"[an{i}]" for i in range(len(normalized_clips)))
                filter_complex = (
                    f"{v_norm}{a_norm}"
                    f"{v_labels}concat=n={len(normalized_clips)}:v=1:a=0[vout];"
                    f"{a_labels}concat=n={len(normalized_clips)}:v=0:a=1[aout]"
                )
            _run_ffmpeg(
                [
                    "ffmpeg", "-y",
                    *inputs,
                    "-filter_complex", filter_complex,
                    "-map", "[vout]", "-map", "[aout]",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                    str(master),
                ],
                label="Stitch master feature",
            )

        proj.assembled_video_url = f"/media/projects/{_project_media_rel(project_id)}/final/master_feature.mp4?v={int(time.time())}"
        saved = save_project(proj)
        _set_assembly_state(project_id, state="completed", percent=100, step="Feature export ready", video_url=proj.assembled_video_url, error=None)
        return saved
    except Exception as exc:
        _set_assembly_state(project_id, state="failed", step=f"Export failed: {exc}", error=str(exc))
        raise


@app.post("/api/projects/{project_id}/assemble/start")
async def start_assemble_feature(project_id: str):
    """Start full feature assembly in the background so the UI can poll live progress."""
    cur = assembly_status.get(project_id)
    if cur and cur.get("state") == "running":
        return cur
    proj = load_project(project_id)
    has_approved = any(
        s.approved_take_id and any(t.id == s.approved_take_id and t.video_path and Path(t.video_path).is_file() for t in s.takes)
        for s in proj.shots
    )
    if not has_approved:
        raise HTTPException(status_code=400, detail="No approved takes to assemble.")
    state = _set_assembly_state(project_id, state="running", percent=1, step="Starting export…", video_url=None, error=None)

    async def _run() -> None:
        try:
            await asyncio.to_thread(assemble_feature, project_id)
        except Exception:
            pass

    asyncio.create_task(_run())
    return state


@app.get("/api/projects/{project_id}/assemble/status")
def get_assemble_status(project_id: str):
    return assembly_status.get(project_id, {
        "state": "idle",
        "percent": 0,
        "step": "",
        "video_url": None,
        "error": None,
    })


@app.get("/api/projects/{project_id}/assemble/download")
def download_assembled_feature(project_id: str):
    import re
    proj = load_project(project_id)
    master = _project_dir(project_id) / "final" / "master_feature.mp4"
    if not master.is_file():
        raise HTTPException(status_code=404, detail="No assembled feature video found yet.")
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", (proj.name or project_id).strip()).strip("_") or project_id
    return FileResponse(master, media_type="video/mp4", filename=f"{safe_name}_master.mp4")


def _set_color_match_state(project_id: str, **fields) -> dict:
    current = color_match_status.get(project_id, {
        "state": "idle",
        "percent": 0,
        "step": "",
        "segment_count": 0,
        "output_url": None,
        "mode": "chain",
        "segment_sec": 12.0,
        "hero_index": 0,
        "strength": 0.85,
        "boundary_previews": {},
        "error": None,
    })
    updated = {**current, **fields}
    color_match_status[project_id] = updated
    return updated


@app.post("/api/projects/{project_id}/color-match/upload")
async def upload_color_match_source(project_id: str, file: UploadFile = File(...)):
    load_project(project_id)
    cm_dir = _project_dir(project_id) / "color_match"
    cm_dir.mkdir(parents=True, exist_ok=True)
    fname = _safe_upload_filename(file.filename, "source.mp4")
    dst = cm_dir / "uploaded_source.mp4"
    with dst.open("wb") as handle:
        while chunk := await file.read(1024 * 1024):
            handle.write(chunk)
    return {"status": "ok", "filename": fname, "path": str(dst)}


@app.post("/api/projects/{project_id}/color-match/start")
async def start_color_match(project_id: str, payload: dict):
    load_project(project_id)
    cur = color_match_status.get(project_id)
    if cur and cur.get("state") == "running":
        return cur

    source_type = str(payload.get("source_type", "assembled"))
    mode = "hero" if str(payload.get("mode", "chain")) == "hero" else "chain"
    segment_sec = max(2.0, min(60.0, float(payload.get("segment_sec", 12.0))))
    hero_index = max(0, int(payload.get("hero_index", 0)))
    strength = max(0.0, min(1.0, float(payload.get("strength", 0.85))))

    cm_dir = _project_dir(project_id) / "color_match"
    if source_type == "upload":
        src_video = cm_dir / "uploaded_source.mp4"
        if not src_video.is_file():
            raise HTTPException(status_code=400, detail="Upload a source video first.")
    else:
        src_video = _project_dir(project_id) / "final" / "master_feature.mp4"
        if not src_video.is_file():
            raise HTTPException(status_code=400, detail="Assemble the feature master first (or upload a video).")

    state = _set_color_match_state(
        project_id,
        state="running",
        percent=1,
        step="Starting color match…",
        segment_count=0,
        output_url=None,
        mode=mode,
        segment_sec=segment_sec,
        hero_index=hero_index,
        strength=strength,
        boundary_previews={},
        error=None,
    )

    def _run_sync() -> None:
        try:
            result = run_color_match_pipeline(
                src_video=src_video,
                work_dir=cm_dir,
                segment_sec=segment_sec,
                mode=mode,  # type: ignore[arg-type]
                hero_index=hero_index,
                strength=strength,
                media_url_prefix=f"/media/projects/{_project_media_rel(project_id)}/color_match",
                progress=lambda pct, step: _set_color_match_state(project_id, state="running", percent=pct, step=step),
            )
            _set_color_match_state(
                project_id,
                state="completed",
                percent=100,
                step=f"Color match complete ({result['segment_count']} segments)",
                segment_count=result["segment_count"],
                output_url=result["output_url"],
                boundary_previews=result["boundary_previews"],
                error=None,
            )
        except Exception as exc:
            _set_color_match_state(project_id, state="failed", step=f"Color match failed: {exc}", error=str(exc))

    asyncio.create_task(asyncio.to_thread(_run_sync))
    return state


@app.get("/api/projects/{project_id}/color-match/status")
def get_color_match_status(project_id: str):
    return color_match_status.get(project_id, {
        "state": "idle",
        "percent": 0,
        "step": "",
        "segment_count": 0,
        "output_url": None,
        "mode": "chain",
        "segment_sec": 12.0,
        "hero_index": 0,
        "strength": 0.85,
        "boundary_previews": {},
        "error": None,
    })


@app.get("/api/projects/{project_id}/color-match/download")
def download_color_matched(project_id: str):
    import re
    proj = load_project(project_id)
    out_mp4 = _project_dir(project_id) / "color_match" / "normalized_final.mp4"
    if not out_mp4.is_file():
        raise HTTPException(status_code=404, detail="No color-matched video found yet.")
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", (proj.name or project_id).strip()).strip("_") or project_id
    return FileResponse(out_mp4, media_type="video/mp4", filename=f"{safe_name}_color_matched.mp4")


def _is_valid_safetensors(path: Path) -> bool:
    """Verify a file has a valid Safetensors binary header (not an HTML error/blob page)."""
    try:
        with path.open("rb") as f:
            raw_length = f.read(8)
            if len(raw_length) != 8:
                return False
            hdr_len = int.from_bytes(raw_length, "little")
            if not 2 <= hdr_len <= 64 * 1024 * 1024:
                return False
            header = f.read(hdr_len)
        if len(header) != hdr_len:
            return False
        payload = json.loads(header.decode("utf-8"))
        return isinstance(payload, dict)
    except Exception:
        return False


def _safe_lora_filename(value: str, fallback: str = "imported-lora.safetensors") -> str:
    """Return one safe, readable filename under the managed LoRA directory."""
    import re

    name = Path(value or fallback).name
    name = re.sub(r"\.safetensors?$", "", name, flags=re.I)
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip(".-_") or "imported-lora"
    return f"{name[:160]}.safetensors"


def _url_with_token(source: str, token: str) -> str:
    from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

    if not token:
        return source
    parsed = urlparse(source)
    query = parse_qsl(parsed.query, keep_blank_values=True)
    if not any(key.casefold() == "token" for key, _ in query):
        query.append(("token", token))
    return urlunparse(parsed._replace(query=urlencode(query)))


async def _resolve_lora_download_urls(
    source: str,
) -> tuple[list[str], str, dict[str, str], str, str]:
    """Resolve a CivitAI/HF source into ordered download candidates and useful display metadata."""
    from urllib.parse import parse_qsl, quote, unquote, urlparse, urlunparse

    src = source.strip()
    parsed = urlparse(src)
    host = (parsed.hostname or "").lower()
    headers: dict[str, str] = {}
    suggested_name = ""
    display_name = ""
    source_kind = "url"

    civitai_hosts = {"civitai.com", "www.civitai.com", "civitai.red", "www.civitai.red", "civitai.green", "civitai.work"}
    if host in civitai_hosts:
        if parsed.scheme != "https":
            raise HTTPException(status_code=400, detail="Use an HTTPS CivitAI URL.")
        source_kind = "civitai"
        token = os.environ.get("CIVITAI_TOKEN") or os.environ.get("CIVITAI_API_TOKEN") or os.environ.get("CIVITAI_API_KEY") or ""
        if token:
            headers["Authorization"] = f"Bearer {token}"
        import re
        download_match = re.search(r"/api/download/models/(\d+)", parsed.path, flags=re.I)
        page_match = re.search(r"/models/(\d+)", parsed.path, flags=re.I)
        if not download_match and not page_match:
            raise HTTPException(status_code=400, detail="Use a CivitAI model page, version link, or direct download URL.")
        api_base = f"https://{host}/api/v1"
        query = dict(parse_qsl(parsed.query, keep_blank_values=True))
        version_id = download_match.group(1) if download_match else query.get("modelVersionId", "")
        version_payload: dict = {}
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            if not version_id and page_match:
                try:
                    r = await client.get(f"{api_base}/models/{page_match.group(1)}", headers=headers)
                    r.raise_for_status()
                    versions = r.json().get("modelVersions") or []
                    if not versions:
                        raise HTTPException(status_code=400, detail="CivitAI returned no versions for that model page.")
                    version_id = str(versions[0].get("id") or "")
                except httpx.HTTPError as exc:
                    raise HTTPException(status_code=502, detail=f"CivitAI model lookup failed: {exc}") from exc
            if not version_id:
                raise HTTPException(status_code=400, detail="Could not identify a CivitAI model version from that URL.")
            try:
                vr = await client.get(f"{api_base}/model-versions/{version_id}", headers=headers)
                vr.raise_for_status()
                version_payload = vr.json()
            except httpx.HTTPError as exc:
                if not download_match:
                    raise HTTPException(status_code=502, detail=f"CivitAI version lookup failed: {exc}") from exc

        files = [f for f in (version_payload.get("files") or []) if str(f.get("name") or "").lower().endswith(".safetensors")]
        requested_file_id = query.get("fileId", "")
        chosen = next((f for f in files if str(f.get("id") or "") == requested_file_id), None)
        chosen = chosen or next((f for f in files if f.get("primary")), None) or (files[0] if files else None)
        if not download_match:
            if not chosen:
                raise HTTPException(status_code=400, detail="That CivitAI version has no .safetensors file.")
            if not chosen.get("id"):
                raise HTTPException(status_code=400, detail="CivitAI did not provide a safetensors file id.")
            src = f"https://{host}/api/download/models/{version_id}?fileId={chosen['id']}"
        suggested_name = str((chosen or {}).get("name") or f"civitai-lora--{version_id}.safetensors")
        model_name = str((version_payload.get("model") or {}).get("name") or "").strip()
        version_name = str(version_payload.get("name") or "").strip()
        display_name = " - ".join(part for part in (model_name, version_name) if part) or f"CivitAI LoRA {version_id}"

        primary = _url_with_token(src, token)
        candidates = [primary]
        # A civitai.red direct URL can be a distinct signed source and must stay exact.
        if host not in {"civitai.red", "www.civitai.red"}:
            for mirror in ("civitai.com", "civitai.green", "civitai.work"):
                if mirror == host.removeprefix("www."):
                    continue
                mirror_url = urlunparse(urlparse(src)._replace(netloc=mirror))
                candidate = _url_with_token(mirror_url, token)
                if candidate not in candidates:
                    candidates.append(candidate)
        return candidates, suggested_name, headers, source_kind, display_name

    if host in {"huggingface.co", "www.huggingface.co"}:
        source_kind = "huggingface"
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
        if token:
            headers["Authorization"] = f"Bearer {token}"
        parts = [unquote(p) for p in parsed.path.split("/") if p]
        if len(parts) >= 5 and parts[2] in {"blob", "resolve"}:
            repo_id = f"{parts[0]}/{parts[1]}"
            rev = parts[3]
            fname_path = "/".join(parts[4:])
            suggested_name = Path(fname_path).name
            src = f"https://huggingface.co/{repo_id}/resolve/{quote(rev, safe='')}/{quote(fname_path, safe='/')}?download=true"
        elif len(parts) == 2:
            from huggingface_hub import list_repo_files
            repo_id = f"{parts[0]}/{parts[1]}"
            st_files = sorted(n for n in list_repo_files(repo_id, token=token or None) if n.lower().endswith(".safetensors"))
            if len(st_files) == 1:
                suggested_name = Path(st_files[0]).name
                src = f"https://huggingface.co/{repo_id}/resolve/main/{quote(st_files[0], safe='/')}?download=true"
            elif not st_files:
                raise HTTPException(status_code=400, detail=f"No .safetensors file found in {repo_id}.")
            else:
                raise HTTPException(status_code=400, detail=f"Multiple .safetensors in {repo_id}; paste the specific file URL.")

    return [src], suggested_name, headers, source_kind, display_name or suggested_name


@app.post("/api/loras/download")
async def download_lora(req: DownloadLoraRequest):
    loras_dir = LORAS_ROOT
    loras_dir.mkdir(parents=True, exist_ok=True)
    # Keep ComfyUI's h3_studio symlink pointing at LORAS_ROOT when running locally
    comfy_link = COMFY_DIR / "models" / "loras" / "h3_studio"
    if not comfy_link.exists() and comfy_link.parent.is_dir():
        try:
            comfy_link.symlink_to(loras_dir)
        except Exception:
            pass
    try:
        common_name = validate_common_name(req.common_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    candidates, suggested_name, headers, source_kind, display_name = await _resolve_lora_download_urls(req.source)

    fallback_name = candidates[0].split("?")[0].rstrip("/").split("/")[-1]
    fname = _safe_lora_filename(req.filename or suggested_name or fallback_name)
    lora_name = f"h3_studio/{fname}"
    existing_name = resolve_common_name(_catalog_entries(), common_name)
    if existing_name and existing_name.filename.casefold() != lora_name.casefold():
        raise HTTPException(
            status_code=400,
            detail=f"Common name {common_name!r} is already assigned to {existing_name.filename}.",
        )
    dst = loras_dir / fname
    tmp = loras_dir / f".{fname}.tmp"
    already_present = dst.is_file() and _is_valid_safetensors(dst)
    if not already_present:
        last_error = "download failed"
        for src in candidates:
            tmp.unlink(missing_ok=True)
            try:
                async with httpx.AsyncClient(follow_redirects=True, timeout=httpx.Timeout(600.0, connect=30.0)) as client:
                    async with client.stream("GET", src, headers={**headers, "User-Agent": "Facade-Studios-LoRA/1.0"}) as resp:
                        resp.raise_for_status()
                        ctype = (resp.headers.get("content-type") or "").lower()
                        if "text/html" in ctype:
                            raise ValueError("CivitAI returned a web page instead of weights")
                        with tmp.open("wb") as f:
                            async for chunk in resp.aiter_bytes(4 * 1024 * 1024):
                                f.write(chunk)
                if not _is_valid_safetensors(tmp):
                    raise ValueError("the completed file is not a valid safetensors tensor")
                os.replace(tmp, dst)
                last_error = ""
                break
            except (httpx.HTTPError, OSError, ValueError) as exc:
                last_error = str(exc)
            finally:
                tmp.unlink(missing_ok=True)
        if last_error:
            raise HTTPException(status_code=502, detail=f"LoRA download failed: {last_error}")
    try:
        upsert_catalog_entry(
            LORA_CATALOG_PATH,
            CatalogEntry(common_name, lora_name, req.mandatory_keywords, req.default_strength),
        )
    except ValueError as exc:
        if not already_present:
            dst.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "status": "ok",
        "lora_name": lora_name,
        "common_name": common_name,
        "mandatory_keywords": req.mandatory_keywords,
        "default_strength": req.default_strength,
        "catalog_path": str(LORA_CATALOG_PATH),
        "path": str(dst),
        "source_kind": source_kind,
        "display_name": display_name or common_name,
        "already_present": already_present,
    }


@app.post("/api/loras/refresh")
def refresh_lora_catalog():
    """Rescan the unified LoRA directory and add any uncataloged .safetensors files to LORA_CATALOG.md."""
    entries = _catalog_entries()
    return {
        "lora_catalog": [
            {
                "common_name": entry.common_name,
                "filename": entry.filename,
                "mandatory_keywords": entry.mandatory_keywords,
                "default_strength": entry.default_strength,
            }
            for entry in entries
        ],
        "lora_catalog_path": str(LORA_CATALOG_PATH),
        "count": len(entries),
    }


@app.patch("/api/loras/catalog")
def update_lora_catalog(req: UpdateLoraCatalogRequest):
    """Edit human-facing LoRA metadata without renaming or moving its weights."""
    entries = _catalog_entries()
    current = next(
        (entry for entry in entries if entry.filename.casefold() == req.filename.strip().casefold()),
        None,
    )
    if current is None:
        raise HTTPException(status_code=404, detail=f"LoRA catalog entry {req.filename!r} was not found.")
    try:
        common_name = validate_common_name(req.common_name)
        updated_entries = upsert_catalog_entry(
            LORA_CATALOG_PATH,
            CatalogEntry(common_name, current.filename, req.mandatory_keywords, req.default_strength),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    updated = next(entry for entry in updated_entries if entry.filename == current.filename)
    return {
        "status": "ok",
        "filename": updated.filename,
        "common_name": updated.common_name,
        "mandatory_keywords": updated.mandatory_keywords,
        "default_strength": updated.default_strength,
    }


if FRONTEND_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="frontend_assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        target = FRONTEND_DIST / full_path
        if full_path and target.is_file():
            return FileResponse(target)
        return FileResponse(
            FRONTEND_DIST / "index.html",
            headers={"Cache-Control": "no-store, max-age=0"},
        )
