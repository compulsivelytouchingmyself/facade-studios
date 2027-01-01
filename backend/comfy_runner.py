"""Headless ComfyUI API client and MiniMax-H3 graph builder (ARM64 & x86_64)."""

from __future__ import annotations

import asyncio
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import httpx


COMFY_URL = os.environ.get("H3_COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
COMFY_URLS: list[str] = [
    u.strip().rstrip("/")
    for u in os.environ.get("H3_COMFY_URLS", "").split(",")
    if u.strip()
] or [COMFY_URL]
COMFY_DIR = Path(os.environ.get("H3_COMFY_DIR", "/workspace/ComfyUI")).expanduser()
COMFY_INPUT_DIR = COMFY_DIR / "input"
COMFY_OUTPUT_DIR = COMFY_DIR / "output"
_comfy_launch_lock = threading.Lock()
_managed_comfy_processes: dict[str, subprocess.Popen] = {}
TEXT_ENCODER_NVFP4 = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
TEXT_ENCODER_INT8 = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
TEXT_ENCODER_BF16 = "qwen3vl_32b_minimax_h3_bf16.safetensors"
H3_UPSCALER_NODE = "MiniMaxH3LatentUpscale2DT8"
H3_CORE_NODE = "MiniMaxH3ReferenceToVideo"
PREFIXSTREAM_CONFIG_NODE = "MiniMaxPrefixCacheConfig"
PREFIXSTREAM_APPLIER_NODE = "MiniMaxPrefixCacheApplier"
PREFIXSTREAM_SAVE_LATENT_NODE = "MiniMaxSaveLatent"
PREFIXSTREAM_LOAD_LATENT_NODE = "MiniMaxLoadLatent"
PREFIXSTREAM_SUPPORTED_FRAMES = (5, 22, 39, 56, 73, 90, 107, 124, 141, 158, 175, 192)
PREFIXSTREAM_DEFAULT_ANCHOR_MODE = "One-Take (智能刷新)"


def _nearest_prefixstream_frames(overlap_frames: int) -> str:
    """Snap an overlap frame count to PrefixStream's supported 17k+5 continuation grid."""
    target = max(5, int(overlap_frames or 39))
    snapped = min(PREFIXSTREAM_SUPPORTED_FRAMES, key=lambda n: abs(n - target))
    return str(snapped)


def _detect_gpu_compute_cap() -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            timeout=2.0,
        ).strip()
        if out:
            return float(out.splitlines()[0].strip())
    except Exception:
        return None
    return None


def resolve_text_encoder_name(
    *,
    env_override: Optional[str] = None,
    comfy_dir: Optional[Path] = None,
    compute_cap: Optional[float] = None,
) -> str:
    """Pick the best MiniMax-H3 Qwen3-VL text encoder for this GPU architecture.

    Blackwell (sm_100+, including GB10 sm_121) uses native NVFP4 AWQ.
    Pre-Blackwell GPUs (H200/H100 sm_90, L40S/4090 sm_89, A100 sm_80) prefer INT8 ConvRot.
    """
    override = (os.environ.get("H3_TEXT_ENCODER", "") if env_override is None else env_override).strip()
    if override:
        return Path(override).name

    te_dir = (comfy_dir or COMFY_DIR) / "models" / "text_encoders"
    cap = _detect_gpu_compute_cap() if compute_cap is None else compute_cap
    if cap is not None and cap < 10.0:
        preferred = [TEXT_ENCODER_INT8, TEXT_ENCODER_BF16, TEXT_ENCODER_NVFP4]
    else:
        preferred = [TEXT_ENCODER_NVFP4, TEXT_ENCODER_INT8, TEXT_ENCODER_BF16]

    if te_dir.is_dir():
        for name in preferred:
            if (te_dir / name).is_file():
                return name
    return preferred[0]


def h3_frame_count(seconds: float, fps: int = 24) -> int:
    """Compute valid MiniMax-H3 frame count: 5 + 17*k (minimum 5)."""
    raw = max(5, round(float(seconds) * fps))
    rem = (raw - 5) % 17
    if rem != 0:
        raw += (17 - rem)
    return raw


def h3_continuation_frame_count(seconds: float, overlap_frames: int, fps: int = 24) -> int:
    """Reserve a continuation prefix without stealing time from the requested shot."""
    content_frames = max(1, round(float(seconds) * fps))
    minimum_total = content_frames + max(0, int(overlap_frames))
    return h3_frame_count(minimum_total / float(fps), fps)


def compute_take_overlap_frames(
    shot_mode: str,
    shot_start_sec: float,
    shot_overlap_frames: int,
    take_clip_start_sec: Optional[float] = None,
    fps: int = 24,
) -> int:
    """Return the exact frame offset where `shot_start_sec` begins inside a rendered take.

    For takes rendered with exact `clip_start_sec` tracking (including PrefixStream
    latent continuations that inherit the parent's full H3 lattice tail), this lands
    on the exact `shot_start_sec` frame with zero seam skip and zero lip-sync drift.
    Legacy takes without `clip_start_sec` fall back to `shot_overlap_frames`.
    """
    if shot_mode != "continue":
        return 0
    if take_clip_start_sec is not None:
        return max(0, round((float(shot_start_sec) - float(take_clip_start_sec)) * fps))
    return max(0, int(shot_overlap_frames))


def plan_shot_audio_and_frames(
    *,
    shot_start_sec: float,
    shot_duration_sec: float,
    continuation_engine: Optional[str],
    overlap_frames: int,
    parent_clip_start_sec: Optional[float] = None,
    parent_frame_count: Optional[int] = None,
    fps: int = 24,
) -> dict[str, Any]:
    """Compute exact H3 lattice frames and soundtrack slice window for a shot.

    Aligns `<Audio 1>` frame-for-frame with the full generated clip (including any
    continuation overlap prefix and trailing H3 5+17k lattice frames):
    - `latent` (PrefixStream): PrefixStream copies the last `ps_overlap` frames of the
      parent's saved AV latent, so frame 0 of this clip is `parent_end_sec - ps_overlap/fps`.
      Planning `frames` from `base_overlap + content_frames` keeps lattice padding bounded
      in `[0, 16]` frames across arbitrarily long continuous chains with zero cumulative drift.
    - `video` (MP4-tail fallback): parent tail ends at `shot_start_sec`, so frame 0 is
      `shot_start_sec - overlap_frames/fps`.
    - `None` (cut): frame 0 is `shot_start_sec`.
    """
    content_frames = max(1, round(float(shot_duration_sec) * fps))

    if continuation_engine == "latent":
        ps_overlap = int(_nearest_prefixstream_frames(overlap_frames))
        if (
            parent_clip_start_sec is not None
            and parent_frame_count is not None
            and int(parent_frame_count) > 0
        ):
            parent_end_sec = float(parent_clip_start_sec) + (int(parent_frame_count) / float(fps))
            clip_start_sec = max(0.0, parent_end_sec - (ps_overlap / float(fps)))
        else:
            clip_start_sec = max(0.0, float(shot_start_sec) - (ps_overlap / float(fps)))
        base_overlap = max(0, round((float(shot_start_sec) - clip_start_sec) * fps))
        needed_frames = max(ps_overlap + 1, base_overlap + content_frames)
        frames = h3_frame_count(needed_frames / float(fps), fps)
        effective_overlap = ps_overlap
    elif continuation_engine == "video":
        effective_overlap = max(0, int(overlap_frames))
        clip_start_sec = max(0.0, float(shot_start_sec) - (effective_overlap / float(fps)))
        frames = h3_continuation_frame_count(shot_duration_sec, effective_overlap, fps)
    else:
        effective_overlap = 0
        clip_start_sec = max(0.0, float(shot_start_sec))
        frames = h3_frame_count(shot_duration_sec, fps)

    audio_duration_sec = max(0.5, frames / float(fps))
    return {
        "frames": frames,
        "clip_start_sec": clip_start_sec,
        "audio_duration_sec": audio_duration_sec,
        "effective_overlap": effective_overlap,
    }


def resolution_from_mp(megapixels: float, aspect_ratio: str) -> tuple[int, int]:
    """Snap width/height to multiples of 32 for the requested MP and aspect ratio."""
    ratios = {
        "16:9 (Widescreen)": 16 / 9,
        "9:16 (Portrait Widescreen)": 9 / 16,
        "21:9 (Ultrawide)": 21 / 9,
        "1:1 (Square)": 1.0,
        "4:3 (Standard)": 4 / 3,
        "3:4 (Portrait Standard)": 3 / 4,
    }
    r = ratios.get(aspect_ratio, 16 / 9)
    target_px = max(0.2, float(megapixels)) * 1_000_000
    w = int(round((target_px * r) ** 0.5 / 32.0)) * 32
    h = int(round((target_px / r) ** 0.5 / 32.0)) * 32
    return max(256, w), max(256, h)


async def comfy_health(comfy_url: Optional[str] = None) -> dict[str, Any]:
    """Check if headless ComfyUI worker(s) are reachable and return system_stats."""
    urls = [comfy_url.rstrip("/")] if comfy_url else COMFY_URLS
    online_workers: list[dict[str, Any]] = []
    errors: list[str] = []
    async with httpx.AsyncClient(timeout=4.0) as client:
        for url in urls:
            try:
                resp = await client.get(f"{url}/system_stats")
                resp.raise_for_status()
                online_workers.append({"url": url, "online": True, "stats": resp.json()})
            except Exception as exc:
                errors.append(f"{url}: {exc}")
    if online_workers:
        return {
            "online": True,
            "stats": online_workers[0]["stats"],
            "workers": online_workers,
            "worker_count": len(urls),
            "online_count": len(online_workers),
        }
    return {"online": False, "error": "; ".join(errors) or "No ComfyUI workers reachable"}


def _launch_comfy_worker(comfy_url: str) -> str:
    """Start a stopped worker through Supervisor, or directly in container mode."""
    with _comfy_launch_lock:
        if shutil.which("supervisorctl"):
            status = subprocess.run(
                ["supervisorctl", "status"], capture_output=True, text=True, timeout=15, check=False
            )
            programs = [
                line.split()[0]
                for line in status.stdout.splitlines()
                if line.strip() and (
                    line.split()[0] == "comfyui-h3"
                    or line.split()[0].startswith("comfyui-h3-")
                    or line.split()[0].startswith("h3-comfyui")
                )
            ]
            if programs:
                for program in programs:
                    subprocess.run(["supervisorctl", "start", program], capture_output=True, timeout=30, check=False)
                return f"requested Supervisor start for {', '.join(programs)}"

        existing = _managed_comfy_processes.get(comfy_url)
        if existing and existing.poll() is None:
            return f"managed ComfyUI process {existing.pid} is already starting"

        parsed = urlparse(comfy_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8188
        command_override = os.environ.get("H3_COMFY_START_COMMAND", "").strip()
        command = shlex.split(command_override) if command_override else [
            sys.executable,
            str(COMFY_DIR / "main.py"),
            "--listen", host,
            "--port", str(port),
            "--disable-auto-launch",
        ]
        vram_flag = os.environ.get("H3_COMFY_VRAM_FLAG", "").strip()
        if not command_override and vram_flag:
            command.extend(shlex.split(vram_flag))
        log_dir = Path(os.environ.get("FACADE_WORKSPACE", "/workspace/facade")) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log = (log_dir / f"comfyui-recovery-{port}.log").open("ab")
        proc = subprocess.Popen(command, cwd=COMFY_DIR, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        _managed_comfy_processes[comfy_url] = proc
        return f"started managed ComfyUI process {proc.pid} on {host}:{port}"


async def ensure_comfy_ready(comfy_url: Optional[str] = None, timeout_sec: float = 120.0) -> dict[str, Any]:
    """Return a healthy worker, attempting a launch/restart before failing."""
    url = (comfy_url or COMFY_URLS[0]).rstrip("/")
    health = await comfy_health(url)
    if health.get("online"):
        return health
    first_error = str(health.get("error") or "worker did not answer")
    try:
        launch_detail = await asyncio.to_thread(_launch_comfy_worker, url)
    except Exception as exc:
        raise RuntimeError(f"H3 worker was offline ({first_error}); automatic launch failed: {exc}") from exc
    deadline = time.monotonic() + timeout_sec
    last_error = first_error
    while time.monotonic() < deadline:
        await asyncio.sleep(2.0)
        health = await comfy_health(url)
        if health.get("online"):
            return health
        last_error = str(health.get("error") or last_error)
    raise RuntimeError(
        f"H3 worker was offline; {launch_detail}, but it did not become healthy within {int(timeout_sec)}s. "
        f"Last health error: {last_error}"
    )


def _ensure_arm64_torchaudio() -> Optional[str]:
    """Install torchaudio via plain pip on ARM64/GB10 when missing; never alter x86_64 pins."""
    if platform.machine().lower() not in {"aarch64", "arm64"}:
        return None
    probe = subprocess.run(
        [sys.executable, "-c", "import torchaudio"],
        capture_output=True, text=True, check=False, timeout=30,
    )
    if probe.returncode == 0:
        return None
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-cache-dir", "torchaudio"],
        check=True, timeout=300,
    )
    return "installed torchaudio for ARM64/GB10"


def _repair_h3_extension_and_restart() -> str:
    """Refresh compatible mutable Core/T8 checkouts and restart source-install workers."""
    extension = COMFY_DIR / "custom_nodes" / "comfyui-minimax-h3-audio-T8"
    details: list[str] = []
    ta_detail = _ensure_arm64_torchaudio()
    if ta_detail:
        details.append(ta_detail)
    if (COMFY_DIR / ".git").is_dir():
        core_dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=COMFY_DIR, capture_output=True, text=True, check=True, timeout=20,
        ).stdout.strip()
        core_dirty_lines = [
            line for line in core_dirty.splitlines()
            if line.strip() and line.strip() != "D output/_output_images_will_be_put_here"
        ]
        if core_dirty_lines:
            raise RuntimeError(f"ComfyUI core has tracked local changes at {COMFY_DIR}; refusing to overwrite them")
        core_pull = subprocess.run(
            ["git", "pull", "--ff-only"], cwd=COMFY_DIR,
            capture_output=True, text=True, check=True, timeout=120,
        )
        details.append((core_pull.stdout or "ComfyUI core updated").strip())
        core_requirements = COMFY_DIR / "requirements.txt"
        if core_requirements.is_file():
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-r", str(core_requirements)],
                check=True, timeout=300,
            )
    if (extension / ".git").is_dir():
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=extension, capture_output=True, text=True, check=True, timeout=20,
        ).stdout.strip()
        if dirty:
            raise RuntimeError(f"T8 H3 extension has tracked local changes at {extension}; refusing to overwrite them")
        pull = subprocess.run(
            ["git", "pull", "--ff-only"], cwd=extension,
            capture_output=True, text=True, check=True, timeout=120,
        )
        details.append((pull.stdout or "T8 extension updated").strip())
        requirements = extension / "requirements.txt"
        if requirements.is_file():
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-r", str(requirements)],
                check=True, timeout=300,
            )
    elif not (extension / "h3_t8" / "nodes_latent_upscale_2d.py").is_file():
        raise RuntimeError(
            f"installed T8 extension at {extension} is immutable and does not contain the official upscaler node"
        )

    if shutil.which("supervisorctl"):
        status = subprocess.run(
            ["supervisorctl", "status"], capture_output=True, text=True, check=False, timeout=20
        )
        programs = [
            line.split()[0]
            for line in status.stdout.splitlines()
            if line.strip() and (
                line.split()[0] == "comfyui-h3" or line.split()[0].startswith("comfyui-h3-")
            )
        ]
        if programs:
            subprocess.run(["supervisorctl", "restart", *programs], check=True, timeout=120)
            details.append(f"restarted {', '.join(programs)}")
            return "; ".join(details)
    raise RuntimeError("the T8 extension is present, but no Supervisor-managed ComfyUI worker was found to restart")


async def h3_engine_health(comfy_url: Optional[str] = None) -> dict[str, Any]:
    """Report whether the core H3 renderer is ready."""
    health = await comfy_health(comfy_url)
    if not health.get("online"):
        return {**health, "node_registered": False}
    try:
        info = await comfy_object_info(H3_CORE_NODE, comfy_url=comfy_url)
        registered = H3_CORE_NODE in info
    except Exception as exc:
        return {**health, "online": False, "node_registered": False, "error": str(exc)}
    if not registered:
        return {
            **health,
            "online": False,
            "process_online": True,
            "node_registered": False,
            "error": f"Required node {H3_CORE_NODE} is not registered",
        }
    return {**health, "online": True, "node_registered": True}


async def h3_upscaler_health(comfy_url: Optional[str] = None) -> dict[str, Any]:
    """Report the learned latent upscaler independently of core H3 readiness."""
    health = await comfy_health(comfy_url)
    if not health.get("online"):
        return {**health, "node_registered": False}
    try:
        info = await comfy_object_info(H3_UPSCALER_NODE, comfy_url=comfy_url)
        registered = H3_UPSCALER_NODE in info
    except Exception as exc:
        return {**health, "online": False, "node_registered": False, "error": str(exc)}
    if not registered:
        return {
            **health,
            "online": False,
            "process_online": True,
            "node_registered": False,
            "error": f"Required node {H3_UPSCALER_NODE} is not registered",
        }
    return {**health, "online": True, "node_registered": True}


async def h3_prefixstream_health(comfy_url: Optional[str] = None) -> dict[str, Any]:
    """Report whether headless PrefixStream latent-continuation nodes are registered."""
    health = await comfy_health(comfy_url)
    if not health.get("online"):
        return {**health, "node_registered": False}
    try:
        applier_info, saver_info = await asyncio.gather(
            comfy_object_info(PREFIXSTREAM_APPLIER_NODE, comfy_url=comfy_url),
            comfy_object_info(PREFIXSTREAM_SAVE_LATENT_NODE, comfy_url=comfy_url),
        )
        registered = (
            PREFIXSTREAM_APPLIER_NODE in applier_info
            and PREFIXSTREAM_SAVE_LATENT_NODE in saver_info
        )
    except Exception as exc:
        return {**health, "online": False, "node_registered": False, "error": str(exc)}
    if not registered:
        return {
            **health,
            "online": False,
            "process_online": True,
            "node_registered": False,
            "error": f"Required nodes {PREFIXSTREAM_APPLIER_NODE}/{PREFIXSTREAM_SAVE_LATENT_NODE} are not registered",
        }
    return {**health, "online": True, "node_registered": True}


async def ensure_h3_engine_ready(comfy_url: Optional[str] = None, timeout_sec: float = 180.0) -> dict[str, Any]:
    """Start or repair the core H3 renderer."""
    url = (comfy_url or COMFY_URLS[0]).rstrip("/")
    health = await h3_engine_health(url)
    if health.get("online"):
        return health
    if health.get("process_online") and not health.get("node_registered"):
        await asyncio.to_thread(_repair_h3_extension_and_restart)
    else:
        await asyncio.to_thread(_launch_comfy_worker, url)
    deadline = time.monotonic() + timeout_sec
    last = health
    while time.monotonic() < deadline:
        await asyncio.sleep(2.0)
        last = await h3_engine_health(url)
        if last.get("online"):
            return last
    raise RuntimeError(f"H3 did not become ready with {H3_CORE_NODE}: {last.get('error', 'no response')}")


async def ensure_h3_upscaler_ready(comfy_url: Optional[str] = None, timeout_sec: float = 180.0) -> dict[str, Any]:
    """Repair/restart ComfyUI and prove the learned latent upscaler node."""
    url = (comfy_url or COMFY_URLS[0]).rstrip("/")
    health = await h3_upscaler_health(url)
    if health.get("online"):
        return health
    if health.get("process_online"):
        await asyncio.to_thread(_repair_h3_extension_and_restart)
    else:
        await asyncio.to_thread(_launch_comfy_worker, url)
    deadline = time.monotonic() + timeout_sec
    last = health
    while time.monotonic() < deadline:
        await asyncio.sleep(2.0)
        last = await h3_upscaler_health(url)
        if last.get("online"):
            return last
    raise RuntimeError(
        f"H3 upscaler did not become ready with {H3_UPSCALER_NODE}: {last.get('error', 'no response')}"
    )


async def interrupt_comfy(comfy_url: Optional[str] = None) -> None:
    """Interrupt running ComfyUI execution and clear pending queues across one or all workers."""
    urls = [comfy_url.rstrip("/")] if comfy_url else COMFY_URLS
    async with httpx.AsyncClient(timeout=5.0) as client:
        for url in urls:
            try:
                await client.post(f"{url}/interrupt")
                await client.post(f"{url}/queue", json={"clear": True})
            except Exception:
                pass


async def comfy_object_info(node_name: Optional[str] = None, comfy_url: Optional[str] = None) -> dict[str, Any]:
    base = (comfy_url or COMFY_URLS[0]).rstrip("/")
    url = f"{base}/object_info/{node_name}" if node_name else f"{base}/object_info"
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.json()


def stage_file_to_comfy_input(
    src_path: str | Path,
    subdir: str = "h3_studio",
    *,
    force: bool = False,
) -> str:
    """Copy a local asset into ComfyUI/input/<subdir>/ and return its relative name."""
    src = Path(src_path)
    target_dir = COMFY_INPUT_DIR / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    dst = target_dir / src.name
    if force or not dst.exists():
        shutil.copy2(src, dst)
    else:
        src_stat = src.stat()
        dst_stat = dst.stat()
        if dst_stat.st_size != src_stat.st_size or dst_stat.st_mtime_ns != src_stat.st_mtime_ns:
            shutil.copy2(src, dst)
    return f"{subdir}/{src.name}"


def slice_audio_ffmpeg(src_audio: Path, dst_wav: Path, start_sec: float, duration_sec: float) -> Path:
    """Extract a sample-accurate audio slice from the album track as 48kHz stereo WAV."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    # Place -ss after -i so compressed formats (MP3/AAC/OGG/Opus) decode accurately
    # to the exact sample instead of snapping to packet boundaries.
    cmd = [
        "ffmpeg", "-y",
        "-i", str(src_audio),
        "-ss", f"{max(0.0, float(start_sec)):.6f}",
        "-t", f"{max(0.5, float(duration_sec)):.6f}",
        "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
        str(dst_wav),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return dst_wav


def extract_last_frame_ffmpeg(video_path: Path, frame_path: Path) -> Path:
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-sseof", "-0.08",
        "-i", str(video_path), "-frames:v", "1", str(frame_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return frame_path


def probe_video_frame_count(video_path: Path) -> int:
    """Count exact video frames in a clip via ffprobe."""
    output = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-count_frames",
            "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames,nb_frames",
            "-of", "json", str(video_path),
        ],
        text=True,
    )
    streams = json.loads(output).get("streams", [])
    if streams:
        for key in ("nb_read_frames", "nb_frames"):
            val = streams[0].get(key)
            if val and val != "N/A":
                return int(val)
    raise RuntimeError(f"Could not count frames in {video_path}")


def extract_tail_clip_ffmpeg(
    video_path: Path,
    dst_clip: Path,
    tail_frames: int,
    fps: int = 24,
    end_frame: Optional[int] = None,
) -> Path:
    """Extract the exact `tail_frames` ending at `end_frame` (or EOF) using frame-accurate trim.

    Passing `end_frame` equal to the parent shot's trimmed assembly end frame eliminates
    dropped/skipped frames caused by H3's 5+17k lattice padding beyond shot duration.
    """
    dst_clip.parent.mkdir(parents=True, exist_ok=True)
    total_frames = probe_video_frame_count(video_path)
    end = min(total_frames, max(1, int(end_frame))) if end_frame is not None else total_frames
    start = max(0, end - max(1, int(tail_frames)))
    vf = f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS"
    start_sec = start / float(fps)
    end_sec = end / float(fps)
    af = f"atrim=start={start_sec:.6f}:end={end_sec:.6f},asetpts=PTS-STARTPTS"

    # Check if source clip contains an audio stream
    has_audio = False
    try:
        probe_a = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(video_path),
            ],
            text=True,
        ).strip()
        has_audio = bool(probe_a)
    except Exception:
        has_audio = False

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vf", vf,
    ]
    if has_audio:
        cmd.extend(["-af", af, "-c:a", "pcm_s16le"])
    else:
        cmd.append("-an")
    cmd.extend([
        "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-r", str(fps),
        str(dst_clip),
    ])
    subprocess.run(cmd, check=True, capture_output=True)
    return dst_clip


def build_h3_workflow_graph(
    *,
    prompt_text: str,
    seed: int,
    width: int,
    height: int,
    frames: int,
    steps: int,
    sampler: str,
    scheduler: str,
    model_name: str,
    use_sparse_attention: bool,
    loras: list[dict[str, Any]],
    picture_rel_paths: list[str],
    audio_rel_paths: list[str],
    filename_prefix: str,
    video_rel_paths: Optional[list[str]] = None,
    continuation_video_rel: Optional[str] = None,
    continuation_latent_path: Optional[str] = None,
    save_latent_enabled: bool = False,
    prefixstream_anchor_mode: str = PREFIXSTREAM_DEFAULT_ANCHOR_MODE,
    overlap_frames: int = 39,
    audio_loader_type: str = "VHS_LoadAudioUpload",
    use_latent_upscale: bool = True,
    latent_upscale_megapixels: float = 1.5,
    latent_upscale_sharpness: int = 1,
) -> dict[str, Any]:
    """Construct a headless ComfyUI API workflow graph for MiniMax-H3 REF2AV."""
    g: dict[str, Any] = {}
    nid = 1

    def add(class_type: str, inputs: dict[str, Any]) -> str:
        nonlocal nid
        key = str(nid)
        nid += 1
        g[key] = {"class_type": class_type, "inputs": inputs}
        return key

    # 1. Core model loaders (pinned in VRAM when --highvram is enabled)
    unet_node = add("UNETLoader", {"unet_name": model_name, "weight_dtype": "default"})
    clip_node = add("CLIPLoader", {
        "clip_name": resolve_text_encoder_name(),
        "type": "minimax",
        "device": "default",
    })
    vvae_node = add("VAELoader", {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"})
    avae_node = add("VAELoader", {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"})

    model_out = [unet_node, 0]

    # Optional LoRA chain
    for lora in loras:
        if lora.get("enabled") and lora.get("name"):
            lnode = add("LoraLoaderModelOnly", {
                "model": model_out,
                "lora_name": lora["name"],
                "strength_model": float(lora.get("strength", 1.0)),
            })
            model_out = [lnode, 0]

    # Sigma shift (H3 default 12 / 3)
    shift_node = add("MiniMaxH3SigmaShift", {
        "model": model_out,
        "shift_video": 12.0,
        "shift_audio": 3.0,
    })
    model_out = [shift_node, 0]

    # Optional BlockSparseAttention (SLA)
    if use_sparse_attention:
        attn_node = add("BlockSparseAttention", {
            "model": model_out,
            "selection": "sla",
            "selection.keep_percent": 20,
            "start_percent": 0.2,
            "end_percent": 1.0,
            "dense_blocks": "",
            "min_tokens": 12288,
            "extra_tokens": 256,
            "sink_conditioning": "exact_kv_and_rows",
            "verbose": False,
        })
        model_out = [attn_node, 0]

    # 2. Load reference pictures (<Picture 1..9>), videos (<Video 1..3>), and audios (<Audio 1..3>)
    ref_inputs: dict[str, Any] = {
        "clip": [clip_node, 0],
        "prompt": prompt_text,
        "width": width,
        "height": height,
        "length": frames,
        "ref_image_size": "max",
        "vae": [vvae_node, 0],
        "audio_vae": [avae_node, 0],
    }

    if len(picture_rel_paths) > 9:
        raise ValueError("H3 supports at most nine picture references per shot.")
    for idx, pic_rel in enumerate(picture_rel_paths):
        img_node = add("LoadImage", {"image": pic_rel})
        ref_inputs[f"ref_images.ref_image_{idx}"] = [img_node, 0]

    for idx, vid_rel in enumerate((video_rel_paths or [])[:3]):
        vid_node = add("VHS_LoadVideo", {
            "video": vid_rel,
            "force_rate": 24,
            "custom_width": width,
            "custom_height": height,
            "frame_load_cap": 0,
            "skip_first_frames": 0,
            "select_every_nth": 1,
        })
        ref_inputs[f"ref_videos.ref_video_{idx}"] = [vid_node, 0]

    for idx, aud_rel in enumerate(audio_rel_paths[:3]):
        if audio_loader_type == "LoadAudio":
            aud_node = add("LoadAudio", {"audio": aud_rel})
        else:
            aud_node = add("VHS_LoadAudioUpload", {
                "audio": aud_rel,
                "start_time": 0,
                "duration": 0,
            })
        ref_inputs[f"ref_audios.ref_audio_{idx}"] = [aud_node, 0]

    ref2v_node = add("MiniMaxH3ReferenceToVideo", ref_inputs)
    cond_out = [ref2v_node, 0]
    latent_out = [ref2v_node, 1]

    # 3. Seamless video continuation:
    #    - Preferred: PrefixStream native latent-to-latent continuation (zero VAE round-trip).
    #    - Fallback: MP4 tail clip overlap + H3ApplyEditMask + MiniMaxH3AddGuide.
    if continuation_latent_path:
        load_ctx = add(PREFIXSTREAM_LOAD_LATENT_NODE, {
            "latent_path": str(continuation_latent_path),
            "clip_index": 1,
        })
        ps_config = add(PREFIXSTREAM_CONFIG_NODE, {
            "cache_mode": "Native Masked AV (Recommended)",
            "continuation_frames": _nearest_prefixstream_frames(overlap_frames),
            "audio_tail_carryover": "Match Video Handover",
            "audio_feather_ticks": 0,
            "video_context_denoise": 0.0,
            "audio_continuation_mode": "Auto (Recommended)",
            "anchor_sink_mode": prefixstream_anchor_mode or PREFIXSTREAM_DEFAULT_ANCHOR_MODE,
            "tail_noise_aug": 0.0,
            "spectral_clamp_strength": 0.0,
            "dit_feature_guard": 0.55,
            "ref_lighting_balance": 1.6,
        })
        ps_applier = add(PREFIXSTREAM_APPLIER_NODE, {
            "model": model_out,
            "conditioning": cond_out,
            "cache_config": [ps_config, 0],
            "context_latent": [load_ctx, 0],
            "target_latent": latent_out,
        })
        model_out = [ps_applier, 0]
        cond_out = [ps_applier, 1]
        latent_out = [ps_applier, 3]
    elif continuation_video_rel:
        load_vid = add("VHS_LoadVideo", {
            "video": continuation_video_rel,
            "force_rate": 24,
            "custom_width": width,
            "custom_height": height,
            "frame_load_cap": overlap_frames,
            "skip_first_frames": 0,
            "select_every_nth": 1,
        })
        empty_av = add("EmptyMiniMaxH3LatentAV", {
            "width": width,
            "height": height,
            "length": frames,
        })
        non_overlap = max(1, frames - overlap_frames)
        fade_last_frame = max(1, overlap_frames - 1)
        fade_mask = add("CreateFadeMaskAdvanced", {
            "points_string": f"0:(0.0),\n{fade_last_frame}:(1.0)",
            "invert": False,
            "frames": overlap_frames,
            "width": 32,
            "height": 32,
            "interpolation": "ease_in",
        })
        white_img = add("EmptyImage", {
            "width": 32,
            "height": 32,
            "batch_size": non_overlap,
            "color": 16777215,
        })
        white_mask = add("ImageToMask", {"image": [white_img, 0], "channel": "red"})
        concat_mask = add("MaskBatchMulti", {
            "inputcount": 2,
            "mask_1": [fade_mask, 0],
            "mask_2": [white_mask, 0],
        })
        edit_mask = add("H3ApplyEditMask", {
            "latent": [empty_av, 0],
            "vae": [vvae_node, 0],
            "source_video": [load_vid, 0],
            "mask": [concat_mask, 0],
            "overlap_frames": overlap_frames,
        })
        latent_out = [edit_mask, 0]
        # Audio guide on overlap if continuation video has audio
        add_guide = add("MiniMaxH3AddGuide", {
            "positive": cond_out,
            "latent": latent_out,
            "vae": [vvae_node, 0],
            "audio_vae": [avae_node, 0],
            "audio": [load_vid, 2],
            "frame_idx": 0,
        })
        cond_out = [add_guide, 0]

    # 4. Sampling
    noise_node = add("RandomNoise", {"noise_seed": int(seed)})
    guider_node = add("BasicGuider", {"model": model_out, "conditioning": cond_out})
    sampler_node = add("KSamplerSelect", {"sampler_name": sampler})
    # TriPRISM's documented ``beta57`` schedule is ComfyUI's beta scheduler
    # with an explicit alpha/beta shape, not a registered BasicScheduler name.
    if scheduler == "beta57":
        sched_node = add("BetaSamplingScheduler", {
            "model": model_out,
            "steps": int(steps),
            "alpha": 0.5,
            "beta": 0.7,
        })
    else:
        sched_node = add("BasicScheduler", {
            "model": model_out,
            "scheduler": scheduler,
            "steps": int(steps),
            "denoise": 1.0,
        })
    adv_sampler = add("SamplerCustomAdvanced", {
        "noise": [noise_node, 0],
        "guider": [guider_node, 0],
        "sampler": [sampler_node, 0],
        "sigmas": [sched_node, 0],
        "latent_image": latent_out,
    })

    # Optional Pass-1 AV latent persistence for lossless continuation on subsequent shots.
    if save_latent_enabled:
        add(PREFIXSTREAM_SAVE_LATENT_NODE, {
            "latent": [adv_sampler, 0],
            "filename_prefix": f"{filename_prefix}_latent",
            "clip_index": 1,
        })

    # 5. Optional learned H3 spatial upscale on the joint AV latent. This is
    # the official T8 GPU path; placing it before VAE decode avoids falling
    # back to a CPU pixel-space resize and preserves the audio latent exactly.
    final_latent: list[Any] = [adv_sampler, 0]
    source_megapixels = (width * height) / 1_000_000.0
    if use_latent_upscale and float(latent_upscale_megapixels) > source_megapixels * 1.01:
        latent_upscale = add("MiniMaxH3LatentUpscale2DT8", {
            "av_latent": final_latent,
            "model_name": "minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors",
            "sharpness": max(1, min(6, int(latent_upscale_sharpness))),
            "size_mode": "target_megapixels",
            "scale_by": 2.0,
            "target_megapixels": float(latent_upscale_megapixels),
            "target_width": width,
            "target_height": height,
            "aspect_policy": "preserve_source",
            "max_anisotropy": 1.05,
            "precision": "fp16",
            "chunk_frames": 8,
            "release_policy": "keep_loaded",
        })
        final_latent = [latent_upscale, 0]

    # 6. Decode & Save MP4
    v_decode = add("VAEDecode", {"samples": final_latent, "vae": [vvae_node, 0]})
    a_decode = add("VAEDecodeAudio", {"samples": final_latent, "vae": [avae_node, 0]})
    add("VHS_VideoCombine", {
        "images": [v_decode, 0],
        "audio": [a_decode, 0],
        "frame_rate": 24,
        "loop_count": 0,
        "filename_prefix": filename_prefix,
        "format": "video/h264-mp4",
        "pix_fmt": "yuv420p",
        "crf": 14,
        "save_metadata": True,
        "trim_to_audio": False,
        "pingpong": False,
        "save_output": True,
    })
    return g


async def submit_and_wait(
    graph: dict[str, Any],
    timeout_sec: float = 1800.0,
    comfy_url: Optional[str] = None,
) -> list[Path]:
    """Queue a workflow graph on a headless ComfyUI worker and poll /history until output files exist."""
    base = (comfy_url or COMFY_URLS[0]).rstrip("/")
    client_id = str(uuid.uuid4())
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{base}/prompt",
            json={"prompt": graph, "client_id": client_id},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"ComfyUI rejected prompt ({resp.status_code}): {resp.text}")
        prompt_id = resp.json()["prompt_id"]

    deadline = time.monotonic() + timeout_sec
    async with httpx.AsyncClient(timeout=15.0) as client:
        while time.monotonic() < deadline:
            hist_resp = await client.get(f"{base}/history/{prompt_id}")
            if hist_resp.status_code == 200:
                data = hist_resp.json()
                if prompt_id in data:
                    entry = data[prompt_id]
                    status = entry.get("status", {})
                    if status.get("status_str") == "error":
                        raise RuntimeError(f"ComfyUI execution error: {json.dumps(status.get('messages', []))}")
                    outputs: list[Path] = []
                    for node_out in entry.get("outputs", {}).values():
                        for key in ("gifs", "videos"):
                            for item in node_out.get(key, []):
                                sub = item.get("subfolder", "")
                                fname = item.get("filename", "")
                                if fname:
                                    p = COMFY_OUTPUT_DIR / sub / fname if sub else COMFY_OUTPUT_DIR / fname
                                    if p.exists():
                                        outputs.append(p)
                    if outputs:
                        return outputs
            await asyncio.sleep(2.0)
    raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {timeout_sec}s")


async def submit_text_and_wait(
    graph: dict[str, Any],
    output_node: str,
    timeout_sec: float = 300.0,
    comfy_url: Optional[str] = None,
) -> str:
    """Run a native ComfyUI text-generation graph and return its string output."""
    base = (comfy_url or COMFY_URLS[0]).rstrip("/")
    client_id = str(uuid.uuid4())
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(f"{base}/prompt", json={"prompt": graph, "client_id": client_id})
        if response.status_code != 200:
            raise RuntimeError(f"ComfyUI rejected text prompt ({response.status_code}): {response.text}")
        prompt_id = response.json()["prompt_id"]

    deadline = time.monotonic() + timeout_sec
    async with httpx.AsyncClient(timeout=15.0) as client:
        while time.monotonic() < deadline:
            response = await client.get(f"{base}/history/{prompt_id}")
            if response.status_code == 200:
                data = response.json()
                if prompt_id in data:
                    entry = data[prompt_id]
                    status = entry.get("status", {})
                    if status.get("status_str") == "error":
                        raise RuntimeError(f"ComfyUI text generation error: {json.dumps(status.get('messages', []))}")
                    node_output = entry.get("outputs", {}).get(output_node, {})
                    for key in ("text", "generated_text", "strings", "result"):
                        value = node_output.get(key)
                        if isinstance(value, str) and value.strip():
                            return value.strip()
                        if isinstance(value, list):
                            for item in value:
                                if isinstance(item, str) and item.strip():
                                    return item.strip()
                    for value in node_output.values():
                        if isinstance(value, list):
                            for item in value:
                                if isinstance(item, str) and item.strip():
                                    return item.strip()
                    raise RuntimeError(f"ComfyUI text node completed without text output: {json.dumps(node_output)}")
            await asyncio.sleep(1.0)
    raise TimeoutError(f"ComfyUI text prompt {prompt_id} timed out after {timeout_sec}s")
