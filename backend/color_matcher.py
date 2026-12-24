"""Segment-locked CIE LAB color matching via 16-bit Hald CLUTs (pure NumPy + Pillow + FFmpeg)."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Callable, Literal, Optional

import numpy as np
from PIL import Image


ProgressFn = Callable[[int, str], None]


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (np.maximum(c, 1e-12) ** (1.0 / 2.4)) - 0.055)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB float32/float64 array in [0, 1] (..., 3) to CIE LAB (D65)."""
    lin = _srgb_to_linear(rgb.astype(np.float64))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    # sRGB D65 -> XYZ normalized by white point (0.95047, 1.0, 1.08883)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    delta = 6.0 / 29.0
    d3 = delta ** 3
    k = 1.0 / (3.0 * delta * delta)

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > d3, np.cbrt(np.maximum(t, 0.0)), k * t + 4.0 / 29.0)

    fx, fy, fz = f(x), f(y), f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    bb = 200.0 * (fy - fz)
    return np.stack([L, a, bb], axis=-1)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE LAB (D65) array (..., 3) to sRGB float64 in [0, 1]."""
    L, a, bb = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - bb / 200.0

    delta = 6.0 / 29.0
    def finv(t: np.ndarray) -> np.ndarray:
        return np.where(t > delta, t ** 3, 3.0 * delta * delta * (t - 4.0 / 29.0))

    x = finv(fx) * 0.95047
    y = finv(fy) * 1.00000
    z = finv(fz) * 1.08883

    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    return _linear_to_srgb(np.stack([r, g, b], axis=-1))


def compute_lab_stats(rgb01: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean, std) arrays of shape (3,) in CIE LAB."""
    lab = srgb_to_lab(rgb01)
    mean = lab.mean(axis=(0, 1))
    std = np.maximum(lab.std(axis=(0, 1)), 1e-4)
    return mean, std


def apply_reinhard_lab(
    target_rgb01: np.ndarray,
    src_mean: np.ndarray,
    src_std: np.ndarray,
    ref_mean: np.ndarray,
    ref_std: np.ndarray,
    strength: float = 1.0,
) -> np.ndarray:
    """Transform target_rgb01 using locked LAB stats from src -> ref, blended by strength."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return np.clip(target_rgb01, 0.0, 1.0)
    lab = srgb_to_lab(target_rgb01)
    # Clamp scale ratio gently to avoid extreme noise amplification on flat/dark shots
    scale = np.clip(ref_std / np.maximum(src_std, 1e-4), 0.5, 2.0)
    matched_lab = (lab - src_mean) * scale + ref_mean
    matched_rgb = lab_to_srgb(matched_lab)
    blended = target_rgb01 * (1.0 - s) + matched_rgb * s
    return np.clip(blended, 0.0, 1.0)


def generate_hald_identity(level: int = 8) -> np.ndarray:
    """Generate a standard Hald CLUT identity image (shape: level^3 x level^3 x 3) in [0, 1]."""
    cube = level * level  # 64 for level=8
    size = level * cube   # 512 for level=8
    idx = np.arange(cube, dtype=np.float64) / float(cube - 1)
    # Standard Hald layout: R cycles fastest, then G, then B
    b, g, r = np.meshgrid(idx, idx, idx, indexing="ij")
    flat = np.stack([r.ravel(), g.ravel(), b.ravel()], axis=-1)
    return flat.reshape((size, size, 3))


def write_hald_clut_png(
    ref_rgb01: np.ndarray,
    src_rgb01: np.ndarray,
    out_png: Path,
    strength: float = 1.0,
    level: int = 8,
) -> Path:
    """Compute one locked LAB match (src -> ref) and save as a Hald CLUT PNG via FFmpeg rgb48le."""
    src_mean, src_std = compute_lab_stats(src_rgb01)
    ref_mean, ref_std = compute_lab_stats(ref_rgb01)

    identity = generate_hald_identity(level=level)
    transformed = apply_reinhard_lab(identity, src_mean, src_std, ref_mean, ref_std, strength=strength)
    u16 = np.round(np.clip(transformed, 0.0, 1.0) * 65535.0).astype("<u2")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    size = u16.shape[0]
    # Use FFmpeg to encode true 16-bit rgb48le PNG (Pillow only writes 8-bit RGB PNG)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-pixel_format", "rgb48le",
        "-video_size", f"{size}x{size}",
        "-i", "pipe:0",
        "-frames:v", "1",
        str(out_png),
    ]
    subprocess.run(cmd, input=u16.tobytes(), check=True, capture_output=True)
    return out_png


def load_rgb_frame(image_path: Path, max_dim: int = 480) -> np.ndarray:
    """Load an image as downscaled float32 RGB in [0, 1] for fast, stable color statistics."""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        if max(rgb.size) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32) / 255.0


def probe_duration(video_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
        ],
        text=True,
    ).strip()
    return float(out)


def extract_frame_png(video_path: Path, dst_png: Path, timestamp_sec: Optional[float] = None, from_end: bool = False) -> Path:
    dst_png.parent.mkdir(parents=True, exist_ok=True)
    if dst_png.exists():
        dst_png.unlink(missing_ok=True)
    cmd = ["ffmpeg", "-y"]
    if from_end:
        cmd.extend(["-sseof", "-0.08"])
    elif timestamp_sec is not None and timestamp_sec > 0:
        cmd.extend(["-ss", f"{timestamp_sec:.3f}"])
    cmd.extend(["-i", str(video_path), "-frames:v", "1", str(dst_png)])
    subprocess.run(cmd, check=False, capture_output=True)
    if from_end and (not dst_png.is_file() or dst_png.stat().st_size == 0):
        # Very short segments (< 0.08s) produce no frame with -sseof -0.08; fall back to first frame.
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path), "-frames:v", "1", str(dst_png)],
            check=True,
            capture_output=True,
        )
    elif not dst_png.is_file() or dst_png.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg could not extract a frame from {video_path} to {dst_png}")
    return dst_png


def split_segments(src_video: Path, seg_dir: Path, segment_sec: float) -> list[Path]:
    """Split video on exact segment_sec boundaries with frame-accurate re-encode."""
    seg_dir.mkdir(parents=True, exist_ok=True)
    for old in seg_dir.glob("seg_*.mp4"):
        old.unlink(missing_ok=True)
    pattern = str(seg_dir / "seg_%03d.mp4")
    sec = max(2.0, float(segment_sec))
    cmd = [
        "ffmpeg", "-y",
        "-i", str(src_video),
        "-map", "0:v:0", "-map", "0:a?",
        "-c:v", "libx264", "-crf", "16", "-preset", "fast",
        "-force_key_frames", f"expr:gte(t,n_forced*{sec:.3f})",
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-f", "segment",
        "-segment_time", f"{sec:.3f}",
        "-reset_timestamps", "1",
        pattern,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return sorted(seg_dir.glob("seg_*.mp4"))


def apply_hald_clut_to_segment(src_seg: Path, clut_png: Path, dst_seg: Path) -> Path:
    """Apply a locked 16-bit Hald CLUT in rgb48le precision to prevent banding."""
    dst_seg.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(src_seg),
        "-i", str(clut_png),
        "-filter_complex", "[0:v]format=rgb48le[v];[1:v]format=rgb48le[lut];[v][lut]haldclut=interp=tetrahedral,format=yuv420p[out]",
        "-map", "[out]", "-map", "0:a?",
        "-c:v", "libx264", "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        str(dst_seg),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return dst_seg


def run_color_match_pipeline(
    *,
    src_video: Path,
    work_dir: Path,
    segment_sec: float = 12.0,
    mode: Literal["hero", "chain"] = "chain",
    hero_index: int = 0,
    strength: float = 0.85,
    media_url_prefix: str = "",
    progress: Optional[ProgressFn] = None,
) -> dict:
    """Split video, build one locked 16-bit Hald CLUT per segment, apply, and concat."""
    def report(pct: int, step: str) -> None:
        if progress:
            progress(pct, step)

    seg_dir = work_dir / "segments"
    lut_dir = work_dir / "luts"
    graded_dir = work_dir / "graded"
    frames_dir = work_dir / "frames"
    for d in (seg_dir, lut_dir, graded_dir, frames_dir):
        d.mkdir(parents=True, exist_ok=True)

    report(5, f"Splitting video on {segment_sec:.0f}s boundaries…")
    segments = split_segments(src_video, seg_dir, segment_sec)
    if not segments:
        raise RuntimeError("No segments were produced from the source video.")
    total = len(segments)
    report(18, f"Split into {total} segment(s). Analyzing reference frame(s)…")

    graded_segments: list[Path] = []
    hero_idx = max(0, min(total - 1, int(hero_index)))
    hero_rgb: Optional[np.ndarray] = None
    if mode == "hero":
        hero_dur = probe_duration(segments[hero_idx])
        hero_png = frames_dir / "hero_ref.png"
        extract_frame_png(segments[hero_idx], hero_png, timestamp_sec=max(0.0, hero_dur * 0.5))
        hero_rgb = load_rgb_frame(hero_png)

    prev_graded_last_rgb: Optional[np.ndarray] = None
    for idx, seg in enumerate(segments):
        pct = 20 + int((idx / max(1, total)) * 68)
        report(pct, f"Color-matching segment {idx + 1}/{total} ({mode} mode)…")
        dst_seg = graded_dir / seg.name

        if mode == "hero":
            if idx == hero_idx:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(seg), "-c", "copy", str(dst_seg)],
                    check=True, capture_output=True,
                )
            else:
                seg_dur = probe_duration(seg)
                mid_png = frames_dir / f"seg_{idx:03d}_mid.png"
                extract_frame_png(seg, mid_png, timestamp_sec=max(0.0, seg_dur * 0.5))
                src_rgb = load_rgb_frame(mid_png)
                lut_png = lut_dir / f"seg_{idx:03d}.png"
                assert hero_rgb is not None
                write_hald_clut_png(hero_rgb, src_rgb, lut_png, strength=strength, level=8)
                apply_hald_clut_to_segment(seg, lut_png, dst_seg)
        else:
            # Chain mode: keep segment 0 untouched; match each next segment's first frame
            # against the previous graded segment's last frame.
            if idx == 0 or prev_graded_last_rgb is None:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(seg), "-c", "copy", str(dst_seg)],
                    check=True, capture_output=True,
                )
            else:
                first_png = frames_dir / f"seg_{idx:03d}_first.png"
                extract_frame_png(seg, first_png, timestamp_sec=0.0)
                src_rgb = load_rgb_frame(first_png)
                lut_png = lut_dir / f"seg_{idx:03d}.png"
                write_hald_clut_png(prev_graded_last_rgb, src_rgb, lut_png, strength=strength, level=8)
                apply_hald_clut_to_segment(seg, lut_png, dst_seg)

            if idx < total - 1:
                last_png = frames_dir / f"seg_{idx:03d}_last.png"
                extract_frame_png(dst_seg, last_png, from_end=True)
                prev_graded_last_rgb = load_rgb_frame(last_png)

        graded_segments.append(dst_seg)

    report(90, "Stitching color-matched segments…")
    concat_txt = work_dir / "concat.txt"
    concat_txt.write_text(
        "".join(f"file '{p.as_posix()}'\n" for p in graded_segments),
        encoding="utf-8",
    )
    out_mp4 = work_dir / "normalized_final.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_txt),
            "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            str(out_mp4),
        ],
        check=True, capture_output=True,
    )

    boundary_previews: dict[str, str] = {}
    if total >= 2:
        try:
            b_before_raw = frames_dir / "boundary_0_raw_before.png"
            b_after_raw = frames_dir / "boundary_0_raw_after.png"
            b_before_fixed = frames_dir / "boundary_0_fixed_before.png"
            b_after_fixed = frames_dir / "boundary_0_fixed_after.png"
            extract_frame_png(segments[0], b_before_raw, from_end=True)
            extract_frame_png(segments[1], b_after_raw, timestamp_sec=0.0)
            extract_frame_png(graded_segments[0], b_before_fixed, from_end=True)
            extract_frame_png(graded_segments[1], b_after_fixed, timestamp_sec=0.0)
            v = int(time.time())
            if media_url_prefix:
                boundary_previews = {
                    "raw_before": f"{media_url_prefix}/frames/boundary_0_raw_before.png?v={v}",
                    "raw_after": f"{media_url_prefix}/frames/boundary_0_raw_after.png?v={v}",
                    "fixed_before": f"{media_url_prefix}/frames/boundary_0_fixed_before.png?v={v}",
                    "fixed_after": f"{media_url_prefix}/frames/boundary_0_fixed_after.png?v={v}",
                }
        except Exception:
            pass

    v = int(time.time())
    output_url = f"{media_url_prefix}/normalized_final.mp4?v={v}" if media_url_prefix else str(out_mp4)
    report(100, f"Color match complete ({total} segments)")
    return {
        "segment_count": total,
        "output_path": str(out_mp4),
        "output_url": output_url,
        "boundary_previews": boundary_previews,
    }
