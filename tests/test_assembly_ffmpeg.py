import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app import _normalize_assembly_clip, _probe_video_dimensions, _probe_video_frame_count, _run_ffmpeg
from models import Shot


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg not installed")
def test_normalize_and_stitch_three_mixed_resolution_clips(tmp_path: Path):
    specs = [
        ("c0.mp4", "320x240", 440, 2),
        ("c1.mp4", "480x270", 550, 2),
        ("c2.mp4", "640x360", 660, 2),
    ]
    raw_clips: list[Path] = []
    for name, size, freq, dur in specs:
        out = tmp_path / name
        _run_ffmpeg(
            [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", f"testsrc=duration={dur}:size={size}:rate=24",
                "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={dur}:sample_rate=44100",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ac", "1", "-ar", "44100",
                str(out),
            ],
            label=f"Generate {name}",
        )
        raw_clips.append(out)

    dims = [_probe_video_dimensions(p) for p in raw_clips]
    assert all(d is not None for d in dims)
    target_size = (max(w for w, _ in dims), max(h for _, h in dims))
    assert target_size == (640, 360)

    normalized: list[Path] = []
    shots = [
        Shot(id="s0", index=0, duration_sec=2.0, mode="cut"),
        Shot(id="s1", index=1, duration_sec=1.5, mode="continue", overlap_frames=12, seam_crossfade_frames=8),
        Shot(id="s2", index=2, duration_sec=1.5, mode="continue", overlap_frames=12, seam_crossfade_frames=0),
    ]
    for i, (raw, shot) in enumerate(zip(raw_clips, shots)):
        dst = tmp_path / f"norm_{i}.mp4"
        _normalize_assembly_clip(raw, dst, shot, fps=24, keep_audio=True, target_size=target_size)
        assert _probe_video_dimensions(dst) == target_size
        normalized.append(dst)

    # Mirror assemble_feature's mixed xfade + concat filter graph across 3 segments.
    fps = 24
    durations = [_probe_video_frame_count(p) / float(fps) for p in normalized]
    xfades = [0, 8, 0]
    parts: list[str] = []
    for i in range(len(normalized)):
        parts.append(f"[{i}:v:0]settb=AVTB,fps={fps},setsar=1,format=yuv420p[vn{i}]")
        parts.append(f"[{i}:a:0]aformat=sample_rates=48000:channel_layouts=stereo[an{i}]")
    v_prev, a_prev, cum_dur = "[vn0]", "[an0]", durations[0]
    for i in range(1, len(normalized)):
        xf = xfades[i]
        is_last = i == len(normalized) - 1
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
        v_prev, a_prev = v_out, a_out

    master = tmp_path / "master.mp4"
    inputs = [arg for p in normalized for arg in ("-i", str(p))]
    _run_ffmpeg(
        [
            "ffmpeg", "-y",
            *inputs,
            "-filter_complex", ";".join(parts),
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            str(master),
        ],
        label="Stitch 3 mixed-res clips",
    )
    assert master.is_file() and master.stat().st_size > 0
    assert _probe_video_dimensions(master) == target_size


def test_run_ffmpeg_surfaces_stderr_tail(tmp_path: Path):
    with pytest.raises(RuntimeError, match="Bad run failed"):
        _run_ffmpeg(["ffmpeg", "-v", "error", "-i", str(tmp_path / "missing.mp4")], label="Bad run")
