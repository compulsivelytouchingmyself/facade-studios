"""Synthetic FFmpeg smoke test for exact-duration continuation assembly."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import _normalize_assembly_clip, _probe_video_frame_count  # noqa: E402
from models import Shot  # noqa: E402


def make_clip(path: Path, frames: int, color: str) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", f"color=c={color}:s=320x180:r=24",
            "-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def duration(path: Path) -> float:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        text=True,
    )
    return float(json.loads(raw)["format"]["duration"])


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="facade-timeline-") as temp:
        root = Path(temp)
        sources = [root / "cut.mp4", root / "legacy.mp4", root / "padded.mp4"]
        make_clip(sources[0], 294, "red")
        make_clip(sources[1], 294, "green")
        make_clip(sources[2], 328, "blue")

        shots = [
            Shot(id="cut", index=1, duration_sec=12.0, mode="cut"),
            Shot(id="legacy", index=2, duration_sec=12.0, mode="continue", overlap_frames=39),
            Shot(id="padded", index=3, duration_sec=12.0, mode="continue", overlap_frames=39),
        ]
        outputs: list[Path] = []
        for source, shot in zip(sources, shots):
            output = root / f"normalized-{shot.id}.mp4"
            _normalize_assembly_clip(source, output, shot)
            assert _probe_video_frame_count(output) == 288
            outputs.append(output)

        concat_file = root / "concat.txt"
        concat_file.write_text("".join(f"file '{p.as_posix()}'\n" for p in outputs), encoding="utf-8")
        master = root / "master.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file), "-c", "copy", str(master)],
            check=True,
            capture_output=True,
        )
        assert _probe_video_frame_count(master) == 864
        assert abs(duration(master) - 36.0) < 0.01
        print("timeline FFmpeg smoke test OK: 864 frames, 36.000 seconds")


if __name__ == "__main__":
    main()

