"""Smooth-seam stitcher for legacy H3 continuation clips.

Keeps ALL frames of every clip (including H3's 5+17k lattice tail) and trims
only the continuation overlap prefix from clips 1..N so there are zero dropped
frames or skips at shot boundaries.

Usage:
    python tools/stitch_smooth_local.py ./clips -o smooth_final.mp4 --overlap 39 --audio song.mp3
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def probe_frame_count(path: Path) -> int:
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
            val = streams[0].get(key)
            if val and val != "N/A":
                return int(val)
    raise RuntimeError(f"Could not count frames in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stitch H3 continuation clips with zero dropped frames.")
    parser.add_argument("clips_dir", type=Path, help="Folder containing the downloaded .mp4 clips (sorted alphabetically).")
    parser.add_argument("-o", "--output", type=Path, default=Path("smooth_final.mp4"), help="Output MP4 path.")
    parser.add_argument("--overlap", type=int, default=39, help="Overlap frames to trim from the start of clips 1..N (default: 39).")
    parser.add_argument("--fps", type=int, default=24, help="Output frame rate (default: 24).")
    parser.add_argument("--audio", type=Path, default=None, help="Optional soundtrack audio file to replace clip audio.")
    parser.add_argument("--crf", type=int, default=16, help="x264 CRF quality (default: 16).")
    args = parser.parse_args()

    clips = sorted(p for p in args.clips_dir.glob("*.mp4") if p.resolve() != args.output.resolve())
    if not clips:
        raise SystemExit(f"No .mp4 files found in {args.clips_dir}")

    print(f"Found {len(clips)} clips:")
    for idx, c in enumerate(clips):
        print(f"  [{idx:02d}] {c.name}")

    with tempfile.TemporaryDirectory(prefix="facade-smooth-") as tmp:
        tmp_dir = Path(tmp)
        trimmed: list[Path] = []
        total_out_frames = 0

        for idx, clip in enumerate(clips):
            n_frames = probe_frame_count(clip)
            start = 0 if idx == 0 else min(max(0, args.overlap), max(0, n_frames - 1))
            kept = n_frames - start
            total_out_frames += kept
            dst = tmp_dir / f"{idx:04d}.mp4"
            print(f"Trimming [{idx:02d}] {clip.name}: {n_frames}f -> keep {start}..{n_frames - 1} ({kept}f)")
            vf = f"trim=start_frame={start}:end_frame={n_frames},setpts=PTS-STARTPTS,fps={args.fps}"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(clip),
                    "-an", "-vf", vf,
                    "-c:v", "libx264", "-preset", "fast", "-crf", str(args.crf),
                    "-pix_fmt", "yuv420p", "-r", str(args.fps),
                    str(dst),
                ],
                check=True,
                capture_output=True,
            )
            trimmed.append(dst)

        concat_txt = tmp_dir / "concat.txt"
        concat_txt.write_text("".join(f"file '{p.as_posix()}'\n" for p in trimmed), encoding="utf-8")
        video_only = tmp_dir / "video_only.mp4"
        print("Concatenating...")
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(video_only)],
            check=True,
            capture_output=True,
        )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.audio and args.audio.is_file():
            print(f"Muxing soundtrack: {args.audio}")
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", str(video_only),
                    "-i", str(args.audio),
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest",
                    str(args.output),
                ],
                check=True,
                capture_output=True,
            )
        else:
            shutil.copy2(video_only, args.output)

    print(f"Done! {total_out_frames} frames ({total_out_frames / float(args.fps):.2f}s) -> {args.output}")


if __name__ == "__main__":
    main()
