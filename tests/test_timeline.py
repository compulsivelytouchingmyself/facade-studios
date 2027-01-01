import os
from pathlib import Path
from unittest.mock import patch

from backend import comfy_runner
from backend.comfy_runner import (
    compute_take_overlap_frames,
    h3_continuation_frame_count,
    h3_frame_count,
    plan_shot_audio_and_frames,
    slice_audio_ffmpeg,
    stage_file_to_comfy_input,
)


def test_h3_frame_count_uses_model_lattice():
    frames = h3_frame_count(12.0)
    assert frames == 294
    assert (frames - 5) % 17 == 0


def test_continuation_reserves_overlap_beyond_content_time():
    frames = h3_continuation_frame_count(12.0, 39)
    assert frames == 328
    assert frames - 39 >= 12 * 24
    assert (frames - 5) % 17 == 0


def test_long_prefixstream_chain_has_zero_audio_or_lip_sync_drift():
    """Simulate a 25-shot continuous singing chain and verify 0-frame drift everywhere."""
    fps = 24
    for duration_sec in (6.0, 8.0, 10.0, 12.0, 15.0):
        content_frames = round(duration_sec * fps)
        for overlap in (22, 39, 56):
            parent_clip_start = None
            parent_frames = None
            for shot_idx in range(25):
                shot_start = shot_idx * duration_sec
                engine = None if shot_idx == 0 else "latent"
                plan = plan_shot_audio_and_frames(
                    shot_start_sec=shot_start,
                    shot_duration_sec=duration_sec,
                    continuation_engine=engine,
                    overlap_frames=overlap,
                    parent_clip_start_sec=parent_clip_start,
                    parent_frame_count=parent_frames,
                    fps=fps,
                )
                frames = plan["frames"]
                clip_start = plan["clip_start_sec"]
                audio_dur = plan["audio_duration_sec"]

                # Valid H3 5+17k lattice and full-clip audio coverage
                assert (frames - 5) % 17 == 0
                assert abs(audio_dur - frames / float(fps)) < 1e-9

                if engine == "latent":
                    # Frame 0 of this shot must align exactly with PrefixStream's copied tail start
                    parent_end = parent_clip_start + parent_frames / float(fps)
                    assert abs(clip_start - (parent_end - overlap / float(fps))) < 1e-9
                    assert frames > overlap

                # Assembly trims to shot_start; verify exact 0-frame lip-sync alignment
                # and bounded lattice padding in [0, 16] frames across all 25 shots.
                base_overlap = compute_take_overlap_frames(
                    "continue" if shot_idx > 0 else "cut",
                    shot_start,
                    overlap,
                    clip_start,
                    fps=fps,
                )
                assembled_start_sec = clip_start + base_overlap / float(fps)
                assert abs(assembled_start_sec - shot_start) < 1e-9
                assert base_overlap + content_frames <= frames
                trailing_pad = frames - (base_overlap + content_frames)
                assert 0 <= trailing_pad <= 16

                parent_clip_start = clip_start
                parent_frames = frames


def test_video_tail_continuation_aligns_audio_to_overlap_prefix():
    plan = plan_shot_audio_and_frames(
        shot_start_sec=12.0,
        shot_duration_sec=12.0,
        continuation_engine="video",
        overlap_frames=39,
    )
    assert plan["frames"] == 328
    assert abs(plan["clip_start_sec"] - (12.0 - 39 / 24.0)) < 1e-9
    assert abs(plan["audio_duration_sec"] - 328 / 24.0) < 1e-9
    assert compute_take_overlap_frames("continue", 12.0, 39, plan["clip_start_sec"]) == 39


def test_legacy_take_without_clip_start_falls_back_to_shot_overlap():
    assert compute_take_overlap_frames("continue", 12.0, 39, None) == 39
    assert compute_take_overlap_frames("cut", 12.0, 39, None) == 0


def test_stage_file_overwrites_same_size_wav_when_updated_or_forced(tmp_path: Path):
    comfy_in = tmp_path / "comfy_input"
    src = tmp_path / "album_slice.wav"
    src.write_bytes(b"FULLMIX_DATA_123")

    with patch.object(comfy_runner, "COMFY_INPUT_DIR", comfy_in):
        rel = stage_file_to_comfy_input(src, "p1/s1")
        dst = comfy_in / rel
        assert dst.read_bytes() == b"FULLMIX_DATA_123"

        # Replace with a vocal-only stem of the exact same byte length
        src.write_bytes(b"VOCALSTEM_OK_999")
        os.utime(src, ns=(src.stat().st_atime_ns, dst.stat().st_mtime_ns + 1_000_000))
        stage_file_to_comfy_input(src, "p1/s1")
        assert dst.read_bytes() == b"VOCALSTEM_OK_999"

        # Force flag overwrites even if mtime and size match
        same_ns = dst.stat().st_mtime_ns
        src.write_bytes(b"FORCED_STEM_0000")
        os.utime(src, ns=(same_ns, same_ns))
        stage_file_to_comfy_input(src, "p1/s1", force=True)
        assert dst.read_bytes() == b"FORCED_STEM_0000"


def test_slice_audio_ffmpeg_uses_sample_accurate_seek_after_input(tmp_path: Path):
    src = tmp_path / "vocals.mp3"
    dst = tmp_path / "out" / "slice.wav"
    with patch.object(comfy_runner.subprocess, "run") as run_mock:
        slice_audio_ffmpeg(src, dst, 10.625, 13.6666666667)

    cmd = run_mock.call_args.args[0]
    assert cmd.index("-i") < cmd.index("-ss")
    assert cmd[cmd.index("-ss") + 1] == "10.625000"
    assert cmd[cmd.index("-t") + 1] == "13.666667"


