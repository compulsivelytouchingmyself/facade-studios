from pathlib import Path

from backend.comfy_runner import (
    TEXT_ENCODER_BF16,
    TEXT_ENCODER_INT8,
    TEXT_ENCODER_NVFP4,
    resolve_text_encoder_name,
)


def test_text_encoder_prefers_nvfp4_on_blackwell(tmp_path: Path):
    te_dir = tmp_path / "models" / "text_encoders"
    te_dir.mkdir(parents=True)
    (te_dir / TEXT_ENCODER_NVFP4).touch()
    (te_dir / TEXT_ENCODER_INT8).touch()

    assert resolve_text_encoder_name(env_override="", comfy_dir=tmp_path, compute_cap=12.1) == TEXT_ENCODER_NVFP4


def test_text_encoder_prefers_int8_on_h200_hopper(tmp_path: Path):
    te_dir = tmp_path / "models" / "text_encoders"
    te_dir.mkdir(parents=True)
    (te_dir / TEXT_ENCODER_NVFP4).touch()
    (te_dir / TEXT_ENCODER_INT8).touch()

    assert resolve_text_encoder_name(env_override="", comfy_dir=tmp_path, compute_cap=9.0) == TEXT_ENCODER_INT8


def test_text_encoder_falls_back_to_available_file(tmp_path: Path):
    te_dir = tmp_path / "models" / "text_encoders"
    te_dir.mkdir(parents=True)
    (te_dir / TEXT_ENCODER_BF16).touch()

    assert resolve_text_encoder_name(env_override="", comfy_dir=tmp_path, compute_cap=9.0) == TEXT_ENCODER_BF16


def test_text_encoder_env_override_wins(tmp_path: Path):
    assert (
        resolve_text_encoder_name(
            env_override="text_encoders/custom_encoder.safetensors",
            comfy_dir=tmp_path,
            compute_cap=9.0,
        )
        == "custom_encoder.safetensors"
    )
