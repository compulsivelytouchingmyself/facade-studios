import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

from backend import comfy_runner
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


def test_offline_h3_worker_is_started_before_failure():
    health = AsyncMock(side_effect=[
        {"online": False, "error": "connection refused"},
        {"online": True, "stats": {}},
    ])
    with patch.object(comfy_runner, "comfy_health", health), patch.object(
        comfy_runner, "_launch_comfy_worker", return_value="started test worker"
    ) as launch, patch.object(comfy_runner.asyncio, "sleep", new=AsyncMock()):
        result = asyncio.run(comfy_runner.ensure_comfy_ready("http://127.0.0.1:8188", timeout_sec=1))

    assert result["online"] is True
    launch.assert_called_once_with("http://127.0.0.1:8188")
