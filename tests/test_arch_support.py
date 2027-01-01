import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

from backend import comfy_runner
from backend.comfy_runner import (
    TEXT_ENCODER_BF16,
    TEXT_ENCODER_INT8,
    TEXT_ENCODER_NVFP4,
    resolve_text_encoder_name,
    build_h3_workflow_graph,
)


def _graph_with_upscale(enabled: bool):
    return build_h3_workflow_graph(
        prompt_text="A slow camera push toward the window.",
        seed=123,
        width=1024,
        height=576,
        frames=124,
        steps=6,
        sampler="lcm",
        scheduler="beta57",
        model_name="model.safetensors",
        use_sparse_attention=False,
        loras=[],
        picture_rel_paths=[],
        audio_rel_paths=[],
        filename_prefix="tests/upscale",
        use_latent_upscale=enabled,
        latent_upscale_megapixels=1.5,
        latent_upscale_sharpness=3,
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


def test_official_h3_latent_upscaler_is_wired_before_both_decoders():
    graph = _graph_with_upscale(True)
    upscale_id, upscale = next(
        (node_id, node)
        for node_id, node in graph.items()
        if node["class_type"] == "MiniMaxH3LatentUpscale2DT8"
    )
    assert upscale["inputs"]["model_name"] == "minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"
    assert upscale["inputs"]["target_megapixels"] == 1.5
    assert upscale["inputs"]["sharpness"] == 3
    assert upscale["inputs"]["release_policy"] == "keep_loaded"

    decoders = [
        node for node in graph.values()
        if node["class_type"] in {"VAEDecode", "VAEDecodeAudio"}
    ]
    assert len(decoders) == 2
    assert all(node["inputs"]["samples"] == [upscale_id, 0] for node in decoders)


def test_h3_latent_upscaler_can_be_disabled_per_shot():
    graph = _graph_with_upscale(False)
    assert not any(node["class_type"] == "MiniMaxH3LatentUpscale2DT8" for node in graph.values())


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


def test_h3_engine_is_online_when_core_node_is_registered():
    with patch.object(
        comfy_runner, "comfy_health", new=AsyncMock(return_value={"online": True, "stats": {}})
    ), patch.object(
        comfy_runner, "comfy_object_info", new=AsyncMock(return_value={comfy_runner.H3_CORE_NODE: {}})
    ):
        result = asyncio.run(comfy_runner.h3_engine_health("http://127.0.0.1:8188"))

    assert result["online"] is True
    assert result["node_registered"] is True


def test_upscaler_is_reported_offline_without_taking_core_h3_offline():
    with patch.object(
        comfy_runner, "comfy_health", new=AsyncMock(return_value={"online": True, "stats": {}})
    ), patch.object(comfy_runner, "comfy_object_info", new=AsyncMock(return_value={})):
        result = asyncio.run(comfy_runner.h3_upscaler_health("http://127.0.0.1:8188"))

    assert result["online"] is False
    assert result["process_online"] is True
    assert result["node_registered"] is False
    assert comfy_runner.H3_UPSCALER_NODE in result["error"]


def test_arm64_torchaudio_installs_via_plain_pip_when_missing():
    completed_fail = type("Res", (), {"returncode": 1})()
    completed_ok = type("Res", (), {"returncode": 0})()
    with patch.object(comfy_runner.platform, "machine", return_value="aarch64"), patch.object(
        comfy_runner.subprocess, "run", side_effect=[completed_fail, completed_ok]
    ) as run_mock:
        detail = comfy_runner._ensure_arm64_torchaudio()

    assert detail == "installed torchaudio for ARM64/GB10"
    assert run_mock.call_count == 2
    assert run_mock.call_args_list[1].args[0] == [
        comfy_runner.sys.executable, "-m", "pip", "install", "--no-cache-dir", "torchaudio"
    ]


def test_arm64_torchaudio_is_skipped_on_x86_64():
    with patch.object(comfy_runner.platform, "machine", return_value="x86_64"), patch.object(
        comfy_runner.subprocess, "run"
    ) as run_mock:
        detail = comfy_runner._ensure_arm64_torchaudio()

    assert detail is None
    run_mock.assert_not_called()


def test_remote_setup_script_uses_plain_pip_on_arm64_and_keeps_x64_pin():
    script = (Path(__file__).resolve().parents[1] / "deploy" / "remote_setup_gb10.sh").read_text(encoding="utf-8")
    assert 'if [[ "$LLAMA_ARCH" == "arm64" ]]; then' in script
    assert '"$PIP" install --no-cache-dir torchaudio' in script
    assert '"torchaudio==${TORCH_BASE}" --index-url "https://download.pytorch.org/whl/${TORCH_CU}"' in script

