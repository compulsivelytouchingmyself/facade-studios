import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import app
import generation_modes as modes
from models import CreateShotRequest, Project, Shot, YoloRunRequest


@pytest.mark.parametrize("mode,steps,sampler", [
    ("draft", 4, "euler"), ("production", 8, "euler"), ("quality", 20, "res_multistep"),
])
def test_graph(mode, steps, sampler):
    shot = modes.configure(Shot(id="s", index=1), mode)
    style = [{"enabled": True, "name": "style.safetensors", "strength": 0.6}]
    graph = app.build_h3_workflow_graph(
        prompt_text="sunrise", seed=1, width=1024, height=576, frames=124,
        steps=shot.steps, sampler=shot.sampler, scheduler=shot.scheduler,
        model_name=shot.model_name, use_sparse_attention=False,
        loras=modes.with_acceleration(mode, style), picture_rel_paths=[], audio_rel_paths=[],
        filename_prefix="test",
    )

    def nodes(kind):
        return [n["inputs"] for n in graph.values() if n["class_type"] == kind]

    assert nodes("UNETLoader")[0]["unet_name"] == modes.BASE
    assert nodes("BasicScheduler")[0]["steps"] == steps
    assert nodes("KSamplerSelect")[0]["sampler_name"] == sampler
    chain = nodes("LoraLoaderModelOnly")
    assert chain[-1]["lora_name"] == "style.safetensors"
    assert len(style) == 1
    if mode == "quality":
        assert len(chain) == 1
    else:
        assert len(chain) == 2
        assert f"_{steps}step_v1.0_pruned_comfyui" in chain[0]["lora_name"]


def test_legacy_and_stacking():
    shot = Shot(id="old", index=1)
    assert shot.generation_mode is None and "Sulphur3" in shot.model_name
    manual = [{"name": "my_turbo.safetensors", "enabled": True}]
    assert modes.with_acceleration(None, manual) == manual
    with pytest.raises(ValueError):
        modes.with_acceleration("draft", manual)


def test_gb10_uses_clean_base_for_legacy_and_explicit_speed(monkeypatch):
    monkeypatch.setattr(modes, "enabled", lambda: True)
    legacy = modes.configure(Shot(id="legacy", index=1), None)
    assert legacy.model_name == modes.BASE
    assert legacy.generation_mode == "production"
    assert legacy.steps == 8
    draft = modes.configure(Shot(id="draft", index=1), "draft")
    assert draft.model_name == modes.BASE
    assert draft.steps == 4
    assert modes.with_acceleration(draft.generation_mode, [])


def test_x64_does_not_replace_sulphur(monkeypatch):
    monkeypatch.setattr(modes, "enabled", lambda: False)
    shot = modes.configure(Shot(id="x64", index=1), None)
    assert shot.model_name == modes.SULPHUR
    assert shot.generation_mode is None


def test_shots_and_batches(monkeypatch):
    project = Project(id="p", name="test", created_at="", updated_at="")
    monkeypatch.setattr(app, "load_project", lambda _: project)
    monkeypatch.setattr(app, "save_project", lambda p: p)
    monkeypatch.setattr(app, "render_queue", AsyncMock())
    monkeypatch.setattr(modes, "enabled", lambda: True)
    shot = app.create_shot("p", CreateShotRequest()).shots[0]
    assert shot.generation_mode == "production"
    shot.generation_mode = "quality"
    assert app.update_shot("p", shot.id, shot).shots[0].steps == 20
    req = YoloRunRequest(shots=[{"idea": "sunrise"}], generation_mode="draft")
    assert asyncio.run(app.queue_yolo_run("p", req)).shots[-1].steps == 4
    monkeypatch.setattr(modes, "enabled", lambda: False)
    assert app.create_shot("p", CreateShotRequest()).shots[-1].generation_mode is None


def test_provision(tmp_path, monkeypatch):
    monkeypatch.setattr(modes, "enabled", lambda: True)
    monkeypatch.delenv("FACADE_SKIP_MODEL_DOWNLOAD", raising=False)

    def download(repo_id, filename):
        path = tmp_path / Path(filename).name
        with path.open("wb") as f:
            f.truncate(40310234896 if repo_id == modes.BASE_REPO else 5220193444)
        return path

    with patch("huggingface_hub.hf_hub_download", side_effect=download) as fetch:
        modes.provision(tmp_path / "models")
        modes.provision(tmp_path / "models")
        assert fetch.call_count == 3
        assert len(list((tmp_path / "models/loras/facade_acceleration").glob("*.safetensors"))) == 2


@pytest.mark.parametrize("arch,gpu,expected", [
    ("aarch64", "NVIDIA GB10", True),
    ("arm64", "NVIDIA DGX Spark", True),
    ("aarch64", "NVIDIA GH200", False),
    ("x86_64", "NVIDIA RTX PRO 6000", False),
])
def test_detection(arch, gpu, expected, monkeypatch):
    monkeypatch.delenv("H3_GB10_MODES", raising=False)
    with patch("platform.machine", return_value=arch), patch("subprocess.check_output", return_value=gpu):
        assert modes.enabled.__wrapped__() is expected
