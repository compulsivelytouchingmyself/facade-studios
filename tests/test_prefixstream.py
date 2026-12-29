import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from comfy_runner import (
    PREFIXSTREAM_APPLIER_NODE,
    PREFIXSTREAM_CONFIG_NODE,
    PREFIXSTREAM_DEFAULT_ANCHOR_MODE,
    PREFIXSTREAM_LOAD_LATENT_NODE,
    PREFIXSTREAM_SAVE_LATENT_NODE,
    _nearest_prefixstream_frames,
    build_h3_workflow_graph,
)
from models import TakeResult


def _find_nodes(graph: dict, class_type: str) -> list[tuple[str, dict]]:
    return [(nid, node) for nid, node in graph.items() if node.get("class_type") == class_type]


def test_nearest_prefixstream_frames_snaps_to_grid():
    assert _nearest_prefixstream_frames(39) == "39"
    assert _nearest_prefixstream_frames(22) == "22"
    assert _nearest_prefixstream_frames(56) == "56"
    assert _nearest_prefixstream_frames(40) == "39"
    assert _nearest_prefixstream_frames(1) == "5"
    assert _nearest_prefixstream_frames(999) == "192"


def test_cut_shot_saves_pass1_latent_before_upscaler():
    graph = build_h3_workflow_graph(
        prompt_text="cinematic shot",
        seed=42,
        width=960,
        height=544,
        frames=124,
        steps=8,
        sampler="lcm",
        scheduler="beta57",
        model_name="model.safetensors",
        use_sparse_attention=True,
        loras=[],
        picture_rel_paths=[],
        audio_rel_paths=[],
        filename_prefix="h3studio/p1/s1/t1",
        save_latent_enabled=True,
        use_latent_upscale=True,
        latent_upscale_megapixels=1.5,
    )
    samplers = _find_nodes(graph, "SamplerCustomAdvanced")
    savers = _find_nodes(graph, PREFIXSTREAM_SAVE_LATENT_NODE)
    upscalers = _find_nodes(graph, "MiniMaxH3LatentUpscale2DT8")
    assert len(samplers) == 1
    assert len(savers) == 1
    assert len(upscalers) == 1
    sampler_id = samplers[0][0]
    saver_inputs = savers[0][1]["inputs"]
    assert saver_inputs["latent"] == [sampler_id, 0]
    assert saver_inputs["filename_prefix"] == "h3studio/p1/s1/t1_latent"
    assert saver_inputs["clip_index"] == 1
    assert not _find_nodes(graph, PREFIXSTREAM_APPLIER_NODE)


def test_latent_continuation_replaces_video_tail_mask_nodes():
    graph = build_h3_workflow_graph(
        prompt_text="continued shot",
        seed=99,
        width=960,
        height=544,
        frames=163,
        steps=8,
        sampler="lcm",
        scheduler="beta57",
        model_name="model.safetensors",
        use_sparse_attention=True,
        loras=[],
        picture_rel_paths=[],
        audio_rel_paths=[],
        filename_prefix="h3studio/p1/s2/t1",
        continuation_video_rel="h3studio/p1/s2/parent_tail.mp4",
        continuation_latent_path="/workspace/h3.user.data/projects/p1/shots/s1/t1.safetensors",
        save_latent_enabled=True,
        overlap_frames=39,
    )
    loaders = _find_nodes(graph, PREFIXSTREAM_LOAD_LATENT_NODE)
    configs = _find_nodes(graph, PREFIXSTREAM_CONFIG_NODE)
    appliers = _find_nodes(graph, PREFIXSTREAM_APPLIER_NODE)
    savers = _find_nodes(graph, PREFIXSTREAM_SAVE_LATENT_NODE)
    assert len(loaders) == 1
    assert len(configs) == 1
    assert len(appliers) == 1
    assert len(savers) == 1

    loader_id = loaders[0][0]
    config_id = configs[0][0]
    applier_id = appliers[0][0]
    assert loaders[0][1]["inputs"]["latent_path"].endswith("t1.safetensors")
    assert configs[0][1]["inputs"]["continuation_frames"] == "39"
    assert configs[0][1]["inputs"]["anchor_sink_mode"] == PREFIXSTREAM_DEFAULT_ANCHOR_MODE
    assert appliers[0][1]["inputs"]["context_latent"] == [loader_id, 0]
    assert appliers[0][1]["inputs"]["cache_config"] == [config_id, 0]

    guider = _find_nodes(graph, "BasicGuider")[0][1]["inputs"]
    sampler = _find_nodes(graph, "SamplerCustomAdvanced")[0][1]["inputs"]
    assert guider["model"] == [applier_id, 0]
    assert guider["conditioning"] == [applier_id, 1]
    assert sampler["latent_image"] == [applier_id, 3]

    # Must NOT fall back to pixel tail masking nodes when latent continuation is active.
    assert not _find_nodes(graph, "H3ApplyEditMask")
    assert not _find_nodes(graph, "MiniMaxH3AddGuide")


def test_video_tail_fallback_still_works_without_latent():
    graph = build_h3_workflow_graph(
        prompt_text="legacy continuation",
        seed=7,
        width=960,
        height=544,
        frames=163,
        steps=8,
        sampler="lcm",
        scheduler="beta57",
        model_name="model.safetensors",
        use_sparse_attention=False,
        loras=[],
        picture_rel_paths=[],
        audio_rel_paths=[],
        filename_prefix="h3studio/p1/s2/t1",
        continuation_video_rel="h3studio/p1/s2/parent_tail.mp4",
        overlap_frames=39,
    )
    assert len(_find_nodes(graph, "H3ApplyEditMask")) == 1
    assert len(_find_nodes(graph, "MiniMaxH3AddGuide")) == 1
    assert not _find_nodes(graph, PREFIXSTREAM_APPLIER_NODE)
    assert not _find_nodes(graph, PREFIXSTREAM_SAVE_LATENT_NODE)


def test_take_result_latent_fields_backward_compatible():
    legacy = TakeResult(id="t1", seed=123)
    assert legacy.latent_path is None
    assert legacy.continuation_engine is None
    modern = TakeResult(
        id="t2",
        seed=456,
        latent_path="/tmp/t2.safetensors",
        continuation_engine="latent",
    )
    assert modern.latent_path == "/tmp/t2.safetensors"
    assert modern.continuation_engine == "latent"
