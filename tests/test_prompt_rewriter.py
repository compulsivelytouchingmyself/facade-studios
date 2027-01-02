import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import comfy_runner  # noqa: E402
from prompt_rewriter import (  # noqa: E402
    COMFY_REWRITER_FL2VA,
    COMFY_REWRITER_REF2VA,
    CREATIVE_EXPAND_SYSTEM_PROMPT,
    _clean_model_output,
    build_deterministic_ref2av,
    dialogue_lines,
    enforce_literal_dialogue,
    parse_prompt_to_sections,
    quote_dialogue,
    rewrite_prompt,
    split_prompt_context,
)


def test_clean_model_output_removes_only_quotes_wrapping_complete_response():
    assert _clean_model_output('"A slow dolly in as she says "not yet"."') == 'A slow dolly in as she says "not yet".'
    assert _clean_model_output("“A slow dolly in.”") == "A slow dolly in."
    assert _clean_model_output("The woman says: 'not yet'.") == "The woman says: 'not yet'."


def test_section_parser_accepts_markdown_title_case_and_space_labels():
    sections = parse_prompt_to_sections(
        """**Subject Definitions:** Hero from <Picture 1>

**Summary:** [reference generation] Rainy window

**Retention Analysis:** <Subject 1>: fully_preserved

**Detailed Description:** [Shot 1] A slow push in.
Summary: the word summary here is ordinary description, not a new section.

**Overall Soundscape:** No spoken dialogue.

**Non Diegetic Music:** N/A"""
    )

    assert sections.subject_definitions == "Hero from <Picture 1>"
    assert sections.summary == "[reference generation] Rainy window"
    assert "Summary: the word summary" in sections.detailed_description
    assert sections.overall_soundscape == "No spoken dialogue."
    assert sections.non_diegetic_music == "N/A"


def test_fallback_keeps_project_direction_out_of_shot_action_and_unquoted():
    project_direction, shot_request = split_prompt_context(
        "PROJECT-WIDE DIRECTION:\n"
        "Moody neon noir, no dialogue.\n\n"
        "SHOT REQUEST:\n"
        "\"The camera slowly dollies in as rain streaks the window.\""
    )
    sections = build_deterministic_ref2av(
        idea=shot_request,
        duration_sec=12.0,
        mode="cut",
        overlap_frames=39,
        picture_roles=[],
        audio_roles=[],
        project_direction=project_direction,
    )

    assert project_direction == "Moody neon noir, no dialogue."
    assert shot_request == "The camera slowly dollies in as rain streaks the window."
    assert "PROJECT-WIDE DIRECTION" not in sections.summary
    assert "SHOT REQUEST" not in sections.detailed_description
    assert "Project-wide visual and tonal direction: Moody neon noir, no dialogue." in sections.detailed_description
    assert "No spoken dialogue." in sections.overall_soundscape


def test_creative_expander_strongly_reserves_quotes_for_dialogue():
    assert "urgently critical" in CREATIVE_EXPAND_SYSTEM_PROMPT
    assert "only to mark literal dialogue" in CREATIVE_EXPAND_SYSTEM_PROMPT


def test_dialogue_box_normalizes_and_quotes_each_spoken_line():
    dialogue = '"Not yet."\nI will return.\n\n'
    assert dialogue_lines(dialogue) == ["Not yet.", "I will return."]
    assert quote_dialogue(dialogue) == '"Not yet."\n"I will return."'


def test_fallback_keeps_dialogue_quoted_and_out_of_scene_description():
    sections = build_deterministic_ref2av(
        idea="The camera slowly dollies toward the rain-streaked window.",
        dialogue='"Not yet."\nI will return.',
        duration_sec=12.0,
        mode="cut",
        overlap_frames=39,
        picture_roles=[],
        audio_roles=[],
    )

    assert '<d>[English] "Not yet."</d>' in sections.detailed_description
    assert '<d>[English] "I will return."</d>' in sections.detailed_description
    assert "Not yet" not in sections.summary
    assert sections.overall_soundscape.startswith("Subtle natural")


def test_dialogue_box_overrides_llm_improvised_speech():
    sections = parse_prompt_to_sections(
        """Subject Definitions: <Subject 1> is the woman.
Summary: [reference generation] A rainy room.
Retention Analysis: <Subject 1>: fully_preserved
Detailed Description: [Shot 1] She looks outside. <Subject 1> says: <d>[English] Made up words.</d>.
Overall Soundscape: No spoken dialogue.
Non Diegetic Music: N/A"""
    )
    enforced = enforce_literal_dialogue(sections, '"The real line."')

    assert "Made up words" not in enforced.detailed_description
    assert '<d>[English] "The real line."</d>' in enforced.detailed_description
    assert not enforced.overall_soundscape.startswith("No spoken dialogue")


def test_native_comfy_rewriter_selects_ref_model_and_attaches_images(tmp_path: Path):
    image = tmp_path / "reference.png"
    image.write_bytes(b"fake-image")
    generated = """subject_definitions: <Picture 1> is the performer.
summary: [reference generation] A close performance shot.
retention_analysis: <Picture 1>: fully_preserved
detailed_description: [Shot 1] The performer turns toward the camera.
overall_soundscape: Quiet room tone.
non_diegetic_music: N/A"""
    captured: dict = {}

    async def fake_submit(graph, output_node, **_kwargs):
        captured["graph"] = graph
        captured["output_node"] = output_node
        return generated

    with patch("comfy_runner.stage_file_to_comfy_input", return_value="prompt-rewriter/reference.png"), patch(
        "comfy_runner.submit_text_and_wait", new=AsyncMock(side_effect=fake_submit)
    ):
        _sections, _compiled, source = asyncio.run(
            rewrite_prompt(
                idea="The performer turns toward camera.",
                task="ref2av",
                picture_roles=["performer"],
                picture_paths=[str(image)],
                llm_base_url="comfy://native",
            )
        )

    graph = captured["graph"]
    assert graph["1"]["class_type"] == "CLIPLoader"
    assert graph["1"]["inputs"]["clip_name"] == COMFY_REWRITER_REF2VA
    assert graph["1"]["inputs"]["type"] == "minimax"
    acquire_node_id = next(
        node_id for node_id, node in graph.items()
        if node["class_type"] == "FacadePromptResidencyAcquire"
    )

    output_node = graph[captured["output_node"]]
    assert output_node["class_type"] == "PreviewAny"
    text_node_id = output_node["inputs"]["source"][0]
    assert output_node["inputs"]["source"] == [text_node_id, 0]

    text_node = graph[text_node_id]
    assert text_node["class_type"] == "FacadePromptResidencyRelease"
    generated_node_id = text_node["inputs"]["source"][0]
    generated_node = graph[generated_node_id]
    assert generated_node["class_type"] == "TextGenerateV2"
    assert generated_node["inputs"]["clip"] == [acquire_node_id, 0]
    assert generated_node["inputs"]["images.image1"] == ["3", 0]
    assert "image1" not in generated_node["inputs"]
    assert source == "llm"


def test_native_comfy_rewriter_supports_fl2va_base_sections():
    generated = """integrated_multimodal_description: A wide shot glides across a foggy harbor at dawn.
overall_soundscape: Gentle waves lapping against wooden pilings.
non_diegetic_music: N/A"""
    captured: dict = {}

    async def fake_submit(graph, output_node, **_kwargs):
        captured["graph"] = graph
        captured["output_node"] = output_node
        return generated

    with patch("comfy_runner.submit_text_and_wait", new=AsyncMock(side_effect=fake_submit)):
        sections, compiled, source = asyncio.run(
            rewrite_prompt(
                idea="A foggy harbor at dawn.",
                task="fl2av",
                llm_base_url="comfy://native",
            )
        )

    assert captured["graph"]["1"]["inputs"]["clip_name"] == COMFY_REWRITER_FL2VA
    assert source == "llm"
    assert "foggy harbor" in sections.detailed_description
    assert compiled.startswith("integrated_multimodal_description:\n")


def test_native_comfy_rewriter_falls_back_to_http_server(monkeypatch):
    monkeypatch.setenv("H3_LLM_BASE_URL", "http://127.0.0.1:8001/v1")
    generated = """subject_definitions: <Subject 1> is the traveler.
summary: [reference generation] A dusk walk.
retention_analysis: <Subject 1>: fully_preserved
detailed_description: [Shot 1] The traveler walks down the alley.
overall_soundscape: No spoken dialogue.
non_diegetic_music: N/A"""

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": generated}}]}

    class FakeClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, url, **_kwargs):
            assert url == "http://127.0.0.1:8001/v1/chat/completions"
            return FakeResponse()

    with patch("comfy_runner.submit_text_and_wait", new=AsyncMock(side_effect=RuntimeError("node error"))), patch(
        "prompt_rewriter.httpx.AsyncClient", FakeClient
    ):
        sections, _compiled, source = asyncio.run(
            rewrite_prompt(
                idea="The traveler walks down the alley.",
                task="ref2av",
                llm_base_url="comfy://native",
            )
        )

    assert source == "llm"
    assert "traveler" in sections.subject_definitions


def test_submit_text_and_wait_extracts_preview_any_text_and_surfaces_errors():
    ok_history = {
        "pid-1": {
            "status": {"status_str": "success"},
            "outputs": {"4": {"text": ["  generated prompt text  "]}},
        }
    }
    err_history = {
        "pid-2": {
            "status": {"status_str": "error", "messages": ["boom"]},
            "outputs": {},
        }
    }

    def make_client(prompt_id: str, history: dict):
        class FakeClient:
            def __init__(self, **_kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return None

            async def post(self, _url, **_kwargs):
                return httpx.Response(200, json={"prompt_id": prompt_id})

            async def get(self, _url, **_kwargs):
                return httpx.Response(200, json=history)

        return FakeClient

    with patch("comfy_runner.httpx.AsyncClient", make_client("pid-1", ok_history)):
        text = asyncio.run(comfy_runner.submit_text_and_wait({}, "4", comfy_url="http://127.0.0.1:8188"))
    assert text == "generated prompt text"

    with patch("comfy_runner.httpx.AsyncClient", make_client("pid-2", err_history)):
        with pytest.raises(RuntimeError, match="ComfyUI text generation error"):
            asyncio.run(comfy_runner.submit_text_and_wait({}, "4", comfy_url="http://127.0.0.1:8188"))


@pytest.mark.parametrize("bad", [
    "Amber waits for @Lee-2 beside @Amber.",
    "@amber waits for @Lee-2 beside @Amber.",
    "@Lee-2 waits for @Amber beside @Amber.",
    "@Amber waits for @Lee-2.",
    "@Amber waits for @Lee-2 beside @Amber and @Jane.",
    "@Amber waits for @Lee-2 beside @Amber <Picture 3>.",
])
def test_creative_reference_changes_rejected(bad):
    from prompt_rewriter import CreativeEditError, validate_creative_edit

    with pytest.raises(CreativeEditError):
        validate_creative_edit("@Amber waits for @Lee-2 beside @Amber.", bad)


def test_creative_preserves_tags_and_limits_scope():
    from prompt_rewriter import creative_expand_prompt

    idea = "@Amber stays still. @Lee-2 looks at @Amber."
    suggestion = idea + " Soft light falls across the floor."
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as post:
        post.return_value = httpx.Response(200, request=httpx.Request("POST", "http://localhost"),
            json={"choices": [{"message": {"content": suggestion}}]})
        assert asyncio.run(creative_expand_prompt(idea, previous_prompt="@Jane leaves.")) == suggestion
        body = post.call_args.kwargs["json"]
        assert body["temperature"] == 0.35
        assert "Never invent actions" in body["messages"][0]["content"]
        assert "this shot: @Amber @Lee-2 @Amber" in body["messages"][1]["content"]
        post.return_value = httpx.Response(200, request=httpx.Request("POST", "http://localhost"),
            json={"choices": [{"message": {"content": suggestion}, "finish_reason": "length"}]})
        with pytest.raises(ValueError, match="cut off"):
            asyncio.run(creative_expand_prompt(idea))
