import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from prompt_rewriter import (  # noqa: E402
    CREATIVE_EXPAND_SYSTEM_PROMPT,
    _clean_model_output,
    build_deterministic_ref2av,
    parse_prompt_to_sections,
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
