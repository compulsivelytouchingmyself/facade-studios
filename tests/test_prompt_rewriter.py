import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from prompt_rewriter import (  # noqa: E402
    CREATIVE_EXPAND_SYSTEM_PROMPT,
    _clean_model_output,
    build_deterministic_ref2av,
    dialogue_lines,
    enforce_literal_dialogue,
    parse_prompt_to_sections,
    quote_dialogue,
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
