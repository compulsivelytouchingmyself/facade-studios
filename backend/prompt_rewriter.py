"""MiniMax-H3 structured prompt rewriter and deterministic formatter."""

from __future__ import annotations

import base64
import io
import logging
import mimetypes
import os
import re
from pathlib import Path
from typing import Optional
import httpx
from PIL import Image

from models import ShotSections

logger = logging.getLogger(__name__)

COMFY_REWRITER_REPO = "kozak23/MiniMax-H3-Prompt-Rewriter-Qwen3.5-9B-FL2VA-REF2VA-Heretic-ARA_int8_convrot-ComfyUI"
COMFY_REWRITER_FL2VA = "MiniMax-H3-Prompt-Rewriter-Qwen3.5-9B-FL2VA-Heretic-ARA-int8_convrot.safetensors"
COMFY_REWRITER_REF2VA = "MiniMax-H3-Prompt-Rewriter-Qwen3.5-9B-Ref2VA-Heretic-ARA-int8_convrot.safetensors"


def comfy_rewriter_model(task: str) -> str:
    return COMFY_REWRITER_REF2VA if task == "ref2av" else COMFY_REWRITER_FL2VA

REF2AV_SYSTEM_PROMPT = """You are a professional MiniMax-H3 full-reference prompt rewriter for joint video-and-audio generation.

Rewrite the user's request using the supplied effective duration, aspect ratio, and ordered reference assets. References may include pictures, videos, and audio tracks. Return only the final production-ready prompt. Do not include explanations, Markdown, notes, generation parameters, or any text outside the required six sections.

Return exactly these six sections, once each and in this order:
subject_definitions:
summary:
retention_analysis:
detailed_description:
overall_soundscape:
non_diegetic_music:

Use <Subject N>, <Picture N>, <Video N>, and <Audio N> consistently. Preserve every supplied <Picture N>, <Video N>, and <Audio N> label exactly."""

SPEECH_FORMAT_RULE = """The separately labeled Literal dialogue field is the only source of newly spoken words. Every supplied dialogue line must be preserved verbatim, retain its intentional quotation marks, and be explicitly attributed as <Subject 1> says: <d>[English] \"words\"</d>. Never convert scene description, camera direction, project direction, staging, appearance, mood, or lyrics that merely exist in a supplied soundtrack into speech. Never invent dialogue. When no literal dialogue is supplied, state that there is no spoken dialogue."""

AUDIO_MASTER_RULE = """When one or more supplied audio references are identified as the music track or soundtrack, treat them as locked audio masters. Mark them fully_copy and explicitly require exact preservation of the supplied waveform, timing, duration, mix, dynamics, vocals, instrumentation, and silence. The target audio must contain only the supplied master audio: do not generate, layer, replace, remix, extend, enhance, duck, or add dialogue, vocals, ambience, room tone, Foley, sound effects, or additional music. Set overall_soundscape to N/A and state the exclusive reuse rule again in non_diegetic_music."""

AUDIO_EXCLUSIVE_TEXT = (
    "The supplied <Audio 1> is the sole and complete audio master for this segment. Copy the supplied audio "
    "exactly, preserving its waveform, timing, duration, mix, dynamics, vocals, instrumentation, and silence. "
    "Do not generate, layer, replace, remix, extend, enhance, duck, or add dialogue, vocals, ambience, room "
    "tone, Foley, sound effects, or additional music."
)

BASE_SYSTEM_PROMPT = """You are a professional MiniMax-H3 prompt rewriter for joint video-and-audio generation in T2AV, I2AV, FL2AV, and L2AV modes.

Return only the three core fields in this exact order:
integrated_multimodal_description: ...
overall_soundscape: ...
non_diegetic_music: ..."""

SECTION_NAMES = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)

_SECTION_HEADING_RE = re.compile(
    r"^(subject[ _-]+definitions|summary|retention[ _-]+analysis|"
    r"detailed[ _-]+description|overall[ _-]+soundscape|non[ _-]+diegetic[ _-]+music)"
    r"\s*:\s*(.*)$",
    flags=re.IGNORECASE,
)

_BASE_SECTION_NAMES = (
    "integrated_multimodal_description",
    "overall_soundscape",
    "non_diegetic_music",
)

_BASE_SECTION_HEADING_RE = re.compile(
    r"^(integrated[ _-]+multimodal[ _-]+description|"
    r"overall[ _-]+soundscape|non[ _-]+diegetic[ _-]+music)"
    r"\s*:\s*(.*)$",
    flags=re.IGNORECASE,
)

_WRAPPING_QUOTE_PAIRS = (("\"", "\""), ("'", "'"), ("“", "”"), ("‘", "’"))


def compile_sections_to_prompt(sections: ShotSections) -> str:
    """Assemble the 6 canonical H3 REF2AV sections into a single prompt string."""
    parts = [
        f"subject_definitions:\n{sections.subject_definitions.strip()}",
        f"summary:\n{sections.summary.strip()}",
        f"retention_analysis:\n{sections.retention_analysis.strip()}",
        f"detailed_description:\n{sections.detailed_description.strip()}",
        f"overall_soundscape:\n{sections.overall_soundscape.strip() or 'N/A'}",
        f"non_diegetic_music:\n{sections.non_diegetic_music.strip() or 'N/A'}",
    ]
    return "\n\n".join(parts)


def compile_base_sections_to_prompt(sections: ShotSections) -> str:
    """Assemble the 3 canonical H3 base (T2AV/I2AV/FL2AV/L2AV) sections."""
    parts = [
        f"integrated_multimodal_description:\n{sections.detailed_description.strip()}",
        f"overall_soundscape:\n{sections.overall_soundscape.strip() or 'N/A'}",
        f"non_diegetic_music:\n{sections.non_diegetic_music.strip() or 'N/A'}",
    ]
    return "\n\n".join(parts)


def _parse_base_prompt(text: str) -> Optional[ShotSections]:
    """Parse a 3-section H3 base prompt, tolerating harmless heading style variations."""
    buckets: dict[str, list[str]] = {key: [] for key in _BASE_SECTION_NAMES}
    current: Optional[str] = None
    current_index = -1
    seen: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        heading_candidate = stripped.replace("**", "").replace("__", "").strip()
        match = _BASE_SECTION_HEADING_RE.fullmatch(heading_candidate)
        matched: Optional[str] = None
        remainder = ""
        if match:
            normalized = re.sub(r"[ -]+", "_", match.group(1).lower())
            matched_index = _BASE_SECTION_NAMES.index(normalized)
            if normalized not in seen and matched_index > current_index:
                matched = normalized
                remainder = match.group(2).strip()
        if matched is not None:
            current = matched
            current_index = _BASE_SECTION_NAMES.index(matched)
            seen.add(matched)
            if remainder:
                buckets[current].append(remainder)
        elif current is not None:
            buckets[current].append(line)

    detailed = "\n".join(buckets["integrated_multimodal_description"]).strip()
    if not detailed:
        return None
    return ShotSections(
        detailed_description=detailed,
        overall_soundscape="\n".join(buckets["overall_soundscape"]).strip() or "N/A",
        non_diegetic_music="\n".join(buckets["non_diegetic_music"]).strip() or "N/A",
    )


def build_comfy_rewriter_graph(
    model: str,
    system: str,
    user_msg: str,
    picture_paths: list[str],
    *,
    stage_fn=None,
) -> tuple[dict[str, dict[str, object]], str]:
    """Build a ComfyUI API graph using CLIPLoader(minimax) -> TextGenerateV2 -> PreviewAny."""
    if stage_fn is None:
        from comfy_runner import stage_file_to_comfy_input

        def stage_fn(path: str) -> str:
            return stage_file_to_comfy_input(path, "prompt-rewriter")

    graph: dict[str, dict[str, object]] = {
        "1": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": model, "type": "minimax", "device": "default"},
        },
    }
    acquire_node_id = str(len(graph) + 1)
    graph[acquire_node_id] = {
        "class_type": "FacadePromptResidencyAcquire",
        "inputs": {"clip": ["1", 0]},
    }
    text_inputs: dict[str, object] = {
        "clip": [acquire_node_id, 0],
        "prompt": user_msg,
        "max_length": 4096,
        "sampling_mode": "off",
        "thinking": False,
        "use_default_template": True,
        "mtp": "off",
        "system_prompt": system,
    }
    for idx, path in enumerate(picture_paths[:50], start=1):
        relative = stage_fn(path)
        node_id = str(len(graph) + 1)
        graph[node_id] = {"class_type": "LoadImage", "inputs": {"image": relative}}
        text_inputs[f"images.image{idx}"] = [node_id, 0]

    text_node_id = str(len(graph) + 1)
    graph[text_node_id] = {"class_type": "TextGenerateV2", "inputs": text_inputs}
    release_node_id = str(len(graph) + 1)
    graph[release_node_id] = {
        "class_type": "FacadePromptResidencyRelease",
        "inputs": {"source": [text_node_id, 0], "clip": [acquire_node_id, 0]},
    }
    output_node_id = str(len(graph) + 1)
    graph[output_node_id] = {"class_type": "PreviewAny", "inputs": {"source": [release_node_id, 0]}}
    return graph, output_node_id


def parse_prompt_to_sections(text: str) -> ShotSections:
    """Parse REF2AV sections, tolerating harmless heading style variations."""
    buckets: dict[str, list[str]] = {key: [] for key in SECTION_NAMES}
    current: Optional[str] = None
    current_index = -1
    seen: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        heading_candidate = stripped.replace("**", "").replace("__", "").strip()
        match = _SECTION_HEADING_RE.fullmatch(heading_candidate)
        matched: Optional[str] = None
        remainder = ""
        if match:
            normalized = re.sub(r"[ -]+", "_", match.group(1).lower())
            matched_index = SECTION_NAMES.index(normalized)
            # A heading may only move forward through the canonical document.
            # This keeps prose like "Summary: ..." inside a later section.
            if normalized not in seen and matched_index > current_index:
                matched = normalized
                remainder = match.group(2).strip()
        if matched is not None:
            current = matched
            current_index = SECTION_NAMES.index(matched)
            seen.add(matched)
            if remainder:
                buckets[current].append(remainder)
        elif current is not None:
            buckets[current].append(line)

    return ShotSections(
        subject_definitions="\n".join(buckets["subject_definitions"]).strip(),
        summary="\n".join(buckets["summary"]).strip(),
        retention_analysis="\n".join(buckets["retention_analysis"]).strip(),
        detailed_description="\n".join(buckets["detailed_description"]).strip(),
        overall_soundscape="\n".join(buckets["overall_soundscape"]).strip() or "N/A",
        non_diegetic_music="\n".join(buckets["non_diegetic_music"]).strip() or "N/A",
    )


def _image_data_url(path: str) -> str:
    """Encode a bounded reference preview for an OpenAI-compatible vision request."""
    source = Path(path)
    with Image.open(source) as image:
        image = image.convert("RGB")
        image.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        payload = io.BytesIO()
        image.save(payload, format="JPEG", quality=88, optimize=True)
    encoded = base64.b64encode(payload.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _clean_model_output(content: str) -> str:
    """Remove optional Qwen thinking wrappers before parsing the six H3 sections."""
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = re.sub(r"^```[^\n]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()
    # Small models sometimes ignore "no quotes around the whole response".
    # Remove only a matching pair around the complete response. Literal
    # dialogue and quotation marks inside the response remain untouched.
    return strip_wrapping_quotes(cleaned)


def strip_wrapping_quotes(value: str) -> str:
    """Strip quote pairs enclosing a complete value while preserving inner quotes."""
    cleaned = value.strip()
    changed = True
    while changed and len(cleaned) >= 2:
        changed = False
        for opening, closing in _WRAPPING_QUOTE_PAIRS:
            if cleaned.startswith(opening) and cleaned.endswith(closing):
                cleaned = cleaned[len(opening):-len(closing)].strip()
                changed = True
                break
    return cleaned


def dialogue_lines(dialogue: str) -> list[str]:
    """Return nonblank dialogue lines without user-supplied outer quote marks."""
    cleaned = [strip_wrapping_quotes(line) for line in dialogue.splitlines()]
    return [line for line in cleaned if line]


def quote_dialogue(dialogue: str) -> str:
    """Render the dedicated dialogue field as intentionally quoted verbatim lines."""
    return "\n".join(f'"{line}"' for line in dialogue_lines(dialogue))


def enforce_literal_dialogue(sections: ShotSections, dialogue: str) -> ShotSections:
    """Make the dedicated dialogue box authoritative over any LLM improvisation."""
    detailed = re.sub(
        r"(?:<Subject\s+\d+>[^.\n]*?\b(?:says|asks|whispers|shouts)\s*:\s*)?<d>.*?</d>\.?",
        "",
        sections.detailed_description,
        flags=re.DOTALL | re.IGNORECASE,
    )
    detailed = re.sub(r"[ \t]{2,}", " ", detailed).strip()
    spoken = " ".join(
        f'<Subject 1> says: <d>[English] "{line}"</d>.'
        for line in dialogue_lines(dialogue)
    )
    sections.detailed_description = f"{detailed} {spoken}".strip()
    if spoken and sections.overall_soundscape.lower().startswith("no spoken dialogue"):
        sections.overall_soundscape = "Subtle natural room or environment ambience. No additional dialogue is invented."
    return sections


def split_prompt_context(idea: str) -> tuple[str, str]:
    """Separate Facade's project-direction envelope from the shot request."""
    match = re.fullmatch(
        r"\s*PROJECT-WIDE DIRECTION:\s*(.*?)\s*\n\s*SHOT REQUEST:\s*(.*?)\s*",
        idea,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not match:
        return "", _clean_model_output(idea)
    return _clean_model_output(match.group(1)), _clean_model_output(match.group(2))


def enforce_exclusive_audio(prompt: str, audio_count: int) -> str:
    """Make supplied audio the only requested output audio, including for older saved prompts."""
    if audio_count < 1:
        return prompt
    sections = parse_prompt_to_sections(prompt)
    if not sections.detailed_description:
        return prompt
    retention = [line for line in sections.retention_analysis.splitlines() if not line.lstrip().startswith("<Audio ")]
    for idx in range(1, audio_count + 1):
        retention.append(
            f"<Audio {idx}>: fully_copy - preserve the supplied audio exactly, including waveform, timing, "
            "duration, mix, dynamics, vocals, instrumentation, and silence; generate no additional audio."
        )
    sections.retention_analysis = "\n".join(retention).strip()
    sections.overall_soundscape = "N/A"
    sections.non_diegetic_music = AUDIO_EXCLUSIVE_TEXT
    return compile_sections_to_prompt(sections)


def build_deterministic_ref2av(
    idea: str,
    duration_sec: float,
    mode: str,
    overlap_frames: int,
    picture_roles: list[str],
    audio_roles: list[str],
    project_direction: str = "",
    dialogue: str = "",
) -> ShotSections:
    """Build a valid, production-ready 6-section H3 REF2AV prompt without an external LLM."""
    subj_lines = []
    ret_lines = []
    for idx, role in enumerate(picture_roles, start=1):
        desc = role.strip() or f"the subject/scene shown in <Picture {idx}>"
        subj_lines.append(
            f"<Subject {idx}> is {desc}. Preserve exact visual identity, clothing, colors, and proportions from <Picture {idx}>."
        )
        ret_lines.append(
            f"<Subject {idx}>: fully_preserved - maintain exact visual identity and appearance from <Picture {idx}> throughout."
        )

    if not subj_lines:
        subj_lines.append("<Subject 1> is the primary subject of the shot.")
        ret_lines.append("<Subject 1>: fully_preserved - maintain consistent appearance throughout.")

    for idx, a_role in enumerate(audio_roles, start=1):
        desc = a_role.strip() or "the corresponding soundtrack segment"
        subj_lines.append(f"<Audio {idx}> is {desc}, providing timing, rhythm, and emotional phrasing.")
        ret_lines.append(
            f"<Audio {idx}>: fully_copy - preserve the supplied audio exactly, including its waveform, timing, "
            "duration, mix, dynamics, vocals, instrumentation, and silence; generate no additional audio layers."
        )

    project_direction = project_direction.strip()
    visual_direction = (
        f"Project-wide visual and tonal direction: {project_direction}\n\n"
        if project_direction else ""
    )
    audio_tag = " + audio reuse" if audio_roles else ""
    spoken_lines = dialogue_lines(dialogue)
    dialogue_direction = " ".join(
        f'<Subject 1> says: <d>[English] "{line}"</d>.' for line in spoken_lines
    )
    if mode == "continue":
        overlap_sec = overlap_frames / 24.0
        summary = (
            f"[reference generation + video continuation{audio_tag}] "
            f"The target video is a single continuous shot from beginning to end. {idea.strip()}"
        )
        detailed = (
            f"{visual_direction}Cinematic lighting and color continuity matching the preceding shot.\n\n"
            f"[Shot 1] The camera continues seamlessly from the preceding motion over the first {overlap_sec:.2f}s. "
            f"At 00:{overlap_sec:05.2f}0, {idea.strip()} "
            f"{dialogue_direction} "
            f"(Paced cleanly across {duration_sec:.2f} seconds as one unbroken take.)"
        )
    else:
        summary = (
            f"[reference generation{audio_tag}] "
            f"A cinematic music-video shot featuring <Subject 1>. {idea.strip()}"
        )
        detailed = (
            f"{visual_direction}Cinematic lighting, naturalistic camera movement, and sharp detail.\n\n"
            f"[Shot 1] {idea.strip()} "
            f"{dialogue_direction} "
            f"(Paced cleanly across {duration_sec:.2f} seconds.)"
        )

    non_diegetic = (
        AUDIO_EXCLUSIVE_TEXT
        if audio_roles
        else "N/A"
    )

    return ShotSections(
        subject_definitions="\n".join(subj_lines),
        summary=summary,
        retention_analysis="\n".join(ret_lines),
        detailed_description=detailed,
        overall_soundscape=(
            "N/A"
            if audio_roles
            else "No spoken dialogue. Subtle natural room or environment ambience."
            if not spoken_lines
            else "Subtle natural room or environment ambience. No additional dialogue is invented."
        ),
        non_diegetic_music=non_diegetic,
    )


async def rewrite_prompt(
    idea: str,
    dialogue: str = "",
    task: str = "ref2av",
    duration_sec: float = 12.0,
    aspect_ratio: str = "16:9",
    mode: str = "cut",
    overlap_frames: int = 39,
    picture_roles: list[str] | None = None,
    picture_paths: list[str] | None = None,
    audio_roles: list[str] | None = None,
    llm_base_url: Optional[str] = None,
    llm_model: Optional[str] = None,
    llm_api_key: Optional[str] = None,
) -> tuple[ShotSections, str, str]:
    """Rewrite a plain idea into a structured H3 prompt using an OpenAI-compatible LLM or fallback."""
    picture_roles = picture_roles or []
    picture_paths = picture_paths or []
    audio_roles = audio_roles or []
    project_direction, shot_request = split_prompt_context(idea)
    quoted_dialogue = quote_dialogue(dialogue)

    base_url = (llm_base_url or os.environ.get("H3_LLM_BASE_URL", "")).strip()
    model = (llm_model or os.environ.get("H3_LLM_MODEL", "Qwen/Qwen2.5-14B-Instruct")).strip()
    api_key = (llm_api_key or os.environ.get("H3_LLM_API_KEY", "")).strip()

    if base_url:
        system = REF2AV_SYSTEM_PROMPT if task == "ref2av" else BASE_SYSTEM_PROMPT
        system = f"{system}\n\n{SPEECH_FORMAT_RULE}"
        if audio_roles:
            system = f"{system}\n\n{AUDIO_MASTER_RULE}"
        user_msg = (
            f"Effective duration: {duration_sec:.2f}s\n"
            f"Aspect ratio: {aspect_ratio}\n"
            f"Shot mode: {'seamless video continuation (overlap ' + str(overlap_frames) + ' frames)' if mode == 'continue' else 'fresh cut'}\n"
            f"Pictures: {picture_roles}\n"
            f"Audios: {audio_roles}\n"
            f"Audio policy: {'The supplied audio is the exclusive locked master. Preserve it exactly and generate no other audio.' if audio_roles else 'Generate audio only as requested.'}\n"
            f"Project-wide direction (production constraint; never dialogue): {project_direction or 'N/A'}\n"
            f"Scene description (never dialogue): {shot_request}\n"
            f"Literal dialogue (verbatim; quotation marks here are intentional):\n{quoted_dialogue or 'N/A'}"
        )
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            if base_url.startswith("comfy://"):
                from comfy_runner import COMFY_URLS, submit_text_and_wait

                model = comfy_rewriter_model(task)
                graph, output_node = build_comfy_rewriter_graph(
                    model=model,
                    system=system,
                    user_msg=user_msg,
                    picture_paths=picture_paths,
                )
                content = _clean_model_output(
                    await submit_text_and_wait(graph, output_node, comfy_url=COMFY_URLS[0])
                )
            else:
                user_content: list[dict[str, object]] = [{"type": "text", "text": user_msg}]
                for idx, path in enumerate(picture_paths, start=1):
                    try:
                        user_content.append({"type": "text", "text": f"<Picture {idx}>:"})
                        user_content.append({"type": "image_url", "image_url": {"url": _image_data_url(path)}})
                    except Exception as exc:
                        raise ValueError(f"Could not attach <Picture {idx}> to prompt rewrite") from exc
                async with httpx.AsyncClient(timeout=180.0) as client:
                    resp = await client.post(
                        f"{base_url.rstrip('/')}/chat/completions",
                        headers=headers,
                        json={
                            "model": model,
                            "messages": [
                                {"role": "system", "content": system},
                                {"role": "user", "content": user_content},
                            ],
                            "temperature": 0.45,
                            "max_tokens": 4096,
                            "chat_template_kwargs": {"enable_thinking": False},
                        },
                    )
                    resp.raise_for_status()
                    content = _clean_model_output(resp.json()["choices"][0]["message"]["content"].strip())
            sections = parse_prompt_to_sections(content)
            if sections.subject_definitions and sections.summary and sections.detailed_description:
                sections = enforce_literal_dialogue(sections, dialogue)
                compiled = compile_sections_to_prompt(sections)
                if audio_roles:
                    compiled = enforce_exclusive_audio(compiled, len(audio_roles))
                    sections = parse_prompt_to_sections(compiled)
                return sections, compiled, "llm"
            if task != "ref2av":
                base_sections = _parse_base_prompt(content)
                if base_sections is not None:
                    base_sections = enforce_literal_dialogue(base_sections, dialogue)
                    if audio_roles:
                        base_sections.overall_soundscape = "N/A"
                        base_sections.non_diegetic_music = AUDIO_EXCLUSIVE_TEXT
                    compiled = compile_base_sections_to_prompt(base_sections)
                    return base_sections, compiled, "llm"
        except Exception as exc:
            fallback_url = os.environ.get("H3_LLM_BASE_URL", "").strip()
            if base_url.startswith("comfy://") and fallback_url.startswith(("http://", "https://")):
                logger.warning("Native Comfy prompt rewriter failed; trying the server fallback: %s", exc)
                return await rewrite_prompt(
                    idea=idea,
                    dialogue=dialogue,
                    task=task,
                    duration_sec=duration_sec,
                    aspect_ratio=aspect_ratio,
                    mode=mode,
                    overlap_frames=overlap_frames,
                    picture_roles=picture_roles,
                    picture_paths=picture_paths,
                    audio_roles=audio_roles,
                    llm_base_url=fallback_url,
                    llm_model=llm_model,
                    llm_api_key=llm_api_key,
                )
            logger.warning("H3 prompt rewriter unavailable; using structured fallback: %s", exc)

    sections = build_deterministic_ref2av(
        idea=shot_request,
        duration_sec=duration_sec,
        mode=mode,
        overlap_frames=overlap_frames,
        picture_roles=picture_roles,
        audio_roles=audio_roles,
        project_direction=project_direction,
        dialogue=dialogue,
    )
    return sections, compile_sections_to_prompt(sections), "structured_template"


CREATIVE_EXPAND_SYSTEM_PROMPT = """You are a careful shot editor. The current shot idea is the director's decision. Make only a light descriptive pass.
Rules:
- Output ONLY one concise paragraph. Keep short shots short. Return an already precise idea unchanged. No markdown headers, no bullet points, no quotes around the whole response, no meta-commentary.
- It is urgently critical that you do not use extra quotation marks. Quotation marks are permitted only to mark literal dialogue spoken by a character. Never quote camera direction, staging, project direction, visual description, or the complete response.
- Expand only the scene description. Dialogue is supplied in a separate field; do not repeat, rewrite, embellish, or include it in your response.
- Preserve who does what to whom, action order, timing, location, framing, camera motion, emotional intent, exclusions and negations. Keep stillness and silence when requested.
- Add at most two subtle details of texture or lighting consistent with the shot. Never invent actions, reactions, people, props, motives, cuts, or camera moves.
- Copy every @name tag from the current shot exactly, including case, punctuation within the tag, repetitions and order. Keep each tag attached to its original action. Never add tags from context, replace tags with pronouns, or expand them into picture or subject labels.
- Preserve any exact spoken words, lyrics, or on-screen text from the user's request verbatim—never invent extra dialogue or text.
- Project direction and previous shots supply background only. Use compatible visual details for continuity. Never carry over events or override the current shot.
- Never output section labels like "Subject Definitions:" or "Detailed Description:"—that formatting happens in the next stage."""


# Preserve repeated mentions and their order. Ignore email addresses.
REFERENCE_TAG = re.compile(r"(?<![\w@])@[\w]+(?:-[\w]+)*")
_H3_LABEL = re.compile(r"<(?:Picture|Subject|Audio|Video)\s+\d+>", re.I)


class CreativeEditError(ValueError):
    """An unsafe edit should leave the original shot intact."""


def validate_creative_edit(idea: str, text: str) -> None:
    for pattern in (REFERENCE_TAG, _H3_LABEL):
        if pattern.findall(idea) != pattern.findall(text):
            raise CreativeEditError("Reference tags changed. Your original shot has been kept.")


async def creative_expand_prompt(
    idea: str,
    dialogue: str = "",
    project_prompt: str = "",
    previous_prompt: str = "",
    duration_sec: float = 12.0,
    aspect_ratio: str = "16:9 (Widescreen)",
    mode: str = "cut",
    picture_roles: list[str] | None = None,
    audio_roles: list[str] | None = None,
    video_roles: list[str] | None = None,
    lora_names: list[str] | None = None,
    max_tokens: int = 220,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
) -> str:
    """Use a small Gemma 3 model to add concise creative detail before H3 structural formatting."""
    base_url = (llm_base_url or os.environ.get("H3_CREATIVE_LLM_BASE_URL") or "http://127.0.0.1:8012/v1").rstrip("/")
    model = llm_model or os.environ.get("H3_CREATIVE_LLM_MODEL") or "gemma-3-4b-creative"
    clamped_tokens = max(64, min(512, int(max_tokens)))

    context_lines = [
        f"Duration: {duration_sec:.1f}s | Aspect: {aspect_ratio} | Mode: {'seamless continuation from previous shot' if mode == 'continue' else 'fresh cut'}",
    ]
    if project_prompt.strip():
        context_lines.append(f"Project-wide direction: {project_prompt.strip()}")
    if previous_prompt.strip():
        context_lines.append(f"Previous shot context: {previous_prompt.strip()[:600]}")
    if picture_roles:
        context_lines.append(f"Picture references: {', '.join(picture_roles)}")
    if video_roles:
        context_lines.append(f"Video references: {', '.join(video_roles)}")
    if audio_roles:
        context_lines.append(f"Audio references: {', '.join(audio_roles)}")
    if lora_names:
        context_lines.append(f"Active style/LoRA cues: {', '.join(lora_names)}")
    if dialogue_lines(dialogue):
        context_lines.append("Separate literal dialogue exists and must not be repeated in the scene-description response.")
    tags = REFERENCE_TAG.findall(idea)
    if tags:
        context_lines.append("Exact tag sequence required in this shot: " + " ".join(tags))
    context_lines.append(f"Shot idea to expand: {idea.strip()}")

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            f"{base_url}/chat/completions",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": CREATIVE_EXPAND_SYSTEM_PROMPT},
                    {"role": "user", "content": "\n".join(context_lines)},
                ],
                "temperature": 0.35,
                "max_tokens": clamped_tokens,
            },
        )
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
        if choice.get("finish_reason") == "length":
            raise CreativeEditError("Expansion was cut off. Your original shot has been kept.")
        text = _clean_model_output(choice["message"]["content"].strip())
        if not text:
            raise RuntimeError("Creative expander returned an empty response.")
        validate_creative_edit(idea, text)
        return text
