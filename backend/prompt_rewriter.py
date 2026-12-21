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


def parse_prompt_to_sections(text: str) -> ShotSections:
    """Parse a 6-section REF2AV prompt string back into structured fields."""
    keys = [
        "subject_definitions:",
        "summary:",
        "retention_analysis:",
        "detailed_description:",
        "overall_soundscape:",
        "non_diegetic_music:",
    ]
    buckets: dict[str, list[str]] = {k: [] for k in keys}
    current: Optional[str] = None
    for line in text.splitlines():
        stripped = line.strip()
        matched = next((k for k in keys if stripped.lower().startswith(k)), None)
        if matched:
            current = matched
            remainder = stripped[len(matched):].strip()
            if remainder:
                buckets[current].append(remainder)
        elif current is not None:
            buckets[current].append(line)

    return ShotSections(
        subject_definitions="\n".join(buckets["subject_definitions:"]).strip(),
        summary="\n".join(buckets["summary:"]).strip(),
        retention_analysis="\n".join(buckets["retention_analysis:"]).strip(),
        detailed_description="\n".join(buckets["detailed_description:"]).strip(),
        overall_soundscape="\n".join(buckets["overall_soundscape:"]).strip() or "N/A",
        non_diegetic_music="\n".join(buckets["non_diegetic_music:"]).strip() or "N/A",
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
    return cleaned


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

    audio_tag = " + audio reuse" if audio_roles else ""
    if mode == "continue":
        overlap_sec = overlap_frames / 24.0
        summary = (
            f"[reference generation + video continuation{audio_tag}] "
            f"The target video is a single continuous shot from beginning to end. {idea.strip()}"
        )
        detailed = (
            f"Cinematic lighting and color continuity matching the preceding shot.\n\n"
            f"[Shot 1] The camera continues seamlessly from the preceding motion over the first {overlap_sec:.2f}s. "
            f"At 00:{overlap_sec:05.2f}0, {idea.strip()} "
            f"(Paced cleanly across {duration_sec:.2f} seconds as one unbroken take.)"
        )
    else:
        summary = (
            f"[reference generation{audio_tag}] "
            f"A cinematic music-video shot featuring <Subject 1>. {idea.strip()}"
        )
        detailed = (
            f"Cinematic lighting, naturalistic camera movement, and sharp detail.\n\n"
            f"[Shot 1] {idea.strip()} "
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
        overall_soundscape="N/A" if audio_roles else "Subtle natural room or environment ambience.",
        non_diegetic_music=non_diegetic,
    )


async def rewrite_prompt(
    idea: str,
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

    base_url = (llm_base_url or os.environ.get("H3_LLM_BASE_URL", "")).strip()
    model = (llm_model or os.environ.get("H3_LLM_MODEL", "Qwen/Qwen2.5-14B-Instruct")).strip()
    api_key = (llm_api_key or os.environ.get("H3_LLM_API_KEY", "")).strip()

    if base_url:
        system = REF2AV_SYSTEM_PROMPT if task == "ref2av" else BASE_SYSTEM_PROMPT
        if audio_roles:
            system = f"{system}\n\n{AUDIO_MASTER_RULE}"
        user_msg = (
            f"Effective duration: {duration_sec:.2f}s\n"
            f"Aspect ratio: {aspect_ratio}\n"
            f"Shot mode: {'seamless video continuation (overlap ' + str(overlap_frames) + ' frames)' if mode == 'continue' else 'fresh cut'}\n"
            f"Pictures: {picture_roles}\n"
            f"Audios: {audio_roles}\n"
            f"Audio policy: {'The supplied audio is the exclusive locked master. Preserve it exactly and generate no other audio.' if audio_roles else 'Generate audio only as requested.'}\n"
            f"User request: {idea}"
        )
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        user_content: list[dict[str, object]] = [{"type": "text", "text": user_msg}]
        for idx, path in enumerate(picture_paths, start=1):
            try:
                user_content.append({"type": "text", "text": f"<Picture {idx}>:"})
                user_content.append({"type": "image_url", "image_url": {"url": _image_data_url(path)}})
            except Exception as exc:
                logger.warning("Could not attach picture %s to prompt rewrite: %s", path, exc)
        try:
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
                    compiled = compile_sections_to_prompt(sections)
                    if audio_roles:
                        compiled = enforce_exclusive_audio(compiled, len(audio_roles))
                        sections = parse_prompt_to_sections(compiled)
                    return sections, compiled, "llm"
        except Exception as exc:
            logger.warning("H3 prompt rewriter unavailable; using structured fallback: %s", exc)

    sections = build_deterministic_ref2av(
        idea=idea,
        duration_sec=duration_sec,
        mode=mode,
        overlap_frames=overlap_frames,
        picture_roles=picture_roles,
        audio_roles=audio_roles,
    )
    return sections, compile_sections_to_prompt(sections), "structured_template"
