from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

if __package__:
    from .generation_modes import Mode
else:
    from generation_modes import Mode


class AssetItem(BaseModel):
    id: str
    kind: Literal["picture", "audio", "video"]
    name: str
    filename: str
    path: str
    role: str = ""  # e.g. "Character Sheet: Protagonist", "Location: Alley", "Voice Ref"
    width: Optional[int] = None
    height: Optional[int] = None
    duration_sec: Optional[float] = None


class LoraConfig(BaseModel):
    name: str
    strength: float = 1.0
    enabled: bool = True


class ShotSections(BaseModel):
    subject_definitions: str = ""
    summary: str = ""
    retention_analysis: str = ""
    detailed_description: str = ""
    overall_soundscape: str = "N/A"
    non_diegetic_music: str = "<Audio 1> is reused as the soundtrack for this segment."


class TakeResult(BaseModel):
    id: str
    seed: int
    status: Literal["queued", "running", "completed", "failed", "cancelled"] = "queued"
    video_url: Optional[str] = None
    video_path: Optional[str] = None
    last_frame_url: Optional[str] = None
    last_frame_path: Optional[str] = None
    upscaled_video_url: Optional[str] = None
    upscaled_video_path: Optional[str] = None
    latent_path: Optional[str] = None
    continuation_engine: Optional[Literal["latent", "video"]] = None
    clip_start_sec: Optional[float] = None
    frame_count: Optional[int] = None
    error: Optional[str] = None
    generation_prompt: Optional[str] = None
    duration_ms: Optional[int] = None
    started_at: Optional[str] = None


class Shot(BaseModel):
    id: str
    index: int
    title: str = "Untitled Shot"
    start_sec: float = 0.0
    duration_sec: float = 12.0
    mode: Literal["cut", "continue"] = "cut"
    parent_shot_id: Optional[str] = None
    parent_take_id: Optional[str] = None
    overlap_frames: int = 39  # 22, 39, or 56
    seam_trim_frames: int = 0  # Fine-tune adjustment on this shot's start (+/- frames)
    seam_end_trim_frames: int = 0  # Fine-tune adjustment on the previous shot's end (+/- frames)
    seam_crossfade_frames: int = 0  # Optional micro-crossfade at the cut (0, 2, 4, or 6 frames)
    megapixels: float = 0.6
    aspect_ratio: str = "16:9 (Widescreen)"
    generation_mode: Optional[Mode] = None
    steps: int = 8
    sampler: str = "lcm"
    scheduler: str = "beta57"
    model_name: str = "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_int8_convrot.safetensors"
    use_sparse_attention: bool = True
    use_latent_upscale: bool = True
    latent_upscale_megapixels: float = Field(default=1.5, ge=0.1, le=4.0)
    latent_upscale_sharpness: int = Field(default=1, ge=1, le=6)
    loras: list[LoraConfig] = Field(default_factory=list)
    picture_asset_ids: list[str] = Field(default_factory=list)
    audio_asset_ids: list[str] = Field(default_factory=list)
    video_asset_ids: list[str] = Field(default_factory=list)
    use_album_slice: bool = True
    sections: ShotSections = Field(default_factory=ShotSections)
    reference_key: str = ""
    user_prompt: str = ""
    dialogue: str = ""
    raw_prompt: str = ""
    yolo_batch_id: Optional[str] = None
    yolo_original_prompt: str = ""
    yolo_prompt_enhanced: bool = False
    prompt_rewrite_source: Literal["", "llm", "structured_template"] = ""
    yolo_auto_assemble: bool = True
    takes: list[TakeResult] = Field(default_factory=list)
    approved_take_id: Optional[str] = None
    status: Literal["draft", "rendering", "ready", "approved", "failed"] = "draft"


class CastEntry(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    tag: str = Field(pattern=r"^[a-zA-Z0-9_]+(-[a-zA-Z0-9_]+)*$", max_length=64)
    description: str = Field(default="", max_length=3000)
    pictures: list[str] = Field(min_length=1, max_length=9)


class Project(BaseModel):
    cast: list[CastEntry] = Field(default_factory=list)
    id: str
    name: str
    parent_project_id: Optional[str] = None
    scene_name: Optional[str] = None
    created_at: str
    updated_at: str
    album_filename: Optional[str] = None
    album_path: Optional[str] = None
    album_url: Optional[str] = None
    album_duration_sec: float = 0.0
    assets: list[AssetItem] = Field(default_factory=list)
    shots: list[Shot] = Field(default_factory=list)
    assembled_video_url: Optional[str] = None
    takes_per_render: int = Field(default=4, ge=1, le=8)
    project_prompt: str = ""
    reference_scope: Literal["shot", "project"] = "shot"
    creative_model: Literal["standard", "abliterated"] = "standard"
    locked_seed: Optional[int] = Field(default=None, ge=1, le=2**31 - 1)
    hf_sync_repo: str = ""
    hf_sync_enabled: bool = False
    last_hf_sync_at: Optional[str] = None
    last_hf_sync_status: Optional[str] = None
    sync_after_render: bool = False


class StudioSettings(BaseModel):
    """Machine-wide settings that remain available before any project exists."""

    hf_sync_repo: str = ""
    hf_sync_enabled: bool = False
    creative_model: Literal["standard", "abliterated"] = "standard"
    last_hf_sync_at: Optional[str] = None
    last_hf_sync_status: Optional[str] = None


class UpdateStudioSettingsRequest(BaseModel):
    hf_sync_repo: Optional[str] = None
    hf_sync_enabled: Optional[bool] = None
    creative_model: Optional[Literal["standard", "abliterated"]] = None


class RestoreStudioRequest(BaseModel):
    hf_sync_repo: str


class CreateProjectRequest(BaseModel):
    name: str
    parent_project_id: Optional[str] = None


class UpdateProjectSettingsRequest(BaseModel):
    cast: Optional[list[CastEntry]] = None
    hf_sync_repo: Optional[str] = None
    hf_sync_enabled: Optional[bool] = None
    takes_per_render: Optional[int] = Field(default=None, ge=1, le=8)
    project_prompt: Optional[str] = None
    reference_scope: Optional[Literal["shot", "project"]] = None
    creative_model: Optional[Literal["standard", "abliterated"]] = None
    locked_seed: Optional[int] = Field(default=None, ge=1, le=2**31 - 1)
    clear_locked_seed: Optional[bool] = None


class CreateShotRequest(BaseModel):
    title: Optional[str] = None
    start_sec: Optional[float] = None
    duration_sec: float = 12.0
    mode: Literal["cut", "continue"] = "cut"
    parent_shot_id: Optional[str] = None
    parent_take_id: Optional[str] = None
    overlap_frames: int = 39


class AutoSliceRequest(BaseModel):
    shot_duration_sec: float = 12.0
    max_shots: Optional[int] = None


class RenderShotRequest(BaseModel):
    num_takes: int = 4
    base_seed: Optional[int] = None


class ApproveTakeRequest(BaseModel):
    take_id: str


class CreativeExpandRequest(BaseModel):
    project_id: Optional[str] = None
    shot_id: Optional[str] = None
    idea: str
    dialogue: str = ""
    previous_prompt: str = ""
    duration_sec: float = 12.0
    aspect_ratio: str = "16:9 (Widescreen)"
    mode: Literal["cut", "continue"] = "cut"
    picture_roles: list[str] = Field(default_factory=list)
    audio_roles: list[str] = Field(default_factory=list)
    video_roles: list[str] = Field(default_factory=list)
    lora_names: list[str] = Field(default_factory=list)
    max_tokens: int = Field(default=220, ge=64, le=512)


class RewritePromptRequest(BaseModel):
    project_id: Optional[str] = None
    idea: str
    dialogue: str = ""
    task: Literal["ref2av", "t2av", "i2av", "fl2av", "l2av"] = "ref2av"
    duration_sec: float = 12.0
    aspect_ratio: str = "16:9"
    mode: Literal["cut", "continue"] = "cut"
    overlap_frames: int = 39
    picture_roles: list[str] = Field(default_factory=list)
    picture_asset_ids: list[str] = Field(default_factory=list)
    audio_roles: list[str] = Field(default_factory=list)
    lora_names: list[str] = Field(default_factory=list)
    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None
    llm_api_key: Optional[str] = None


class DownloadLoraRequest(BaseModel):
    source: str
    filename: Optional[str] = None
    common_name: str
    mandatory_keywords: str = ""
    default_strength: float = Field(default=1.0, ge=0.0, le=2.0)


class UpdateLoraCatalogRequest(BaseModel):
    filename: str
    common_name: str
    mandatory_keywords: str = ""
    default_strength: float = Field(default=1.0, ge=0.0, le=2.0)


class YoloShotItem(BaseModel):
    title: Optional[str] = None
    idea: str
    duration_sec: float = 12.0
    lora_name: str = ""
    lora_names: list[str] = Field(default_factory=list)
    lora_strength: float = 1.0
    picture_asset_ids: list[str] = Field(default_factory=list)
    audio_asset_ids: list[str] = Field(default_factory=list)
    video_asset_ids: list[str] = Field(default_factory=list)


class YoloRunRequest(BaseModel):
    shots: list[YoloShotItem]
    megapixels: float = 0.6
    aspect_ratio: str = "16:9 (Widescreen)"
    generation_mode: Optional[Mode] = None
    steps: int = 8
    overlap_frames: int = 39
    use_album_slice: bool = True
    auto_assemble: bool = True
