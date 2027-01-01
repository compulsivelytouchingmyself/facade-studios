export interface AssetItem {
  id: string;
  kind: 'picture' | 'audio' | 'video';
  name: string;
  filename: string;
  path: string;
  role: string;
  width?: number;
  height?: number;
  duration_sec?: number;
}

export interface LoraConfig {
  name: string;
  strength: number;
  enabled: boolean;
}

export interface ShotSections {
  subject_definitions: string;
  summary: string;
  retention_analysis: string;
  detailed_description: string;
  overall_soundscape: string;
  non_diegetic_music: string;
}

export interface TakeResult {
  id: string;
  seed: number;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  video_url?: string;
  last_frame_url?: string;
  upscaled_video_url?: string;
  error?: string;
  generation_prompt?: string;
  duration_ms?: number;
  started_at?: string;
}

export interface LoraCatalogEntry {
  common_name: string;
  filename: string;
  mandatory_keywords: string;
  default_strength?: number;
}

export interface Shot {
  id: string;
  index: number;
  title: string;
  start_sec: number;
  duration_sec: number;
  mode: 'cut' | 'continue';
  parent_shot_id?: string;
  parent_take_id?: string;
  overlap_frames: number;
  seam_trim_frames?: number;
  seam_end_trim_frames?: number;
  seam_crossfade_frames?: number;
  megapixels: number;
  aspect_ratio: string;
  steps: number;
  sampler: string;
  scheduler: string;
  generation_mode?: 'draft' | 'production' | 'quality' | null;
  model_name: string;
  use_sparse_attention: boolean;
  use_latent_upscale?: boolean;
  latent_upscale_megapixels?: number;
  latent_upscale_sharpness?: number;
  loras: LoraConfig[];
  picture_asset_ids: string[];
  audio_asset_ids: string[];
  video_asset_ids?: string[];
  use_album_slice: boolean;
  sections: ShotSections;
  user_prompt: string;
  reference_key?: string;
  dialogue?: string;
  raw_prompt: string;
  yolo_batch_id?: string;
  yolo_original_prompt?: string;
  yolo_prompt_enhanced?: boolean;
  prompt_rewrite_source?: '' | 'llm' | 'structured_template';
  yolo_auto_assemble?: boolean;
  takes: TakeResult[];
  approved_take_id?: string;
  status: 'draft' | 'rendering' | 'ready' | 'approved' | 'failed';
}

export interface Project {
  cast: CastEntry[];
  id: string;
  name: string;
  parent_project_id?: string | null;
  scene_name?: string | null;
  created_at: string;
  updated_at: string;
  album_filename?: string;
  album_url?: string;
  album_duration_sec: number;
  assets: AssetItem[];
  shots: Shot[];
  assembled_video_url?: string;
  takes_per_render: number;
  project_prompt: string;
  reference_scope?: 'shot' | 'project';
  creative_model?: 'standard' | 'abliterated';
  locked_seed?: number | null;
  hf_sync_repo: string;
  hf_sync_enabled: boolean;
  last_hf_sync_at?: string;
  last_hf_sync_status?: string;
  sync_after_render?: boolean;
}

export interface StudioSettings {
  hf_sync_repo: string;
  hf_sync_enabled: boolean;
  creative_model: 'standard' | 'abliterated';
  last_hf_sync_at?: string;
  last_hf_sync_status?: string;
}

export interface GpuStats {
  index?: number;
  name: string;
  gpu_util: number;
  mem_used_gb: number;
  mem_total_gb: number;
  temp_c: number;
  power_w: number;
}

export interface YoloShotDraft {
  id: string;
  title: string;
  idea: string;
  duration_sec: number;
  lora_name: string;
  lora_names?: string[];
  lora_strength: number;
  picture_asset_ids: string[];
  audio_asset_ids: string[];
  video_asset_ids?: string[];
}

export interface AssemblyProgress {
  state: 'idle' | 'running' | 'completed' | 'failed';
  percent: number;
  step: string;
  video_url?: string | null;
  error?: string | null;
}

export interface ColorMatchStatus {
  state: 'idle' | 'running' | 'completed' | 'failed';
  percent: number;
  step: string;
  segment_count?: number;
  output_url?: string | null;
  mode?: 'hero' | 'chain';
  segment_sec?: number;
  hero_index?: number;
  strength?: number;
  boundary_previews?: {
    raw_before?: string;
    raw_after?: string;
    fixed_before?: string;
    fixed_after?: string;
  };
  error?: string | null;
}

export interface SystemStatus {
  comfy: { online: boolean; error?: string; stats?: any; worker_count?: number; online_count?: number };
  engines?: {
    h3: { online: boolean; error?: string; node_registered?: boolean };
    upscaler?: { online: boolean; error?: string; node_registered?: boolean };
    prompt_rewriter: { online: boolean; error?: string; models?: string[] };
    creative_expander: { online: boolean; error?: string; models?: string[] };
  };
  gpu?: GpuStats | null;
  gpus?: GpuStats[];
  comfy_urls?: string[];
  queue_depth: number;
  active_render: { project_id: string; shot_id: string; take_id: string; state: string };
  gb10_modes?: boolean;
  available_unets: string[];
  available_loras: string[];
  lora_catalog: LoraCatalogEntry[];
  lora_catalog_path: string;
  assembly?: Record<string, AssemblyProgress>;
  data_root: string;
}

export interface CastEntry {
  name: string;
  tag: string;
  description: string;
  pictures: string[];
}
