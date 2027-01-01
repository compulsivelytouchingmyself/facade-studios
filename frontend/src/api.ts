import { AssemblyProgress, ColorMatchStatus, Project, Shot, ShotSections, StudioSettings, SystemStatus } from './types';

export interface UploadProgress {
  loaded: number;
  total: number;
  percent: number;
  chunk: number;
  totalChunks: number;
}

const UPLOAD_CHUNK_BYTES = 4 * 1024 * 1024; // 4 MB keeps mobile/proxy requests under typical limits

function makeUploadId(): string {
  const rand = Math.random().toString(36).slice(2, 12);
  return `upl_${Date.now().toString(36)}_${rand}`;
}

function sendChunkXhr(
  fd: FormData,
  onLoaded: (loaded: number) => void,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/uploads/chunk');
    xhr.timeout = 120000;
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) onLoaded(ev.loaded);
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve();
      } else {
        reject(new Error(`${xhr.status}: ${xhr.responseText || xhr.statusText}`));
      }
    };
    xhr.onerror = () => reject(new Error('Network connection dropped during upload chunk'));
    xhr.ontimeout = () => reject(new Error('Upload chunk timed out'));
    xhr.send(fd);
  });
}

async function chunkedUpload<T>(
  file: File,
  meta: {
    target: 'album' | 'asset' | 'color_match';
    project_id: string;
    kind?: 'picture' | 'audio' | 'video';
    role?: string;
  },
  onProgress?: (p: UploadProgress) => void,
): Promise<T> {
  const totalBytes = file.size;
  const totalChunks = Math.max(1, Math.ceil(totalBytes / UPLOAD_CHUNK_BYTES));
  const uploadId = makeUploadId();

  let uploadedBefore = 0;
  for (let i = 0; i < totalChunks; i += 1) {
    const start = i * UPLOAD_CHUNK_BYTES;
    const end = Math.min(totalBytes, start + UPLOAD_CHUNK_BYTES);
    const slice = file.slice(start, end);
    const chunkSize = end - start;

    let lastErr: unknown = null;
    for (let attempt = 0; attempt < 3; attempt += 1) {
      try {
        const fd = new FormData();
        fd.append('upload_id', uploadId);
        fd.append('chunk_index', String(i));
        fd.append('total_chunks', String(totalChunks));
        fd.append('chunk', slice, `part_${i}`);
        await sendChunkXhr(fd, (loadedInChunk) => {
          const loaded = Math.min(totalBytes, uploadedBefore + loadedInChunk);
          const percent = totalBytes > 0 ? Math.min(99, Math.round((loaded / totalBytes) * 100)) : 99;
          onProgress?.({ loaded, total: totalBytes, percent, chunk: i + 1, totalChunks });
        });
        lastErr = null;
        break;
      } catch (err) {
        lastErr = err;
        if (attempt < 2) {
          await new Promise((r) => setTimeout(r, 500 * (attempt + 1) * (attempt + 1)));
        }
      }
    }
    if (lastErr) {
      throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
    }
    uploadedBefore += chunkSize;
    const percent = totalBytes > 0 ? Math.min(99, Math.round((uploadedBefore / totalBytes) * 100)) : 99;
    onProgress?.({ loaded: uploadedBefore, total: totalBytes, percent, chunk: i + 1, totalChunks });
  }

  const result = await jsonFetch<T>('/api/uploads/complete', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      upload_id: uploadId,
      total_chunks: totalChunks,
      filename: file.name,
      ...meta,
    }),
  });
  onProgress?.({ loaded: totalBytes, total: totalBytes, percent: 100, chunk: totalChunks, totalChunks });
  return result;
}

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status}: ${txt}`);
  }
  return res.json();
}

export const api = {
  getStatus: () => jsonFetch<SystemStatus>('/api/system/status'),
  startEngine: (engine: 'h3' | 'upscaler' | 'prompt_rewriter' | 'creative_expander') =>
    jsonFetch<{ engine: string; health: { online: boolean; error?: string } }>(`/api/system/engines/${engine}/start`, {
      method: 'POST',
    }),
  getStudioSettings: () => jsonFetch<StudioSettings>('/api/studio/settings'),
  updateStudioSettings: (hfSyncRepo: string, hfSyncEnabled: boolean) =>
    jsonFetch<StudioSettings>('/api/studio/settings', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ hf_sync_repo: hfSyncRepo, hf_sync_enabled: hfSyncEnabled }),
    }),
  restoreStudioHf: (hfSyncRepo: string) =>
    jsonFetch<{ settings: StudioSettings; project_count: number; projects: Project[] }>('/api/studio/restore-hf', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ hf_sync_repo: hfSyncRepo }),
    }),
  syncStudioHf: () => jsonFetch<StudioSettings>('/api/studio/sync-hf', { method: 'POST' }),
  pullStudioHf: () => jsonFetch<StudioSettings>('/api/studio/pull-hf', { method: 'POST' }),
  syncStudioHfBoth: () => jsonFetch<StudioSettings>('/api/studio/sync-hf-both', { method: 'POST' }),
  setStudioCreativeModel: (mode: 'standard' | 'abliterated') =>
    jsonFetch<{ settings: StudioSettings; mode: string; filename: string; downloaded: boolean; restarted: boolean }>(
      '/api/studio/creative-model',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode }),
      },
    ),
  listProjects: () => jsonFetch<Project[]>('/api/projects'),
  createProject: (name: string, parentProjectId?: string | null) =>
    jsonFetch<Project>('/api/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name,
        ...(parentProjectId ? { parent_project_id: parentProjectId } : {}),
      }),
    }),
  saveCast: (id: string, cast: Project["cast"]) =>
    jsonFetch<Project>(`/api/projects/${id}/settings`, {
      method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ cast }),
    }),
  updateProjectSettings: (
    projectId: string,
    hfSyncRepo: string,
    hfSyncEnabled: boolean,
    projectPrompt = '',
    lockedSeed?: number | null,
    referenceScope?: 'shot' | 'project',
  ) =>
    jsonFetch<Project>(`/api/projects/${projectId}/settings`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        hf_sync_repo: hfSyncRepo,
        hf_sync_enabled: hfSyncEnabled,
        project_prompt: projectPrompt,
        ...(referenceScope ? { reference_scope: referenceScope } : {}),
        ...(lockedSeed === undefined
          ? {}
          : lockedSeed === null
            ? { clear_locked_seed: true }
            : { locked_seed: lockedSeed }),
      }),
    }),
  toggleReference: (projectId: string, kind: 'picture' | 'audio' | 'video', assetId: string, shotId?: string) =>
    jsonFetch<Project>(`/api/projects/${projectId}/references/toggle`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ kind, asset_id: assetId, shot_id: shotId || '' }),
    }),
  updateTakesPerRender: (projectId: string, takesPerRender: number) =>
    jsonFetch<Project>(`/api/projects/${projectId}/settings`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ takes_per_render: takesPerRender }),
    }),
  syncProjectHf: (projectId: string) =>
    jsonFetch<Project>(`/api/projects/${projectId}/sync-hf`, { method: 'POST' }),
  pullProjectHf: (projectId: string) =>
    jsonFetch<Project>(`/api/projects/${projectId}/pull-hf`, { method: 'POST' }),
  syncProjectHfBoth: (projectId: string) =>
    jsonFetch<Project>(`/api/projects/${projectId}/sync-hf-both`, { method: 'POST' }),
  getProject: (id: string) => jsonFetch<Project>(`/api/projects/${id}`),
  shotAudioPreviewUrl: (projectId: string, shotId: string) =>
    `/api/projects/${projectId}/shots/${shotId}/audio-preview`,
  deleteTake: (projectId: string, shotId: string, takeId: string) =>
    jsonFetch<Project>(`/api/projects/${projectId}/shots/${shotId}/takes/${takeId}`, { method: 'DELETE' }),
  takePreviewUrl: (projectId: string, shotId: string, takeId: string) =>
    `/api/projects/${projectId}/shots/${shotId}/takes/${takeId}/preview`,

  uploadAlbum: async (projectId: string, file: File, onProgress?: (p: UploadProgress) => void) =>
    chunkedUpload<Project>(file, { target: 'album', project_id: projectId }, onProgress),

  autoSliceAlbum: (projectId: string, shotDurationSec: number, maxShots?: number) =>
    jsonFetch<Project>(`/api/projects/${projectId}/auto-slice`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ shot_duration_sec: shotDurationSec, max_shots: maxShots ?? null }),
    }),

  uploadAsset: async (
    projectId: string,
    kind: 'picture' | 'audio' | 'video',
    role: string,
    file: File,
    onProgress?: (p: UploadProgress) => void,
  ) =>
    chunkedUpload<Project>(file, { target: 'asset', project_id: projectId, kind, role }, onProgress),

  createShot: (
    projectId: string,
    payload: {
      title?: string;
      start_sec?: number;
      duration_sec?: number;
      mode?: 'cut' | 'continue';
      parent_shot_id?: string;
      parent_take_id?: string;
      overlap_frames?: number;
    }
  ) =>
    jsonFetch<Project>(`/api/projects/${projectId}/shots`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  updateShot: (projectId: string, shot: Shot) =>
    jsonFetch<Project>(`/api/projects/${projectId}/shots/${shot.id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(shot),
    }),

  setCreativeModel: (projectId: string, mode: 'standard' | 'abliterated') =>
    jsonFetch<{ project: Project; mode: string; filename: string; downloaded: boolean; restarted: boolean }>(
      `/api/projects/${projectId}/creative-model`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode }),
      },
    ),

  creativeExpandPrompt: (payload: {
    project_id: string;
    shot_id?: string;
    idea: string;
    dialogue?: string;
    previous_prompt?: string;
    duration_sec: number;
    aspect_ratio: string;
    mode: 'cut' | 'continue';
    picture_roles: string[];
    audio_roles: string[];
    video_roles: string[];
    lora_names: string[];
    max_tokens?: number;
  }) =>
    jsonFetch<{ expanded_prompt: string; source: string; max_tokens: number }>('/api/prompt/creative-expand', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  rewritePrompt: (payload: {
    project_id: string;
    idea: string;
    dialogue?: string;
    duration_sec: number;
    aspect_ratio: string;
    mode: 'cut' | 'continue';
    overlap_frames: number;
    picture_roles: string[];
    picture_asset_ids: string[];
    audio_roles: string[];
    lora_names: string[];
  }) =>
    jsonFetch<{ sections: ShotSections; reference_key: string; compiled_prompt: string; source: string }>('/api/prompt/rewrite', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  renderShot: (projectId: string, shotId: string, numTakes: number) =>
    jsonFetch<Project>(`/api/projects/${projectId}/shots/${shotId}/render`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ num_takes: numTakes }),
    }),

  runYolo: (
    projectId: string,
    payload: {
      shots: Array<{
        title?: string;
        idea: string;
        duration_sec: number;
        lora_name: string;
        lora_names?: string[];
        lora_strength: number;
        picture_asset_ids: string[];
        audio_asset_ids: string[];
        video_asset_ids?: string[];
      }>;
      megapixels: number;
      aspect_ratio: string;
      generation_mode?: 'draft' | 'production' | 'quality';
      steps: number;
      overlap_frames: number;
      use_album_slice: boolean;
      auto_assemble: boolean;
    }
  ) =>
    jsonFetch<Project>(`/api/projects/${projectId}/yolo-run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  approveTake: (projectId: string, shotId: string, takeId: string) =>
    jsonFetch<Project>(`/api/projects/${projectId}/shots/${shotId}/approve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ take_id: takeId }),
    }),

  previewSeam: (
    projectId: string,
    shotId: string,
    seamTrimFrames: number,
    seamEndTrimFrames = 0,
    seamCrossfadeFrames = 0,
  ) =>
    jsonFetch<{
      preview_url: string;
      seam_trim_frames: number;
      seam_end_trim_frames: number;
      seam_crossfade_frames: number;
      effective_overlap: number;
    }>(
      `/api/projects/${projectId}/shots/${shotId}/seam-preview`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          seam_trim_frames: seamTrimFrames,
          seam_end_trim_frames: seamEndTrimFrames,
          seam_crossfade_frames: seamCrossfadeFrames,
        }),
      },
    ),

  stopAll: () =>
    jsonFetch<{ status: string; cancelled_takes: number; drained_jobs: number; projects_updated: number }>('/api/render/stop-all', {
      method: 'POST',
    }),

  assembleFeature: (projectId: string) =>
    jsonFetch<Project>(`/api/projects/${projectId}/assemble`, { method: 'POST' }),

  startAssemble: (projectId: string) =>
    jsonFetch<AssemblyProgress>(`/api/projects/${projectId}/assemble/start`, { method: 'POST' }),

  getAssembleStatus: (projectId: string) =>
    jsonFetch<AssemblyProgress>(`/api/projects/${projectId}/assemble/status`),

  assembleDownloadUrl: (projectId: string) =>
    `/api/projects/${projectId}/assemble/download`,

  startColorMatch: (
    projectId: string,
    payload: {
      segment_sec: number;
      mode: 'hero' | 'chain';
      hero_index: number;
      strength: number;
      source_type: 'assembled' | 'upload';
    },
  ) =>
    jsonFetch<ColorMatchStatus>(`/api/projects/${projectId}/color-match/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getColorMatchStatus: (projectId: string) =>
    jsonFetch<ColorMatchStatus>(`/api/projects/${projectId}/color-match/status`),

  uploadColorMatchSource: async (
    projectId: string,
    file: File,
    onProgress?: (p: UploadProgress) => void,
  ) =>
    chunkedUpload<{ status: string; filename: string; path: string }>(
      file,
      { target: 'color_match', project_id: projectId },
      onProgress,
    ),

  colorMatchDownloadUrl: (projectId: string) =>
    `/api/projects/${projectId}/color-match/download`,

  downloadLora: (source: string, commonName: string, mandatoryKeywords: string, defaultStrength = 1.0, filename?: string) =>
    jsonFetch<{ status: string; lora_name: string; common_name: string; mandatory_keywords: string; default_strength: number; source_kind: string; display_name: string }>('/api/loras/download', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source,
        filename: filename || null,
        common_name: commonName,
        mandatory_keywords: mandatoryKeywords,
        default_strength: defaultStrength,
      }),
    }),

  refreshLoras: () =>
    jsonFetch<{
      lora_catalog: Array<{ common_name: string; filename: string; mandatory_keywords: string; default_strength: number }>;
      lora_catalog_path: string;
      count: number;
    }>('/api/loras/refresh', { method: 'POST' }),

  updateLoraCatalog: (filename: string, commonName: string, mandatoryKeywords: string, defaultStrength = 1.0) =>
    jsonFetch<{ status: string; filename: string; common_name: string; mandatory_keywords: string; default_strength: number }>('/api/loras/catalog', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        filename,
        common_name: commonName,
        mandatory_keywords: mandatoryKeywords,
        default_strength: defaultStrength,
      }),
    }),
};
