import { AssemblyProgress, ColorMatchStatus, Project, Shot, ShotSections, SystemStatus } from './types';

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
  listProjects: () => jsonFetch<Project[]>('/api/projects'),
  createProject: (name: string) =>
    jsonFetch<Project>('/api/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    }),
  updateProjectSettings: (projectId: string, hfSyncRepo: string, hfSyncEnabled: boolean, projectPrompt = '') =>
    jsonFetch<Project>(`/api/projects/${projectId}/settings`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        hf_sync_repo: hfSyncRepo,
        hf_sync_enabled: hfSyncEnabled,
        project_prompt: projectPrompt,
      }),
    }),
  updateTakesPerRender: (projectId: string, takesPerRender: number) =>
    jsonFetch<Project>(`/api/projects/${projectId}/settings`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ takes_per_render: takesPerRender }),
    }),
  syncProjectHf: (projectId: string) =>
    jsonFetch<Project>(`/api/projects/${projectId}/sync-hf`, { method: 'POST' }),
  getProject: (id: string) => jsonFetch<Project>(`/api/projects/${id}`),
  shotAudioPreviewUrl: (projectId: string, shotId: string) =>
    `/api/projects/${projectId}/shots/${shotId}/audio-preview`,

  uploadAlbum: async (projectId: string, file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    return jsonFetch<Project>(`/api/projects/${projectId}/album`, { method: 'POST', body: fd });
  },

  autoSliceAlbum: (projectId: string, shotDurationSec: number, maxShots?: number) =>
    jsonFetch<Project>(`/api/projects/${projectId}/auto-slice`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ shot_duration_sec: shotDurationSec, max_shots: maxShots ?? null }),
    }),

  uploadAsset: async (projectId: string, kind: 'picture' | 'audio' | 'video', role: string, file: File) => {
    const fd = new FormData();
    fd.append('kind', kind);
    fd.append('role', role);
    fd.append('file', file);
    return jsonFetch<Project>(`/api/projects/${projectId}/assets/upload`, { method: 'POST', body: fd });
  },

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

  rewritePrompt: (payload: {
    project_id: string;
    idea: string;
    duration_sec: number;
    aspect_ratio: string;
    mode: 'cut' | 'continue';
    overlap_frames: number;
    picture_roles: string[];
    picture_asset_ids: string[];
    audio_roles: string[];
    lora_names: string[];
  }) =>
    jsonFetch<{ sections: ShotSections; compiled_prompt: string; source: string }>('/api/prompt/rewrite', {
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

  uploadColorMatchSource: async (projectId: string, file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    return jsonFetch<{ status: string; filename: string; path: string }>(
      `/api/projects/${projectId}/color-match/upload`,
      { method: 'POST', body: fd },
    );
  },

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
