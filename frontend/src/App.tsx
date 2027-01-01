import { CastBar, CastEditor, picturePlan } from './Cast';
import React, { useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Clapperboard,
  CloudUpload,
  Cpu,
  Download,
  Film,
  Image as ImageIcon,
  Info,
  Layers,
  Loader2,
  Music,
  Palette,
  Play,
  Plus,
  RotateCcw,
  Scissors,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Wand2,
  X,
  Zap,
} from 'lucide-react';
import { api } from './api';
import { AssemblyProgress, ColorMatchStatus, Project, Shot, StudioSettings, SystemStatus, YoloShotDraft } from './types';

function formatTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function shortBucketTarget(value: string): string {
  return value.trim().replace(/^hf:\/\/buckets\//i, '');
}

function stripWholePromptQuotes(value: string): string {
  let cleaned = value.trim();
  const pairs: Array<[string, string]> = [['"', '"'], ["'", "'"], ['“', '”'], ['‘', '’']];
  let changed = true;
  while (changed && cleaned.length >= 2) {
    changed = false;
    for (const [opening, closing] of pairs) {
      if (cleaned.startsWith(opening) && cleaned.endsWith(closing)) {
        cleaned = cleaned.slice(opening.length, -closing.length).trim();
        changed = true;
        break;
      }
    }
  }
  return cleaned;
}

function quotedDialoguePreview(value: string): string {
  return value
    .split(/\r?\n/)
    .map((line) => stripWholePromptQuotes(line))
    .filter(Boolean)
    .map((line) => `"${line}"`)
    .join('\n');
}

function formatElapsed(startedAt?: string, now = Date.now()): string {
  if (!startedAt) return '00:00';
  const elapsed = Math.max(0, Math.floor((now - Date.parse(startedAt)) / 1000));
  const minutes = Math.floor(elapsed / 60);
  const seconds = elapsed % 60;
  return `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
}

function formatDurationMs(durationMs?: number): string {
  if (!durationMs || durationMs <= 0) return '';
  const totalSec = Math.round(durationMs / 1000);
  const minutes = Math.floor(totalSec / 60);
  const seconds = totalSec % 60;
  return `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
}

function shotTotalDurationMs(shot: Shot, now = Date.now()): number {
  let total = 0;
  for (const take of shot.takes) {
    if (take.duration_ms && take.duration_ms > 0) {
      total += take.duration_ms;
    } else if (take.status === 'running' && take.started_at) {
      total += Math.max(0, now - Date.parse(take.started_at));
    }
  }
  return total;
}

function TakeVideoPlayer({
  videoUrl,
  thumbnailUrl,
  className,
}: {
  videoUrl: string;
  thumbnailUrl?: string;
  className: string;
}) {
  const [playing, setPlaying] = useState(false);

  if (playing || !thumbnailUrl) {
    return (
      <video
        controls
        autoPlay={playing}
        playsInline
        preload={playing ? 'auto' : 'none'}
        poster={thumbnailUrl}
        src={videoUrl}
        className={className}
      />
    );
  }

  return (
    <button
      type="button"
      onClick={() => setPlaying(true)}
      className={`group relative w-full overflow-hidden rounded bg-black ${className}`}
      title="Click to load and play video"
    >
      <img
        src={thumbnailUrl}
        alt="Take preview thumbnail"
        loading="lazy"
        className="w-full h-full object-cover"
      />
      <span className="absolute inset-0 flex items-center justify-center bg-black/30 group-hover:bg-black/45 transition">
        <span className="w-11 h-11 rounded-full bg-white/90 text-zinc-950 flex items-center justify-center shadow-lg">
          <Play className="w-5 h-5 fill-current ml-0.5" />
        </span>
      </span>
    </button>
  );
}

function refinedPromptForShot(shot: Shot): string {
  if (shot.raw_prompt.trim()) return shot.raw_prompt;
  const sections: Array<[string, string]> = [
    ['subject_definitions', shot.sections.subject_definitions],
    ['summary', shot.sections.summary],
    ['retention_analysis', shot.sections.retention_analysis],
    ['detailed_description', shot.sections.detailed_description],
    ['overall_soundscape', shot.sections.overall_soundscape],
    ['non_diegetic_music', shot.sections.non_diegetic_music],
  ];
  return sections.map(([name, value]) => `${name}:\n${value || 'N/A'}`).join('\n\n');
}

type GenerationMode = NonNullable<Shot['generation_mode']>;

function GenerationSelect({ value, onChange }: {
  value?: GenerationMode | null;
  onChange: (mode: GenerationMode) => void;
}) {
  return (
    <label className="block space-y-1 text-xs">
      <span className="text-zinc-400">Generation · V3 BF16</span>
      <select className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1"
        value={value ?? ''} onChange={e => onChange(e.target.value as GenerationMode)}>
        {!value && <option disabled value="">Saved settings</option>}
        <option value="draft">Draft · 4 steps</option>
        <option value="production">Production · 8 steps</option>
        <option value="quality">Quality · 20 steps</option>
      </select>
      <span className="block text-zinc-500">
        {!value ? 'Choosing a mode replaces the saved checkpoint and sampling settings.'
          : value === 'quality' ? 'Base model without acceleration' : 'Turbo Fusion · Euler'}
      </span>
    </label>
  );
}

export default function App() {
  const [workspaceTab, setWorkspaceTab] = useState<'shots' | 'tracks' | 'outputs' | 'color' | 'settings'>('shots');
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [projects, setProjects] = useState<Project[]>([]);
  const [project, setProject] = useState<Project | null>(null);
  const [studioSettings, setStudioSettings] = useState<StudioSettings | null>(null);
  const [activeShotId, setActiveShotId] = useState<string | null>(null);
  const [newProjName, setNewProjName] = useState('');
  const [ideaInput, setIdeaInput] = useState('');
  const [inspectedPrompt, setInspectedPrompt] = useState<{ takeId: string; prompt: string } | null>(null);
  const [rewriting, setRewriting] = useState(false);
  const [creativeEdit, setCreativeEdit] = useState<{
    projectId: string; shotId: string; original: string; suggestion: string;
  } | null>(null);
  const [expandingCreative, setExpandingCreative] = useState(false);
  const [saving, setSaving] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [assetRole, setAssetRole] = useState('');
  const [loraUrl, setLoraUrl] = useState('');
  const [loraCommonName, setLoraCommonName] = useState('');
  const [loraMandatoryKeywords, setLoraMandatoryKeywords] = useState('');
  const [loraDefaultStrength, setLoraDefaultStrength] = useState('1.0');
  const [loraImportStatus, setLoraImportStatus] = useState('');
  const [downloadingLora, setDownloadingLora] = useState(false);
  const [editingLoraFilename, setEditingLoraFilename] = useState('');
  const [editingLoraCommonName, setEditingLoraCommonName] = useState('');
  const [editingLoraPersistentPrompt, setEditingLoraPersistentPrompt] = useState('');
  const [editingLoraDefaultStrength, setEditingLoraDefaultStrength] = useState('1.0');
  const [savingLoraMetadata, setSavingLoraMetadata] = useState(false);
  const [selectedLoraToAdd, setSelectedLoraToAdd] = useState('');
  const [gpuHistory, setGpuHistory] = useState<number[]>([]);
  const [hfRepoInput, setHfRepoInput] = useState('');
  const [hfSyncEnabled, setHfSyncEnabled] = useState(false);
  const [projectPromptInput, setProjectPromptInput] = useState('');
  const [referenceScopeInput, setReferenceScopeInput] = useState<'shot' | 'project'>('shot');
  const [creativeModelInput, setCreativeModelInput] = useState<'standard' | 'abliterated'>('standard');
  const [switchingCreativeModel, setSwitchingCreativeModel] = useState(false);
  const [lockedSeedInput, setLockedSeedInput] = useState('');
  const [syncingHf, setSyncingHf] = useState(false);
  const [studioMode, setStudioMode] = useState<'normal' | 'yolo'>('normal');
  const [yoloShots, setYoloShots] = useState<YoloShotDraft[]>([
    {
      id: 'y-1',
      title: 'YOLO Shot 1',
      idea: '',
      duration_sec: 12,
      lora_name: '',
      lora_strength: 1.0,
      picture_asset_ids: [],
      audio_asset_ids: [],
    },
  ]);
  const [yoloMp, setYoloMp] = useState(0.6);
  const [yoloAspect, setYoloAspect] = useState('16:9 (Widescreen)');
  const [yoloMode, setYoloMode] = useState<GenerationMode>("production");
  const [yoloSteps, setYoloSteps] = useState(8);
  const [yoloOverlap, setYoloOverlap] = useState(39);
  const [yoloAlbumSlice, setYoloAlbumSlice] = useState(true);
  const [yoloAutoAssemble, setYoloAutoAssemble] = useState(true);
  const [yoloImportSummary, setYoloImportSummary] = useState('');
  const [stoppingAll, setStoppingAll] = useState(false);
  const [startingEngine, setStartingEngine] = useState<'h3' | 'upscaler' | 'prompt_rewriter' | 'creative_expander' | null>(null);
  const [assemblyProgress, setAssemblyProgress] = useState<AssemblyProgress | null>(null);
  const [cmStatus, setCmStatus] = useState<ColorMatchStatus | null>(null);
  const [cmSourceType, setCmSourceType] = useState<'assembled' | 'upload'>('assembled');
  const [cmUploadedName, setCmUploadedName] = useState('');
  const [uploadProgress, setUploadProgress] = useState<{
    label: string;
    percent: number;
    loadedMb: number;
    totalMb: number;
  } | null>(null);
  const [cmSegmentSec, setCmSegmentSec] = useState(12);
  const [cmMode, setCmMode] = useState<'hero' | 'chain'>('chain');
  const [cmHeroIndex, setCmHeroIndex] = useState(0);
  const [cmStrength, setCmStrength] = useState(0.85);
  const [seamPreviews, setSeamPreviews] = useState<Record<string, string>>({});
  const [seamBusyId, setSeamBusyId] = useState<string | null>(null);
  const [runningYolo, setRunningYolo] = useState(false);
  const [clockNow, setClockNow] = useState(Date.now());
  const projectRef = useRef<Project | null>(null);
  const dirtyShotIdsRef = useRef<Set<string>>(new Set());
  const autoSaveTimerRef = useRef<number | null>(null);

  const activeShot = project?.shots.find((s) => s.id === activeShotId) || project?.shots[0] || null;
  const activePictures = project && activeShot ? picturePlan(project, ideaInput, activeShot.picture_asset_ids) : null;
  const loraCommonNameForFile = (filename: string) =>
    status?.lora_catalog?.find((entry) => entry.filename === filename)?.common_name || filename;

  useEffect(() => {
    projectRef.current = project;
    if (project?.id) {
      try {
        window.localStorage.setItem('facade_last_project_id', project.id);
      } catch {
        // ignore storage errors
      }
    }
  }, [project]);

  useEffect(() => {
    if (activeShotId) {
      try {
        window.localStorage.setItem('facade_last_shot_id', activeShotId);
      } catch {
        // ignore storage errors
      }
    }
  }, [activeShotId]);

  useEffect(() => {
    setIdeaInput(stripWholePromptQuotes(activeShot?.user_prompt || activeShot?.yolo_original_prompt || ''));
  }, [activeShot?.id]);

  const refreshEpochRef = useRef(0);

  const refreshAll = async (selectedProjId?: string) => {
    const epoch = ++refreshEpochRef.current;
    try {
      const [st, list, studio] = await Promise.all([api.getStatus(), api.listProjects(), api.getStudioSettings()]);
      if (epoch !== refreshEpochRef.current) return;
      setStatus(st);
      setProjects(list);
      setStudioSettings(studio);
      setHfRepoInput(shortBucketTarget(studio.hf_sync_repo || ''));
      setHfSyncEnabled(Boolean(studio.hf_sync_enabled));
      setCreativeModelInput(studio.creative_model || 'standard');
      let savedProjId = '';
      let savedShotId = '';
      try {
        savedProjId = window.localStorage.getItem('facade_last_project_id') || '';
        savedShotId = window.localStorage.getItem('facade_last_shot_id') || '';
      } catch {
        // ignore storage errors
      }
      const listIds = new Set(list.map((item) => item.id));
      const currentId = projectRef.current?.id;
      const targetId =
        (selectedProjId && listIds.has(selectedProjId) ? selectedProjId : '') ||
        (currentId && listIds.has(currentId) ? currentId : '') ||
        (savedProjId && listIds.has(savedProjId) ? savedProjId : '') ||
        list[0]?.id;
      if (targetId) {
        const p = await api.getProject(targetId);
        if (epoch !== refreshEpochRef.current) return;
        setProject(p);
        setProjectPromptInput(p.project_prompt || '');
        setReferenceScopeInput(p.reference_scope || 'shot');
        setLockedSeedInput(p.locked_seed != null ? String(p.locked_seed) : '');
        if (!activeShotId || selectedProjId) {
          const restoredShot = !selectedProjId && savedShotId ? p.shots.find((s) => s.id === savedShotId) : undefined;
          setActiveShotId((restoredShot || p.shots[0])?.id || null);
        }
      }
      if (st.gpu) {
        setGpuHistory((prev) => [...prev.slice(-23), st.gpu!.gpu_util]);
      }
    } catch (e: any) {
      setErrorMsg(e.message);
    }
  };

  useEffect(() => {
    refreshAll();
    const timer = setInterval(async () => {
      try {
        const st = await api.getStatus();
        setStatus(st);
        if (st.gpu) {
          setGpuHistory((prev) => [...prev.slice(-23), st.gpu!.gpu_util]);
        }
        const currentProject = projectRef.current;
        const projectHasPendingWork = currentProject?.shots.some(
          (shot) => shot.status === 'rendering' || shot.takes.some((take) => take.status === 'queued' || take.status === 'running'),
        );
        if (currentProject?.id && (st.active_render.state === 'rendering' || st.queue_depth > 0 || projectHasPendingWork)) {
          const requestedId = currentProject.id;
          const serverProj = await api.getProject(requestedId);
          setProject((prev) => {
            // Never let a stale background poll flip the user back to a previously selected project.
            if (!prev || prev.id !== requestedId || prev.id !== serverProj.id) {
              return prev;
            }
            if (dirtyShotIdsRef.current.size === 0) {
              return serverProj;
            }
            const localById = new Map(prev.shots.map((s) => [s.id, s]));
            return {
              ...serverProj,
              shots: serverProj.shots.map((serverShot) => {
                if (!dirtyShotIdsRef.current.has(serverShot.id)) return serverShot;
                const localShot = localById.get(serverShot.id);
                if (!localShot) return serverShot;
                return {
                  ...localShot,
                  takes: serverShot.takes,
                  status: serverShot.status,
                  approved_take_id: serverShot.approved_take_id,
                };
              }),
            };
          });
        }
      } catch {
        // ignore transient poll errors
      }
    }, 3000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    const clock = window.setInterval(() => setClockNow(Date.now()), 1000);
    return () => window.clearInterval(clock);
  }, []);

  const handleCreateProject = async () => {
    if (!newProjName.trim()) return;
    await flushPendingShotSave();
    const p = await api.createProject(newProjName.trim());
    setNewProjName('');
    setProject(p);
    setActiveShotId(null);
    refreshAll(p.id);
  };

  const handleCreateScene = async () => {
    if (!project || !newProjName.trim()) return;
    await flushPendingShotSave();
    const rootId = project.parent_project_id || project.id;
    const p = await api.createProject(newProjName.trim(), rootId);
    setNewProjName('');
    setProject(p);
    setActiveShotId(null);
    refreshAll(p.id);
  };

  const handleUploadAlbum = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!project || !file) return;
    try {
      setErrorMsg(null);
      setUploadProgress({ label: file.name, percent: 0, loadedMb: 0, totalMb: +(file.size / 1048576).toFixed(1) });
      const p = await api.uploadAlbum(project.id, file, (prog) => {
        setUploadProgress({
          label: file.name,
          percent: prog.percent,
          loadedMb: +(prog.loaded / 1048576).toFixed(1),
          totalMb: +(prog.total / 1048576).toFixed(1),
        });
      });
      setProject(p);
    } catch (error: any) {
      setErrorMsg(`Album upload failed: ${error.message}`);
    } finally {
      setUploadProgress(null);
      e.target.value = '';
    }
  };

  const handleAutoSlice = async () => {
    if (!project) return;
    const p = await api.autoSliceAlbum(project.id, 12);
    setProject(p);
    if (p.shots.length > 0) setActiveShotId(p.shots[0].id);
  };

  const handleAddShot = async (mode: 'cut' | 'continue' = 'cut', parentShotId?: string, parentTakeId?: string) => {
    if (!project) return;
    const p = await api.createShot(project.id, {
      mode,
      duration_sec: 12,
      parent_shot_id: parentShotId,
      parent_take_id: parentTakeId,
      overlap_frames: 39,
    });
    setProject(p);
    const newest = p.shots[p.shots.length - 1];
    if (newest) setActiveShotId(newest.id);
  };

  const updateActiveShot = (patch: Partial<Shot>) => {
    if (!project || !activeShot) return;
    const targetProjId = project.id;
    const updatedShot = { ...activeShot, ...patch };
    dirtyShotIdsRef.current.add(updatedShot.id);
    setProject((prev) =>
      prev
        ? {
            ...prev,
            shots: prev.shots.map((s) => (s.id === updatedShot.id ? updatedShot : s)),
          }
        : prev
    );
    if (autoSaveTimerRef.current !== null) {
      window.clearTimeout(autoSaveTimerRef.current);
    }
    autoSaveTimerRef.current = window.setTimeout(async () => {
      try {
        await api.updateShot(targetProjId, updatedShot);
        dirtyShotIdsRef.current.delete(updatedShot.id);
      } catch {
        // leave marked dirty so poll won't clobber it
      }
    }, 500);
  };

  const flushPendingShotSave = async () => {
    if (autoSaveTimerRef.current !== null) {
      window.clearTimeout(autoSaveTimerRef.current);
      autoSaveTimerRef.current = null;
    }
    const curProj = projectRef.current;
    if (!curProj || dirtyShotIdsRef.current.size === 0) return;
    const dirtyIds = Array.from(dirtyShotIdsRef.current);
    for (const sid of dirtyIds) {
      const shot = curProj.shots.find((s) => s.id === sid);
      if (!shot) continue;
      try {
        await api.updateShot(curProj.id, shot);
        dirtyShotIdsRef.current.delete(sid);
      } catch {
        // leave dirty for next save
      }
    }
  };

  useEffect(() => {
    const onHide = () => {
      if (document.visibilityState === 'hidden') {
        void flushPendingShotSave();
      }
    };
    const onBeforeUnload = () => {
      void flushPendingShotSave();
    };
    document.addEventListener('visibilitychange', onHide);
    window.addEventListener('pagehide', onBeforeUnload);
    return () => {
      document.removeEventListener('visibilitychange', onHide);
      window.removeEventListener('pagehide', onBeforeUnload);
    };
  }, []);

  const saveActiveShot = async (shotToSave?: Shot) => {
    const targetShot = shotToSave || activeShot;
    if (!project || !targetShot) return;
    if (autoSaveTimerRef.current !== null) {
      window.clearTimeout(autoSaveTimerRef.current);
      autoSaveTimerRef.current = null;
    }
    setSaving(true);
    try {
      const p = await api.updateShot(project.id, targetShot);
      dirtyShotIdsRef.current.delete(targetShot.id);
      setProject(p);
    } finally {
      setSaving(false);
    }
  };

  const handleCreativeExpand = async () => {
    const promptIdea = (ideaInput || activeShot?.user_prompt || '').trim();
    if (!project || !activeShot || !promptIdea) {
      setErrorMsg('Enter a short shot idea before clicking Creative Expand.');
      return;
    }
    setCreativeEdit(null);
    setExpandingCreative(true);
    try {
      setErrorMsg(null);
      const assetMap = new Map(project.assets.map((a) => [a.id, a]));
      const picRoles = activeShot.picture_asset_ids.map((id) => assetMap.get(id)?.role || assetMap.get(id)?.name || 'Subject');
      const vidRoles = (activeShot.video_asset_ids || []).map((id) => assetMap.get(id)?.role || assetMap.get(id)?.name || 'Video ref');
      const audRoles = [
        ...(activeShot.use_album_slice && project.album_filename ? [`Album slice (${formatTime(activeShot.start_sec)}–${formatTime(activeShot.start_sec + activeShot.duration_sec)})`] : []),
        ...activeShot.audio_asset_ids.map((id) => assetMap.get(id)?.role || assetMap.get(id)?.name || 'Audio ref'),
      ];
      const res = await api.creativeExpandPrompt({
        project_id: project.id,
        shot_id: activeShot.id,
        idea: promptIdea,
        dialogue: activeShot.dialogue || '',
        duration_sec: activeShot.duration_sec,
        aspect_ratio: activeShot.aspect_ratio,
        mode: activeShot.mode,
        picture_roles: picRoles,
        video_roles: vidRoles,
        audio_roles: audRoles,
        lora_names: activeShot.loras.filter((l) => l.enabled).map((l) => loraCommonNameForFile(l.name)),
        max_tokens: 220,
      });
      const expandedPrompt = stripWholePromptQuotes(res.expanded_prompt);
      setCreativeEdit({
        projectId: project.id, shotId: activeShot.id, original: ideaInput, suggestion: expandedPrompt,
      });
    } catch (e: any) {
      setErrorMsg(`Creative expand failed: ${e.message}`);
    } finally {
      setExpandingCreative(false);
    }
  };

  const handleRewritePrompt = async () => {
    const promptIdea = (ideaInput || activeShot?.user_prompt || '').trim();
    if (!project || !activeShot || !promptIdea) {
      setErrorMsg('Enter a shot prompt before clicking Upscale with H3 Prompt AI.');
      return;
    }
    setRewriting(true);
    try {
      const assetMap = new Map(project.assets.map((a) => [a.id, a]));
      const picRoles = activeShot.picture_asset_ids.map((id) => assetMap.get(id)?.role || assetMap.get(id)?.name || 'Subject');
      const audRoles = [
        ...(activeShot.use_album_slice && project.album_filename ? [`Album slice (${formatTime(activeShot.start_sec)}–${formatTime(activeShot.start_sec + activeShot.duration_sec)})`] : []),
        ...activeShot.audio_asset_ids.map((id) => assetMap.get(id)?.role || assetMap.get(id)?.name || 'Audio ref'),
      ];
      const res = await api.rewritePrompt({
        project_id: project.id,
        idea: promptIdea,
        dialogue: activeShot.dialogue || '',
        duration_sec: activeShot.duration_sec,
        aspect_ratio: activeShot.aspect_ratio,
        mode: activeShot.mode,
        overlap_frames: activeShot.overlap_frames,
        picture_roles: picRoles,
        picture_asset_ids: activeShot.picture_asset_ids,
        audio_roles: audRoles,
        lora_names: activeShot.loras.filter((lora) => lora.enabled).map((lora) => lora.name),
      });
      const current = projectRef.current?.shots.find(s => s.id === activeShot.id);
      if (!current || current.user_prompt !== activeShot.user_prompt ||
          current.picture_asset_ids.join() !== activeShot.picture_asset_ids.join()) {
        setErrorMsg('Shot changed during rewriting. Run H3 Prompt AI again.');
        return;
      }
      const updated = {
        ...current,
        user_prompt: promptIdea,
        reference_key: res.reference_key,
        sections: res.sections,
        raw_prompt: res.compiled_prompt,
        prompt_rewrite_source: res.source === 'structured_template' ? 'structured_template' as const : 'llm' as const,
      };
      await saveActiveShot(updated);
    } catch (e: any) {
      setErrorMsg(`Prompt upscale failed: ${e.message}`);
    } finally {
      setRewriting(false);
    }
  };

  const handleRenderTakes = async () => {
    if (!project || !activeShot) return;
    try {
      await saveActiveShot();
      const p = await api.renderShot(project.id, activeShot.id, project.takes_per_render);
      setProject(p);
    } catch (e: any) { setErrorMsg(e.message); }
  };

  const handleRetryShot = async (shotId: string, numTakes: number) => {
    if (!project) return;
    try {
      const p = await api.renderShot(project.id, shotId, Math.max(1, numTakes));
      setProject(p);
    } catch (e: any) {
      setErrorMsg(e.message);
    }
  };

  const handleDismissTake = async (shotId: string, takeId: string) => {
    if (!project) return;
    try {
      const p = await api.deleteTake(project.id, shotId, takeId);
      setProject(p);
    } catch (e: any) {
      setErrorMsg(e.message);
    }
  };

  const handleTakesPerRenderChange = async (value: number) => {
    if (!project) return;
    const count = Math.max(1, Math.min(8, Math.round(value)));
    setProject({ ...project, takes_per_render: count });
    try {
      const updated = await api.updateTakesPerRender(project.id, count);
      setProject(updated);
    } catch (error: any) {
      setErrorMsg(error.message);
    }
  };

  const handleApproveAndAdvance = async (takeId: string, nextMode: 'cut' | 'continue', shot = activeShot) => {
    if (!project || !shot) return;
    const p1 = await api.approveTake(project.id, shot.id, takeId);
    const nextIdx = p1.shots.findIndex((s) => s.id === shot.id) + 1;
    if (nextIdx < p1.shots.length) {
      const nextShot = p1.shots[nextIdx];
      const updatedNext: Shot = {
        ...nextShot,
        mode: nextMode,
        parent_shot_id: nextMode === 'continue' ? shot.id : undefined,
        parent_take_id: nextMode === 'continue' ? takeId : undefined,
      };
      const p2 = await api.updateShot(p1.id, updatedNext);
      setProject(p2);
      setActiveShotId(updatedNext.id);
    } else {
      const p2 = await api.createShot(p1.id, {
        mode: nextMode,
        duration_sec: 12,
        parent_shot_id: nextMode === 'continue' ? shot.id : undefined,
        parent_take_id: nextMode === 'continue' ? takeId : undefined,
      });
      setProject(p2);
      setActiveShotId(p2.shots[p2.shots.length - 1].id);
    }
  };

  const handleUploadAsset = async (kind: 'picture' | 'audio' | 'video', e: React.ChangeEvent<HTMLInputElement>) => {
    if (!project || !e.target.files?.length) return;
    const files = Array.from(e.target.files);
    let updatedProject = project;
    try {
      setErrorMsg(null);
      for (const file of files) {
        setUploadProgress({ label: file.name, percent: 0, loadedMb: 0, totalMb: +(file.size / 1048576).toFixed(1) });
        updatedProject = await api.uploadAsset(
          project.id,
          kind,
          assetRole || file.name,
          file,
          (prog) => {
            setUploadProgress({
              label: file.name,
              percent: prog.percent,
              loadedMb: +(prog.loaded / 1048576).toFixed(1),
              totalMb: +(prog.total / 1048576).toFixed(1),
            });
          },
        );
        setProject(updatedProject);
      }
      setAssetRole('');
    } catch (error: any) {
      setErrorMsg(`Upload failed: ${error.message}`);
    } finally {
      setUploadProgress(null);
      e.target.value = '';
    }
  };

  const toggleAssetOnShot = async (kind: 'picture' | 'audio' | 'video', assetId: string) => {
    if (!project) return;
    try {
      await flushPendingShotSave();
      const persisted = await api.toggleReference(project.id, kind, assetId, activeShot?.id);
      setProject(persisted);
    } catch (error: any) {
      setErrorMsg(error.message);
    }
  };

  const assetMediaUrl = (filename: string) => {
    const id = project?.id || '';
    const rel =
      project?.parent_project_id && id.includes('--')
        ? `${project.parent_project_id}/scenes/${id.split('--').slice(1).join('--')}`
        : id;
    return `/media/projects/${rel}/assets/${encodeURIComponent(filename)}`;
  };

  const handleDownloadLora = async (attachToActiveShot = false) => {
    if (!loraUrl.trim() || !loraCommonName.trim()) return;
    if (!/^[A-Za-z0-9._-]+$/.test(loraCommonName.trim())) {
      setErrorMsg('LoRA common name can use letters, numbers, periods, underscores, and hyphens, but no spaces.');
      return;
    }
    setDownloadingLora(true);
    setLoraImportStatus('');
    try {
      const strengthVal = Math.max(0, Math.min(2, Number(loraDefaultStrength)));
      const defaultStrength = Number.isFinite(strengthVal) ? strengthVal : 1.0;
      const res = await api.downloadLora(
        loraUrl.trim(),
        loraCommonName.trim(),
        loraMandatoryKeywords.trim(),
        defaultStrength,
      );
      setLoraUrl('');
      setLoraCommonName('');
      setLoraMandatoryKeywords('');
      setLoraDefaultStrength('1.0');
      setLoraImportStatus(`Imported ${res.display_name || res.common_name} as ${res.common_name} (strength ${res.default_strength ?? defaultStrength}).`);
      if (attachToActiveShot && activeShot && res.lora_name) {
        const exists = activeShot.loras.some((l) => l.name === res.lora_name);
        if (!exists) {
          updateActiveShot({
            loras: [...activeShot.loras, { name: res.lora_name, strength: res.default_strength ?? defaultStrength, enabled: true }],
          });
        }
      }
      await refreshAll();
    } catch (e: any) {
      setErrorMsg(e.message);
    } finally {
      setDownloadingLora(false);
    }
  };

  const handleAttachExistingLora = (loraName: string) => {
    if (!activeShot || !loraName) return;
    if (activeShot.loras.some((l) => l.name === loraName)) return;
    const entry = (status?.lora_catalog || []).find((item) => item.filename === loraName);
    const defaultStrength = typeof entry?.default_strength === 'number' ? entry.default_strength : 1.0;
    updateActiveShot({
      loras: [...activeShot.loras, { name: loraName, strength: defaultStrength, enabled: true }],
    });
    setSelectedLoraToAdd('');
  };

  const beginEditingLora = (filename: string, commonName: string, persistentPrompt: string, defaultStrength = 1.0) => {
    setEditingLoraFilename(filename);
    setEditingLoraCommonName(commonName);
    setEditingLoraPersistentPrompt(persistentPrompt);
    setEditingLoraDefaultStrength(String(defaultStrength));
    setLoraImportStatus('');
  };

  const cancelEditingLora = () => {
    setEditingLoraFilename('');
    setEditingLoraCommonName('');
    setEditingLoraPersistentPrompt('');
    setEditingLoraDefaultStrength('1.0');
  };

  const handleSaveLoraMetadata = async () => {
    if (!editingLoraFilename || !editingLoraCommonName.trim()) return;
    if (!/^[A-Za-z0-9._-]+$/.test(editingLoraCommonName.trim())) {
      setErrorMsg('LoRA common name can use letters, numbers, periods, underscores, and hyphens, but no spaces.');
      return;
    }
    setSavingLoraMetadata(true);
    setLoraImportStatus('');
    try {
      const parsedStrength = Math.max(0, Math.min(2, Number(editingLoraDefaultStrength)));
      const strength = Number.isFinite(parsedStrength) ? parsedStrength : 1.0;
      const updated = await api.updateLoraCatalog(
        editingLoraFilename,
        editingLoraCommonName.trim(),
        editingLoraPersistentPrompt.trim(),
        strength,
      );
      cancelEditingLora();
      setLoraImportStatus(`Updated ${updated.common_name} (default strength ${updated.default_strength ?? strength}).`);
      await refreshAll();
    } catch (e: any) {
      setErrorMsg(e.message);
    } finally {
      setSavingLoraMetadata(false);
    }
  };

  const parseLockedSeedInput = (): number | null => {
    const trimmed = lockedSeedInput.trim();
    if (!trimmed) return null;
    const n = Math.floor(Number(trimmed));
    if (!Number.isFinite(n) || n < 1) return null;
    return Math.min(2147483647, n);
  };

  const handleSaveHfSettings = async () => {
    const studio = await api.updateStudioSettings(hfRepoInput, hfSyncEnabled);
    setStudioSettings(studio);
    if (project) {
      const seedVal = parseLockedSeedInput();
      const p = await api.updateProjectSettings(project.id, '', false, projectPromptInput, seedVal, referenceScopeInput);
      setProject(p);
      setLockedSeedInput(p.locked_seed != null ? String(p.locked_seed) : '');
      setReferenceScopeInput(p.reference_scope || 'shot');
    }
  };

  const handleSyncHfNow = async () => {
    setSyncingHf(true);
    try {
      await api.updateStudioSettings(hfRepoInput, hfSyncEnabled);
      const studio = await api.syncStudioHfBoth();
      setStudioSettings(studio);
      await refreshAll(project?.id);
    } catch (e: any) {
      setErrorMsg(e.message);
    } finally {
      setSyncingHf(false);
    }
  };

  const handlePullHfNow = async () => {
    setSyncingHf(true);
    try {
      await api.updateStudioSettings(hfRepoInput, hfSyncEnabled);
      const studio = await api.pullStudioHf();
      setStudioSettings(studio);
      await refreshAll(project?.id);
    } catch (e: any) {
      setErrorMsg(e.message);
    } finally {
      setSyncingHf(false);
    }
  };

  useEffect(() => {
    if (!project?.id || assemblyProgress?.state !== 'running') return;
    const targetId = project.id;
    const id = window.setInterval(async () => {
      try {
        const prog = await api.getAssembleStatus(targetId);
        setAssemblyProgress(prog);
        if (prog.state === 'completed') {
          const p = await api.getProject(targetId);
          setProject(p);
        }
      } catch {
        // ignore transient poll errors
      }
    }, 1000);
    return () => window.clearInterval(id);
  }, [project?.id, assemblyProgress?.state]);

  useEffect(() => {
    if (!project?.id) return;
    api.getColorMatchStatus(project.id).then(setCmStatus).catch(() => {});
  }, [project?.id]);

  useEffect(() => {
    if (!project?.id || cmStatus?.state !== 'running') return;
    const targetId = project.id;
    const id = window.setInterval(async () => {
      try {
        const st = await api.getColorMatchStatus(targetId);
        setCmStatus(st);
      } catch {
        // ignore transient poll errors
      }
    }, 1000);
    return () => window.clearInterval(id);
  }, [project?.id, cmStatus?.state]);

  const handleUploadColorMatchVideo = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!project || !file) return;
    try {
      setErrorMsg(null);
      setUploadProgress({ label: file.name, percent: 0, loadedMb: 0, totalMb: +(file.size / 1048576).toFixed(1) });
      const res = await api.uploadColorMatchSource(project.id, file, (prog) => {
        setUploadProgress({
          label: file.name,
          percent: prog.percent,
          loadedMb: +(prog.loaded / 1048576).toFixed(1),
          totalMb: +(prog.total / 1048576).toFixed(1),
        });
      });
      setCmUploadedName(res.filename);
      setCmSourceType('upload');
    } catch (err: any) {
      setErrorMsg(`Video upload failed: ${err.message}`);
    } finally {
      setUploadProgress(null);
      e.target.value = '';
    }
  };

  const handleStartColorMatch = async () => {
    if (!project) return;
    try {
      const st = await api.startColorMatch(project.id, {
        segment_sec: cmSegmentSec,
        mode: cmMode,
        hero_index: cmHeroIndex,
        strength: cmStrength,
        source_type: cmSourceType,
      });
      setCmStatus(st);
    } catch (err: any) {
      setErrorMsg(`Color match failed: ${err.message}`);
    }
  };

  const handlePreviewSeam = async (
    shot: Shot,
    nextTrim: number,
    nextEndTrim = shot.seam_end_trim_frames || 0,
    nextCrossfade = shot.seam_crossfade_frames || 0,
  ) => {
    if (!project) return;
    const clampedTrim = Math.max(-60, Math.min(60, Math.round(nextTrim)));
    const clampedEnd = Math.max(-60, Math.min(60, Math.round(nextEndTrim)));
    const clampedXf = Math.max(0, Math.min(48, Math.round(nextCrossfade)));
    setSeamBusyId(shot.id);
    setProject((prev) =>
      prev
        ? {
            ...prev,
            shots: prev.shots.map((s) =>
              s.id === shot.id
                ? {
                    ...s,
                    seam_trim_frames: clampedTrim,
                    seam_end_trim_frames: clampedEnd,
                    seam_crossfade_frames: clampedXf,
                  }
                : s,
            ),
          }
        : prev,
    );
    try {
      const res = await api.previewSeam(project.id, shot.id, clampedTrim, clampedEnd, clampedXf);
      setSeamPreviews((prev) => ({ ...prev, [shot.id]: res.preview_url }));
    } catch (e: any) {
      setErrorMsg(`Seam preview failed: ${e.message}`);
    } finally {
      setSeamBusyId(null);
    }
  };

  const handleAssemble = async () => {
    if (!project) return;
    try {
      const prog = await api.startAssemble(project.id);
      setAssemblyProgress(prog);
    } catch (e: any) {
      setErrorMsg(`Export failed: ${e.message}`);
    }
  };

  const addYoloShots = (count = 1) => {
    setYoloShots((prev) => {
      const next = [...prev];
      for (let i = 0; i < count; i++) {
        const n = next.length + 1;
        next.push({
          id: `y-${Date.now()}-${i}-${Math.random().toString(36).slice(2, 6)}`,
          title: `YOLO Shot ${n}`,
          idea: '',
          duration_sec: 12,
          lora_name: next[next.length - 1]?.lora_name || '',
          lora_strength: next[next.length - 1]?.lora_strength ?? 1.0,
          picture_asset_ids: [...(next[next.length - 1]?.picture_asset_ids || [])],
          audio_asset_ids: [],
        });
      }
      return next;
    });
  };

  const handleImportYoloShotList = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const lines = text
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter((line) => line.length > 0);
    if (lines.length === 0) {
      e.target.value = '';
      return;
    }
    const catalog = status?.lora_catalog || [];
    const looseKey = (v: string) => v.toLowerCase().replace(/[-_.]+/g, '');
    let matchedCount = 0;
    const unmatched: string[] = [];
    const imported: YoloShotDraft[] = lines.map((line, i) => {
      const separatorAt = line.lastIndexOf('/////');
      const prompt = separatorAt >= 0 ? line.slice(0, separatorAt).trim() : line;
      const rawSuffix = separatorAt >= 0 ? line.slice(separatorAt + 5).trim() : '';
      const matchedFilenames: string[] = [];
      const seen = new Set<string>();
      if (rawSuffix) {
        for (const token of rawSuffix.split(',')) {
          const cleaned = token.trim().replace(/^["'`;.]+|["'`;.]+$/g, '');
          const commonName = cleaned.toLowerCase();
          if (!commonName) continue;
          const exact = catalog.find((item) => item.common_name.toLowerCase() === commonName);
          const loose = !exact ? catalog.find((item) => looseKey(item.common_name) === looseKey(commonName)) : undefined;
          const entry = exact || loose;
          if (entry) {
            if (!seen.has(entry.filename.toLowerCase())) {
              seen.add(entry.filename.toLowerCase());
              matchedFilenames.push(entry.filename);
              matchedCount += 1;
            }
          } else if (!unmatched.includes(cleaned)) {
            unmatched.push(cleaned);
          }
        }
      }
      return {
        id: `y-${Date.now()}-${i}-${Math.random().toString(36).slice(2, 6)}`,
        title: `YOLO Shot ${i + 1}`,
        idea: prompt,
        duration_sec: 12,
        lora_name: matchedFilenames[0] || '',
        lora_names: matchedFilenames,
        lora_strength: 1.0,
        picture_asset_ids: [],
        audio_asset_ids: [],
      };
    });
    setYoloShots((prev) => {
      const replaceStarter = prev.length === 1 && !prev[0].idea.trim();
      const base = replaceStarter ? [] : prev;
      return [
        ...base,
        ...imported.map((item, idx) => ({ ...item, title: `YOLO Shot ${base.length + idx + 1}` })),
      ];
    });
    setYoloImportSummary(
      `Imported ${imported.length} shot(s) · ${matchedCount} LoRA tag(s) matched` +
      (unmatched.length > 0 ? ` · skipped unknown: ${unmatched.join(', ')}` : '')
    );
    e.target.value = '';
  };

  const updateYoloShot = (id: string, patch: Partial<YoloShotDraft>) => {
    setYoloShots((prev) => prev.map((s) => (s.id === id ? { ...s, ...patch } : s)));
  };

  const toggleYoloCharacter = (shotId: string, assetId: string) => {
    setYoloShots((prev) =>
      prev.map((s) => {
        if (s.id !== shotId) return s;
        const exists = s.picture_asset_ids.includes(assetId);
        return {
          ...s,
          picture_asset_ids: exists
            ? s.picture_asset_ids.filter((x) => x !== assetId)
            : [...s.picture_asset_ids, assetId],
        };
      })
    );
  };

  const toggleYoloLora = (shotId: string, filename: string) => {
    setYoloShots((prev) =>
      prev.map((s) => {
        if (s.id !== shotId) return s;
        const current = s.lora_names && s.lora_names.length > 0
          ? s.lora_names
          : (s.lora_name ? [s.lora_name] : []);
        const next = current.includes(filename)
          ? current.filter((x) => x !== filename)
          : [...current, filename];
        return {
          ...s,
          lora_names: next,
          lora_name: next[0] || '',
        };
      })
    );
  };

  const handleRunYolo = async () => {
    if (!project) return;
    const valid = yoloShots.filter((s) => s.idea.trim().length > 0);
    if (valid.length === 0) {
      setErrorMsg('Enter a prompt for at least one YOLO shot before hitting Go.');
      return;
    }
    for (const shot of valid) {
      const plan = picturePlan(project, shot.idea.split('/////')[0], shot.picture_asset_ids);
      if (plan.error) { setErrorMsg(plan.error); return; }
    }
    setRunningYolo(true);
    try {
      const p = await api.runYolo(project.id, {
        shots: valid.map((s) => {
          const loraList = s.lora_names && s.lora_names.length > 0
            ? s.lora_names
            : (s.lora_name ? [s.lora_name] : []);
          return {
            title: s.title,
            idea: s.idea,
            duration_sec: s.duration_sec,
            lora_name: loraList[0] || '',
            lora_names: loraList,
            lora_strength: s.lora_strength,
            picture_asset_ids: s.picture_asset_ids,
            audio_asset_ids: s.audio_asset_ids,
          };
        }),
        megapixels: yoloMp,
        aspect_ratio: yoloAspect,
        generation_mode: status?.gb10_modes ? yoloMode : undefined,
        steps: yoloSteps,
        overlap_frames: yoloOverlap,
        use_album_slice: yoloAlbumSlice,
        auto_assemble: yoloAutoAssemble,
      });
      setProject(p);
    } catch (e: any) {
      setErrorMsg(e.message);
    } finally {
      setRunningYolo(false);
    }
  };

  const handleStopAll = async () => {
    setStoppingAll(true);
    try {
      const res = await api.stopAll();
      await refreshAll(project?.id);
      setErrorMsg(`Stopped all renders (cancelled ${res.cancelled_takes} take(s), cleared ${res.drained_jobs} queued job(s)).`);
    } catch (e: any) {
      setErrorMsg(`Stop All failed: ${e.message}`);
    } finally {
      setStoppingAll(false);
    }
  };

  const handleEngineClick = async (
    engine: 'h3' | 'upscaler' | 'prompt_rewriter' | 'creative_expander',
    online: boolean,
  ) => {
    setStartingEngine(engine);
    try {
      setErrorMsg(null);
      if (!online) await api.startEngine(engine);
      setStatus(await api.getStatus());
    } catch (e: any) {
      setErrorMsg(`Could not start ${engine.replace(/_/g, ' ')}: ${e.message}`);
      try { setStatus(await api.getStatus()); } catch { /* preserve the start error */ }
    } finally {
      setStartingEngine(null);
    }
  };

  const handleJumpToRunningJob = async () => {
    const projectId = status?.active_render.project_id;
    const shotId = status?.active_render.shot_id;
    if (!projectId || !shotId) return;
    try {
      if (project?.id !== projectId) {
        const runningProject = await api.getProject(projectId);
        setProject(runningProject);
        setProjectPromptInput(runningProject.project_prompt || '');
      }
      setActiveShotId(shotId);
      setWorkspaceTab('outputs');
    } catch (e: any) {
      setErrorMsg(e.message);
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-zinc-950 text-zinc-100">
      {/* Top Bar */}
      <header className="h-14 border-b border-zinc-800 px-4 flex items-center justify-between bg-zinc-900/70 backdrop-blur">
        <div className="flex items-center gap-3">
          <Clapperboard className="w-5 h-5 text-sky-400" />
          <span className="font-semibold tracking-tight">Facade Studios</span>
          <span className="text-xs px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
            {(status?.gpus?.length || 0) > 1
              ? `${status!.gpus!.length}× ${status!.gpus![0].name}`
              : (status?.gpu?.name || 'CUDA Studio')}
          </span>
          <select
            className="bg-zinc-900 border border-zinc-700 rounded px-2.5 py-1 text-sm max-w-xs"
            value={project?.id || ''}
            onChange={(e) => {
              void flushPendingShotSave();
              refreshAll(e.target.value);
            }}
          >
            <option value="" disabled>Select film project…</option>
            {projects
              .filter((p) => !p.parent_project_id)
              .map((root) => (
                <React.Fragment key={root.id}>
                  <option value={root.id}>{root.name}</option>
                  {projects
                    .filter((s) => s.parent_project_id === root.id)
                    .map((scene) => (
                      <option key={scene.id} value={scene.id}>
                        {'   ↳ '}{scene.scene_name || scene.name}
                      </option>
                    ))}
                </React.Fragment>
              ))}
          </select>
          <div className="flex items-center gap-1">
            <input
              className="bg-zinc-900 border border-zinc-700 rounded px-2 py-1 text-sm w-40"
              placeholder="New project or scene…"
              value={newProjName}
              onChange={(e) => setNewProjName(e.target.value)}
            />
            <button
              onClick={handleCreateProject}
              className="px-2.5 py-1 rounded bg-sky-600 hover:bg-sky-500 text-xs font-medium flex items-center gap-1"
              title="Create a new top-level project"
            >
              <Plus className="w-3.5 h-3.5" /> Project
            </button>
            {project && (
              <button
                onClick={handleCreateScene}
                className="px-2.5 py-1 rounded bg-violet-600/80 hover:bg-violet-500 text-xs font-medium flex items-center gap-1"
                title="Create a scene subfolder inside the current project (inherits bucket & settings)"
              >
                <Plus className="w-3.5 h-3.5" /> Scene
              </button>
            )}
          </div>
        </div>

        <div className="flex items-center gap-3 text-xs">
          {status?.active_render.state === 'rendering' && (
            <button
              onClick={handleJumpToRunningJob}
              className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-amber-500/15 hover:bg-amber-500/25 text-amber-300 border border-amber-500/30 cursor-pointer"
              title="Jump to the shot currently rendering"
            >
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              Rendering {status.active_render.take_id} (Queue: {status.queue_depth})
            </button>
          )}
          <button
            onClick={handleStopAll}
            disabled={stoppingAll}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded font-bold border transition ${
              status?.active_render.state === 'rendering' || (status?.queue_depth ?? 0) > 0
                ? 'bg-rose-600 hover:bg-rose-500 text-white border-rose-400 shadow-lg shadow-rose-600/30'
                : 'bg-rose-950/50 hover:bg-rose-900/60 text-rose-300 border-rose-800/70'
            }`}
            title="Interrupt the active render, clear the queue, and cancel all queued/running takes"
          >
            <Square className="w-3 h-3 fill-current" />
            {stoppingAll ? 'Stopping…' : 'STOP ALL'}
          </button>
          {([
            ['h3', 'H3', status?.engines?.h3?.online ?? status?.comfy.online ?? false, status?.engines?.h3?.error || status?.comfy.error],
            ['upscaler', 'Upscaler', status?.engines?.upscaler?.online ?? false, status?.engines?.upscaler?.error],
            ['prompt_rewriter', 'Prompt AI', status?.engines?.prompt_rewriter?.online ?? false, status?.engines?.prompt_rewriter?.error],
            ['creative_expander', 'Creative', status?.engines?.creative_expander?.online ?? false, status?.engines?.creative_expander?.error],
          ] as const).map(([engine, label, online, detail]) => (
            <button
              key={engine}
              type="button"
              onClick={() => handleEngineClick(engine, online)}
              disabled={startingEngine !== null}
              title={online ? `${label} is online. Click to refresh.` : `${detail || `${label} is offline.`} Click to start it.`}
              className={`px-2.5 py-1 rounded border transition disabled:opacity-60 ${
                online
                  ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300 hover:bg-emerald-500/20'
                  : 'bg-rose-500/10 border-rose-500/30 text-rose-300 hover:bg-rose-500/20'
              }`}
            >
              {startingEngine === engine && <Loader2 className="mr-1 inline h-3 w-3 animate-spin" />}
              {label}: {startingEngine === engine ? 'Startingâ€¦' : online ? 'Online' : 'Offline â€” Start'}
            </button>
          ))}
          {project && (
            <button
              onClick={handleAssemble}
              disabled={assemblyProgress?.state === 'running'}
              className="px-3 py-1.5 rounded bg-indigo-600 hover:bg-indigo-500 disabled:opacity-60 font-medium flex items-center gap-1.5"
            >
              {assemblyProgress?.state === 'running' ? (
                <><Loader2 className="w-3.5 h-3.5 animate-spin" /> Exporting {assemblyProgress.percent}%</>
              ) : (
                <><Film className="w-3.5 h-3.5" /> Assemble Feature</>
              )}
            </button>
          )}
          <button
            onClick={() => setStudioMode((m) => (m === 'normal' ? 'yolo' : 'normal'))}
            className={`px-4 py-1.5 rounded-lg font-bold tracking-wide flex items-center gap-1.5 border transition ${
              studioMode === 'yolo'
                ? 'bg-amber-500 text-zinc-950 border-amber-300 shadow-lg shadow-amber-500/25 hover:bg-amber-400'
                : 'bg-zinc-800 text-zinc-200 border-zinc-600 hover:bg-zinc-700'
            }`}
            title="Switch between Normal multi-take audition mode and overnight continuous YOLO mode"
          >
            <Zap className="w-4 h-4" />
            {studioMode === 'yolo' ? 'YOLO MODE: ON' : 'Normal Mode → YOLO'}
          </button>
        </div>
      </header>

      {errorMsg && (
        <div className="bg-rose-950/70 border-b border-rose-800 px-4 py-2 text-xs text-rose-200 flex justify-between">
          <span>{errorMsg}</span>
          <button onClick={() => setErrorMsg(null)} className="underline">Dismiss</button>
        </div>
      )}

      {project && assemblyProgress && assemblyProgress.state !== 'idle' && (
        <div className={`border-b px-4 py-2 text-xs flex flex-wrap items-center justify-between gap-3 ${
          assemblyProgress.state === 'completed'
            ? 'bg-emerald-950/60 border-emerald-700/60 text-emerald-200'
            : assemblyProgress.state === 'failed'
              ? 'bg-rose-950/60 border-rose-800 text-rose-200'
              : 'bg-indigo-950/60 border-indigo-700/60 text-indigo-100'
        }`}>
          <div className="flex items-center gap-3 flex-1 min-w-[240px]">
            {assemblyProgress.state === 'running' && <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />}
            {assemblyProgress.state === 'completed' && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />}
            <span className="font-semibold tabular-nums">{assemblyProgress.percent}%</span>
            <span className="truncate">{assemblyProgress.step}</span>
            <div className="flex-1 max-w-xs h-1.5 rounded bg-black/40 overflow-hidden">
              <div
                className={`h-full transition-all ${assemblyProgress.state === 'completed' ? 'bg-emerald-400' : assemblyProgress.state === 'failed' ? 'bg-rose-500' : 'bg-indigo-400'}`}
                style={{ width: `${Math.max(0, Math.min(100, assemblyProgress.percent))}%` }}
              />
            </div>
          </div>
          <div className="flex items-center gap-2">
            {assemblyProgress.state === 'completed' && (
              <>
                <button
                  onClick={() => setWorkspaceTab('outputs')}
                  className="px-2.5 py-1 rounded bg-emerald-600/30 hover:bg-emerald-600/45 border border-emerald-500/50 text-emerald-100 font-medium"
                >
                  View in Outputs
                </button>
                <a
                  href={api.assembleDownloadUrl(project.id)}
                  className="px-2.5 py-1 rounded bg-sky-600 hover:bg-sky-500 text-white font-medium inline-flex items-center gap-1"
                >
                  <Download className="w-3.5 h-3.5" /> Download MP4
                </a>
              </>
            )}
            {assemblyProgress.state !== 'running' && (
              <button onClick={() => setAssemblyProgress(null)} className="underline opacity-80 hover:opacity-100">
                Dismiss
              </button>
            )}
          </div>
        </div>
      )}

      <nav className="border-b border-zinc-800 bg-zinc-900/45 px-4 py-2 flex items-center gap-2">
        {([
          ['shots', 'Shot Studio', Clapperboard],
          ['tracks', 'Track Splitting', Music],
          ['outputs', 'Outputs & Queue', Film],
          ['color', 'Color Match', Palette],
          ['settings', 'Settings', Sparkles],
        ] as const).map(([tab, label, Icon]) => (
          <button
            key={tab}
            onClick={() => {
              void flushPendingShotSave();
              setWorkspaceTab(tab);
            }}
            className={`px-3.5 py-1.5 rounded-md border text-xs font-semibold flex items-center gap-1.5 transition ${
              workspaceTab === tab
                ? 'bg-sky-600/20 border-sky-500/60 text-sky-200'
                : 'bg-zinc-900 border-zinc-800 text-zinc-400 hover:text-zinc-200 hover:border-zinc-700'
            }`}
          >
            <Icon className="w-3.5 h-3.5" /> {label}
            {tab === 'outputs' && status && status.queue_depth > 0 && (
              <span className="rounded-full bg-amber-500 px-1.5 py-0.5 text-[10px] font-bold text-zinc-950">
                {status.queue_depth}
              </span>
            )}
          </button>
        ))}
      </nav>

      {/* Main 3-Column Studio */}
      {!project ? (
        <div className="flex-1 flex items-center justify-center text-zinc-400 text-sm p-6">
          {workspaceTab !== 'settings' ? (
            <span>Create or select a film project in the top bar to begin.</span>
          ) : (
            <div className="w-full max-w-xl rounded-xl border border-zinc-800 bg-zinc-900/70 p-5 space-y-4">
              <div>
                <h2 className="text-base font-semibold text-zinc-100">Restore an Empty Studio</h2>
                <p className="mt-1 text-xs leading-5 text-zinc-500">No placeholder project is required. Enter the Studio bucket and Facade will restore every project and file it contains.</p>
              </div>
              <div className="flex overflow-hidden rounded border border-zinc-800 bg-zinc-950 focus-within:border-emerald-500">
                <span className="flex items-center border-r border-zinc-800 bg-zinc-900 px-2 text-[11px] text-zinc-500">hf://buckets/</span>
                <input className="min-w-0 flex-1 bg-transparent px-3 py-2 text-xs outline-none" placeholder="username/bucket" value={hfRepoInput} onChange={(e) => setHfRepoInput(shortBucketTarget(e.target.value))} />
              </div>
              <button onClick={handlePullHfNow} disabled={syncingHf || !hfRepoInput.trim()} className="w-full py-2.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-medium disabled:opacity-40">
                {syncingHf ? 'Restoring Studio…' : 'Restore All Projects from Bucket'}
              </button>
              <div className="border-t border-zinc-800 pt-4 space-y-2">
                <div className="text-xs font-semibold text-zinc-300">Creative Expander Model</div>
                <select
                  disabled={switchingCreativeModel}
                  className="w-full bg-zinc-950 border border-zinc-800 focus:border-violet-500 rounded px-3 py-2 text-xs disabled:opacity-50"
                  value={creativeModelInput}
                  onChange={async (e) => {
                    const mode = e.target.value as 'standard' | 'abliterated';
                    setCreativeModelInput(mode);
                    setSwitchingCreativeModel(true);
                    try {
                      const res = await api.setStudioCreativeModel(mode);
                      setStudioSettings(res.settings);
                    } catch (err: any) {
                      setErrorMsg(`Failed to switch creative model: ${err.message}`);
                      setCreativeModelInput(studioSettings?.creative_model || 'standard');
                    } finally {
                      setSwitchingCreativeModel(false);
                    }
                  }}
                >
                  <option value="standard">Gemma 3 4B (Standard — Default)</option>
                  <option value="abliterated">Gemma 3 4B Abliterated</option>
                </select>
              </div>
            </div>
          )}
        </div>
      ) : (
        <>
        {workspaceTab === 'shots' && (
        <div className="flex-1 grid grid-cols-12 overflow-hidden">
          {/* Left Rail: Shot Timeline */}
          <aside className="col-span-3 border-r border-zinc-800 flex flex-col bg-zinc-900/30 overflow-hidden">
            <div className="p-3 border-b border-zinc-800 flex items-center justify-between gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-zinc-400">Shot Timeline</span>
              <button
                onClick={() => handleAddShot('cut')}
                className="py-1.5 px-2.5 rounded bg-sky-600/20 hover:bg-sky-600/30 text-sky-300 border border-sky-500/30 text-xs flex items-center gap-1"
              >
                <Plus className="w-3.5 h-3.5" /> Shot
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-2 space-y-1.5">
              {project.shots.map((s) => (
                <button
                  key={s.id}
                  onClick={() => setActiveShotId(s.id)}
                  className={`w-full text-left p-2.5 rounded border transition ${
                    activeShot?.id === s.id
                      ? 'bg-sky-950/50 border-sky-500/60'
                      : 'bg-zinc-900/60 border-zinc-800 hover:border-zinc-700'
                  }`}
                >
                  <div className="flex items-center justify-between text-xs font-medium">
                    <span>#{s.index} {s.title}</span>
                    <span className={`px-1.5 py-0.5 rounded text-[10px] uppercase ${
                      s.mode === 'continue' ? 'bg-amber-500/20 text-amber-300' : 'bg-zinc-800 text-zinc-400'
                    }`}>
                      {s.mode}
                    </span>
                  </div>
                  <div className="flex items-center justify-between mt-1 text-[11px] text-zinc-400">
                    <span>{formatTime(s.start_sec)} → {formatTime(s.start_sec + s.duration_sec)} ({s.duration_sec}s)</span>
                    <span className="flex items-center gap-1.5">
                      <span className={
                        s.status === 'approved' ? 'text-emerald-400' :
                        s.status === 'rendering' ? 'text-amber-400' :
                        s.status === 'ready' ? 'text-sky-400' :
                        s.status === 'failed' ? 'text-rose-400' : 'text-zinc-500'
                      }>
                        {s.status}
                      </span>
                      {s.status === 'failed' && (
                        <span
                          role="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            handleRetryShot(s.id, project.takes_per_render || 1);
                          }}
                          className="px-1.5 py-0.5 rounded bg-rose-500/20 hover:bg-rose-500/35 text-rose-200 border border-rose-500/40 text-[10px] inline-flex items-center gap-1 cursor-pointer"
                          title="Retry this failed shot"
                        >
                          <RotateCcw className="w-2.5 h-2.5" /> Retry
                        </span>
                      )}
                    </span>
                  </div>
                </button>
              ))}
            </div>

            <div className="p-3 border-t border-zinc-800 space-y-1.5">
              <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                Render Batch
              </div>
              <label className="flex items-center justify-between gap-3 text-xs text-zinc-300">
                <span>Takes per render</span>
                <select
                  className="w-20 bg-zinc-950 border border-zinc-700 rounded px-2 py-1 text-right"
                  value={project.takes_per_render}
                  onChange={(e) => handleTakesPerRenderChange(Number(e.target.value))}
                >
                  {[1, 2, 3, 4, 5, 6, 7, 8].map((count) => (
                    <option key={count} value={count}>{count}</option>
                  ))}
                </select>
              </label>
              <div className="text-[10px] text-zinc-500">Saved for this project.</div>
            </div>
          </aside>

          {/* Center: Prompt Studio + Take Audition Grid (or YOLO Overnight Batch) */}
          <main className="col-span-6 flex flex-col overflow-y-auto p-4 space-y-4">
            {studioMode === 'yolo' ? (
              <div className="space-y-4">
                <div className="p-4 rounded-xl bg-amber-950/25 border border-amber-500/40 space-y-3">
                  <div className="flex items-center justify-between gap-3">
                    <div>
                      <div className="text-sm font-bold text-amber-300 flex items-center gap-2">
                        <Zap className="w-4 h-4" /> YOLO Continuous Overnight Mode
                      </div>
                      <p className="text-xs text-zinc-400 mt-0.5">
                        Queue unlimited shots. Each prompt is auto-enhanced, rendered as 1 take, and seamlessly overlapped into the next shot automatically.
                      </p>
                    </div>
                    <button
                      onClick={handleRunYolo}
                      disabled={runningYolo}
                      className="px-5 py-2.5 rounded-lg bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-zinc-950 font-bold text-xs flex items-center gap-1.5 shadow-lg shadow-amber-500/20"
                    >
                      <Play className="w-4 h-4" /> {runningYolo ? 'Queueing…' : `GO (${yoloShots.filter((s) => s.idea.trim()).length} Shots)`}
                    </button>
                  </div>

                  <div className="grid grid-cols-4 gap-2 text-xs pt-2 border-t border-amber-500/20">
                    <label className="space-y-1">
                      <span className="text-zinc-400">Quality (MP)</span>
                      <select className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1" value={yoloMp} onChange={(e) => setYoloMp(Number(e.target.value))}>
                        <option value={0.5}>0.5 MP (Fast)</option>
                        <option value={0.6}>0.6 MP (Balanced)</option>
                        <option value={1.0}>1.0 MP (HD)</option>
                        <option value={1.5}>1.5 MP (High)</option>
                      </select>
                    </label>
                    <label className="space-y-1">
                      <span className="text-zinc-400">Aspect Ratio</span>
                      <select className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1" value={yoloAspect} onChange={(e) => setYoloAspect(e.target.value)}>
                        <option value="16:9 (Widescreen)">16:9</option>
                        <option value="9:16 (Portrait Widescreen)">9:16</option>
                        <option value="21:9 (Ultrawide)">21:9</option>
                        <option value="1:1 (Square)">1:1</option>
                      </select>
                    </label>
                    <label className="space-y-1">
                      <span className="text-zinc-400">Overlap Frames</span>
                      <select className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1" value={yoloOverlap} onChange={(e) => setYoloOverlap(Number(e.target.value))}>
                        <option value={22}>22 frames</option>
                        <option value={39}>39 frames</option>
                        <option value={56}>56 frames</option>
                      </select>
                    </label>
                    {status?.gb10_modes ? (
                      <GenerationSelect value={yoloMode} onChange={setYoloMode} />
                    ) : (
                      <label className="space-y-1">
                        <span className="text-zinc-400">Steps</span>
                        <input type="number" min={4} max={20} className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1" value={yoloSteps} onChange={(e) => setYoloSteps(Number(e.target.value))} />
                      </label>
                    )}
                  </div>
                  <div className="flex items-center gap-4 text-xs text-zinc-300">
                    <label className="flex items-center gap-1.5">
                      <input type="checkbox" checked={yoloAlbumSlice} onChange={(e) => setYoloAlbumSlice(e.target.checked)} />
                      Lock Album Slice per Shot
                    </label>
                    <label className="flex items-center gap-1.5">
                      <input type="checkbox" checked={yoloAutoAssemble} onChange={(e) => setYoloAutoAssemble(e.target.checked)} />
                      Auto-Assemble Master Video When Done
                    </label>
                  </div>
                </div>

                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                    YOLO Shot Queue ({yoloShots.length})
                  </span>
                  <div className="flex gap-2">
                    <label className="cursor-pointer px-3 py-1.5 rounded bg-amber-500/15 hover:bg-amber-500/25 text-amber-200 border border-amber-500/30 text-xs flex items-center gap-1">
                      <Upload className="w-3.5 h-3.5" /> Import Shot List (.txt)
                      <input type="file" accept=".txt,text/plain" className="hidden" onChange={handleImportYoloShotList} />
                    </label>
                    <button onClick={() => addYoloShots(1)} className="px-3 py-1.5 rounded bg-zinc-800 hover:bg-zinc-700 text-xs flex items-center gap-1">
                      <Plus className="w-3.5 h-3.5" /> Add Shot
                    </button>
                    <button onClick={() => addYoloShots(5)} className="px-3 py-1.5 rounded bg-zinc-800 hover:bg-zinc-700 text-xs flex items-center gap-1">
                      <Plus className="w-3.5 h-3.5" /> Add 5 Shots
                    </button>
                  </div>
                </div>
                <p className="text-[11px] text-zinc-500">
                  One prompt per line. Add <span className="font-mono text-amber-300">/////LoraA,LoraB</span> (comma-separated) to attach multiple cataloged LoRAs; unknown names are skipped.
                </p>
                {yoloImportSummary && (
                  <div className="text-[11px] px-2.5 py-1.5 rounded bg-zinc-900 border border-amber-500/30 text-amber-200 flex items-center justify-between gap-2">
                    <span>{yoloImportSummary}</span>
                    <button onClick={() => setYoloImportSummary('')} className="text-zinc-400 hover:text-zinc-200 underline">Dismiss</button>
                  </div>
                )}

                <div className="space-y-3">
                  {yoloShots.map((ys, idx) => (
                    <div key={ys.id} className="p-3 rounded-lg bg-zinc-900 border border-zinc-800 space-y-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-bold text-amber-300">#{idx + 1}</span>
                        <input
                          className="flex-1 bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-xs font-medium"
                          value={ys.title}
                          onChange={(e) => updateYoloShot(ys.id, { title: e.target.value })}
                        />
                        <label className="flex items-center gap-1 text-xs text-zinc-400">
                          <span>Sec</span>
                          <input
                            type="number" min={2} max={15} step={0.5}
                            className="w-16 bg-zinc-950 border border-zinc-800 rounded px-1.5 py-1 text-xs text-zinc-100"
                            value={ys.duration_sec}
                            onChange={(e) => updateYoloShot(ys.id, { duration_sec: Number(e.target.value) })}
                          />
                        </label>
                        {yoloShots.length > 1 && (
                          <button
                            onClick={() => setYoloShots((prev) => prev.filter((x) => x.id !== ys.id))}
                            className="text-zinc-500 hover:text-rose-400 p-1"
                            title="Remove shot"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        )}
                      </div>

                      <CastBar project={project} url={assetMediaUrl} manual={ys.picture_asset_ids}
                        text={ys.idea} target={'idea-' + ys.id} change={idea => updateYoloShot(ys.id, { idea })} />
                      <textarea id={'idea-' + ys.id}
                        rows={4}
                        className="w-full resize-y bg-zinc-950 border border-zinc-800 rounded p-2 text-xs leading-5"
                        placeholder={`Shot ${idx + 1} prompt idea/////LoraA,LoraB`}
                        value={ys.idea}
                        onChange={(e) => updateYoloShot(ys.id, { idea: e.target.value })}
                      />

                      <div className="grid grid-cols-2 gap-2 text-xs">
                        <div className="space-y-1.5">
                          <div className="flex flex-wrap items-center gap-1 bg-zinc-950 border border-zinc-800 rounded px-2 py-1 min-h-[28px]">
                            <span className="text-[10px] text-zinc-500 mr-1">LoRAs:</span>
                            {(status?.lora_catalog || []).map((entry) => {
                              const activeList = ys.lora_names && ys.lora_names.length > 0
                                ? ys.lora_names
                                : (ys.lora_name ? [ys.lora_name] : []);
                              const selected = activeList.includes(entry.filename);
                              return (
                                <button
                                  key={entry.filename}
                                  type="button"
                                  onClick={() => toggleYoloLora(ys.id, entry.filename)}
                                  className={`px-1.5 py-0.5 rounded text-[10px] border ${
                                    selected
                                      ? 'bg-amber-500/25 border-amber-400 text-amber-200'
                                      : 'bg-zinc-900 border-zinc-700 text-zinc-400 hover:border-zinc-500'
                                  }`}
                                  title={entry.mandatory_keywords ? `Keywords: ${entry.mandatory_keywords}` : entry.filename}
                                >
                                  {entry.common_name}
                                </button>
                              );
                            })}
                            {(status?.lora_catalog || []).length === 0 && (
                              <span className="text-[10px] text-zinc-600">No cataloged LoRAs</span>
                            )}
                          </div>
                          <div className="flex items-center gap-1.5 text-[11px] text-zinc-400">
                            <span>Strength</span>
                            <input
                              type="number" min={0} max={2} step={0.05}
                              className="w-16 bg-zinc-950 border border-zinc-800 rounded px-1.5 py-0.5 text-xs text-right text-zinc-100"
                              value={ys.lora_strength}
                              onChange={(e) => updateYoloShot(ys.id, { lora_strength: Number(e.target.value) })}
                              title="LoRA strength applied to selected LoRAs"
                            />
                          </div>
                        </div>

                        <div className="flex flex-wrap items-center gap-1 bg-zinc-950 border border-zinc-800 rounded px-2 py-1 min-h-[28px]">
                          <span className="text-[10px] text-zinc-500 mr-1">Chars:</span>
                          {project.assets.filter((a) => a.kind === 'picture').map((asset) => {
                            const selected = ys.picture_asset_ids.includes(asset.id);
                            return (
                              <button
                                key={asset.id}
                                type="button"
                                disabled={!selected && picturePlan(project, ys.idea, [...ys.picture_asset_ids, asset.id]).ids.length > 9}
                                onClick={() => toggleYoloCharacter(ys.id, asset.id)}
                                className={`px-1.5 py-0.5 rounded text-[10px] border ${
                                  selected
                                    ? 'bg-sky-500/25 border-sky-400 text-sky-200'
                                    : 'bg-zinc-900 border-zinc-700 text-zinc-400 hover:border-zinc-500'
                                }`}
                              >
                                {asset.role === '__facade_cast__' ? asset.name : asset.role || asset.name}
                              </button>
                            );
                          })}
                          {project.assets.every((a) => a.kind !== 'picture') && (
                            <span className="text-[10px] text-zinc-600">Upload characters in Reference Library →</span>
                          )}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            ) : !activeShot ? (
              <div className="text-sm text-zinc-400">Add a shot or auto-slice the album to begin.</div>
            ) : (
              <>
                {/* Shot Controls */}
                <div className="p-3 rounded-lg bg-zinc-900 border border-zinc-800 space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <input
                      className="bg-zinc-950 border border-zinc-800 rounded px-2.5 py-1 text-sm font-medium flex-1"
                      value={activeShot.title}
                      onChange={(e) => updateActiveShot({ title: e.target.value })}
                    />
                    <button
                      onClick={() => saveActiveShot()}
                      className="px-3 py-1 rounded bg-zinc-800 hover:bg-zinc-700 text-xs"
                    >
                      {saving ? 'Saving…' : 'Save Shot'}
                    </button>
                    <label className="flex items-center gap-2 rounded border border-sky-500/50 bg-sky-950/40 px-2.5 py-1 text-xs font-semibold text-sky-100">
                      <span>Takes</span>
                      <select
                        aria-label="Number of takes to render"
                        className="rounded border border-sky-500/50 bg-zinc-950 px-2 py-0.5 text-sm font-bold text-white"
                        value={project.takes_per_render}
                        onChange={(e) => handleTakesPerRenderChange(Number(e.target.value))}
                      >
                        {[1, 2, 3, 4, 5, 6, 7, 8].map((count) => (
                          <option key={count} value={count}>{count}</option>
                        ))}
                      </select>
                    </label>
                    <button
                      disabled={!!activePictures?.error || rewriting} onClick={handleRenderTakes}
                      className="px-3.5 py-1.5 rounded bg-sky-600 hover:bg-sky-500 text-xs font-semibold flex items-center gap-1.5"
                    >
                      <Play className="w-3.5 h-3.5" /> {activeShot.takes.length > 0 ? `Render +${project.takes_per_render} More ${project.takes_per_render === 1 ? 'Take' : 'Takes'}` : `Render ${project.takes_per_render} ${project.takes_per_render === 1 ? 'Take' : 'Takes'}`}
                    </button>
                  </div>

                  {status?.gb10_modes && (
                    <GenerationSelect value={activeShot.generation_mode}
                      onChange={generation_mode => updateActiveShot({ generation_mode })} />
                  )}

                  <div className="grid grid-cols-4 gap-2 text-xs">
                    <label className="space-y-1">
                      <span className="text-zinc-400">Mode</span>
                      <select
                        className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1"
                        value={activeShot.mode}
                        onChange={(e) => updateActiveShot({ mode: e.target.value as 'cut' | 'continue' })}
                      >
                        <option value="cut">Hard Cut (Fresh)</option>
                        <option value="continue">Seamless Continue</option>
                      </select>
                    </label>
                    <label className="space-y-1">
                      <span className="text-zinc-400">Duration (s, max 15)</span>
                      <input
                        type="number" min={2} max={15} step={0.5}
                        className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1"
                        value={activeShot.duration_sec}
                        onChange={(e) => updateActiveShot({ duration_sec: Number(e.target.value) })}
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-zinc-400">Quality (MP)</span>
                      <select
                        className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1"
                        value={activeShot.megapixels}
                        onChange={(e) => updateActiveShot({ megapixels: Number(e.target.value) })}
                      >
                        <option value={0.5}>0.5 MP (Fast Draft)</option>
                        <option value={0.6}>0.6 MP (Balanced)</option>
                        <option value={1.0}>1.0 MP (HD)</option>
                        <option value={1.5}>1.5 MP (High)</option>
                      </select>
                    </label>
                    <label className="space-y-1">
                      <span className="text-zinc-400">Overlap Frames</span>
                      <select
                        className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1"
                        value={activeShot.overlap_frames}
                        onChange={(e) => updateActiveShot({ overlap_frames: Number(e.target.value) })}
                      >
                        <option value={22}>22 frames (~0.9s)</option>
                        <option value={39}>39 frames (~1.6s)</option>
                        <option value={56}>56 frames (~2.3s)</option>
                      </select>
                    </label>
                  </div>

                  <div className="grid grid-cols-[1.4fr_1fr_1fr] gap-2 rounded border border-violet-500/25 bg-violet-950/15 p-2 text-xs">
                    <label className="flex items-center gap-2 text-violet-100">
                      <input
                        type="checkbox"
                        checked={activeShot.use_latent_upscale ?? true}
                        onChange={(e) => updateActiveShot({ use_latent_upscale: e.target.checked })}
                      />
                      <span>
                        <span className="block font-semibold">Official GPU latent upscaler</span>
                        <span className="block text-[10px] font-normal text-zinc-400">T8 learned H3 model, before VAE decode</span>
                      </span>
                    </label>
                    <label className="space-y-1">
                      <span className="text-zinc-400">Upscale target</span>
                      <select
                        className="w-full rounded border border-zinc-800 bg-zinc-950 px-2 py-1"
                        value={activeShot.latent_upscale_megapixels ?? 1.5}
                        disabled={!(activeShot.use_latent_upscale ?? true)}
                        onChange={(e) => updateActiveShot({ latent_upscale_megapixels: Number(e.target.value) })}
                      >
                        <option value={1.0}>1.0 MP</option>
                        <option value={1.5}>1.5 MP</option>
                        <option value={2.0}>2.0 MP</option>
                        <option value={3.0}>3.0 MP</option>
                      </select>
                    </label>
                    <label className="space-y-1">
                      <span className="text-zinc-400">Sharpness tier</span>
                      <select
                        className="w-full rounded border border-zinc-800 bg-zinc-950 px-2 py-1"
                        value={activeShot.latent_upscale_sharpness ?? 1}
                        disabled={!(activeShot.use_latent_upscale ?? true)}
                        onChange={(e) => updateActiveShot({ latent_upscale_sharpness: Number(e.target.value) })}
                      >
                        {[1, 2, 3, 4, 5, 6].map((tier) => <option key={tier} value={tier}>Tier {tier}</option>)}
                      </select>
                    </label>
                  </div>

                  {project.album_url && activeShot.use_album_slice && (
                    <div className="rounded border border-zinc-800 bg-zinc-950/60 p-2 space-y-1.5">
                      <div className="flex items-center justify-between text-[11px] text-zinc-400">
                        <span className="flex items-center gap-1.5">
                          <Music className="w-3.5 h-3.5 text-sky-400" /> Shot Audio
                        </span>
                        <span>
                          {formatTime(activeShot.start_sec)} → {formatTime(activeShot.start_sec + activeShot.duration_sec)} · {activeShot.duration_sec.toFixed(2)}s
                        </span>
                      </div>
                      <audio
                        key={`${activeShot.id}-${activeShot.start_sec}-${activeShot.duration_sec}`}
                        controls
                        preload="metadata"
                        src={api.shotAudioPreviewUrl(project.id, activeShot.id)}
                        className="w-full h-9"
                      />
                    </div>
                  )}

                  {/* Per-Shot LoRA Stack */}
                  <div className="pt-2 border-t border-zinc-800/80 space-y-2">
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="text-zinc-400 font-medium flex items-center gap-1">
                        <Layers className="w-3.5 h-3.5 text-sky-400" /> Shot LoRAs
                      </span>
                      <div className="flex items-center gap-1.5 flex-1 max-w-md">
                        <select
                          className="flex-1 bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-xs"
                          value={selectedLoraToAdd}
                          onChange={(e) => handleAttachExistingLora(e.target.value)}
                        >
                          <option value="">+ Add installed LoRA to this shot…</option>
                          {(status?.lora_catalog || []).map((entry) => (
                            <option key={entry.filename} value={entry.filename}>{entry.common_name}</option>
                          ))}
                        </select>
                      </div>
                    </div>
                    {activeShot.loras.length > 0 && (
                      <div className="space-y-1.5">
                        {activeShot.loras.map((lora, lIdx) => (
                          <div key={lora.name} className="flex items-center gap-2 bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-xs">
                            <input
                              type="checkbox"
                              checked={lora.enabled}
                              onChange={(e) => {
                                const next = [...activeShot.loras];
                                next[lIdx] = { ...lora, enabled: e.target.checked };
                                updateActiveShot({ loras: next });
                              }}
                            />
                            <span className="truncate flex-1 font-mono text-[11px]" title={lora.name}>{loraCommonNameForFile(lora.name)}</span>
                            <input
                              type="number" min={0} max={2} step={0.05}
                              className="w-16 bg-zinc-900 border border-zinc-700 rounded px-1.5 py-0.5 text-right"
                              value={lora.strength}
                              onChange={(e) => {
                                const next = [...activeShot.loras];
                                next[lIdx] = { ...lora, strength: Number(e.target.value) };
                                updateActiveShot({ loras: next });
                              }}
                            />
                            <button
                              onClick={() => updateActiveShot({ loras: activeShot.loras.filter((_, i) => i !== lIdx) })}
                              className="text-zinc-500 hover:text-rose-400"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>

                {/* Structured H3 Prompt Studio */}
                <div className="p-3 rounded-lg bg-zinc-900 border border-zinc-800 space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
                      <Sparkles className="w-3.5 h-3.5 text-sky-400" /> H3 Structured Prompt Studio
                    </span>
                    <label className="text-xs flex items-center gap-1.5 text-zinc-300">
                      <input
                        type="checkbox"
                        checked={activeShot.use_album_slice}
                        onChange={(e) => updateActiveShot({ use_album_slice: e.target.checked })}
                      />
                      Lock Album Slice ({formatTime(activeShot.start_sec)}–{formatTime(activeShot.start_sec + activeShot.duration_sec)})
                    </label>
                  </div>

                  <CastBar project={project} url={assetMediaUrl} manual={activeShot.picture_asset_ids}
                    text={ideaInput} target="shot-idea" change={value => {
                      setIdeaInput(value);
                      updateActiveShot({ user_prompt: value });
                    }} />
                  <div className="flex items-stretch gap-2">
                    <label className="flex flex-1 flex-col gap-1 text-xs">
                      <span className="text-zinc-400">Scene description</span>
                    <textarea id="shot-idea"
                      rows={7}
                      className="flex-1 resize-y bg-zinc-950 border border-zinc-800 rounded px-3 py-2 text-sm leading-6"
                      placeholder="Describe your shot idea in plain words (e.g. 'Protagonist walks into neon diner, camera orbits…')"
                      value={ideaInput}
                      onChange={(e) => {
                        setIdeaInput(e.target.value);
                        updateActiveShot({ user_prompt: e.target.value });
                      }}
                    />
                    </label>
                    <div className="flex flex-col gap-2 shrink-0">
                      <button
                        onClick={handleCreativeExpand}
                        disabled={expandingCreative || rewriting}
                        className="px-3 py-1.5 rounded bg-emerald-600/85 hover:bg-emerald-500 disabled:opacity-40 text-xs font-medium flex items-center justify-center gap-1.5"
                        title="Preview a light edit that keeps your reference tags and shot direction"
                      >
                        <Sparkles className="w-3.5 h-3.5" /> {expandingCreative ? 'Expanding…' : 'Creative Expand'}
                      </button>
                      <button
                        onClick={handleRewritePrompt}
                        disabled={rewriting || expandingCreative || !!activePictures?.error}
                        className="px-3 py-1.5 rounded bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-xs font-medium flex items-center justify-center gap-1.5"
                        title="Formats the shot prompt into H3's structured Ref2VA sections"
                      >
                        <Wand2 className="w-3.5 h-3.5" /> {rewriting ? 'Upscaling prompt…' : 'Upscale with H3 Prompt AI'}
                      </button>
                    </div>
                  </div>

                  {creativeEdit && creativeEdit.projectId === project.id &&
                    creativeEdit.shotId === activeShot.id && creativeEdit.original === ideaInput && (
                    <div className="rounded border border-emerald-800 bg-zinc-950 p-3 text-sm" aria-live="polite">
                      <div className="text-xs font-medium text-emerald-300">Suggested edit</div>
                      <p className="my-2 whitespace-pre-wrap">{creativeEdit.suggestion}</p>
                      <div className="flex gap-3 text-xs">
                        <button className="rounded bg-emerald-700 px-3 py-1.5 hover:bg-emerald-600"
                          onClick={() => {
                            setIdeaInput(creativeEdit.suggestion);
                            updateActiveShot({ user_prompt: creativeEdit.suggestion });
                            setCreativeEdit(null);
                          }}>Use edit</button>
                        <button className="text-zinc-300 hover:text-white"
                          onClick={() => setCreativeEdit(null)}>Keep original</button>
                      </div>
                    </div>
                  )}

                  <label className="block space-y-1 text-xs">
                    <span className="flex items-center justify-between gap-2 text-zinc-400">
                      <span>Dialogue <span className="text-zinc-600">(optional, one spoken line per line)</span></span>
                      <span className="text-[10px] text-sky-300">Quotation marks are added automatically</span>
                    </span>
                    <textarea
                      rows={4}
                      className="w-full resize-y rounded border border-sky-500/25 bg-zinc-950 px-3 py-2 text-sm leading-6"
                      placeholder={'I get off at the next station.\nThen I will see you there.'}
                      value={activeShot.dialogue || ''}
                      onChange={(e) => updateActiveShot({ dialogue: e.target.value })}
                    />
                    {!!activeShot.dialogue?.trim() && (
                      <pre className="whitespace-pre-wrap rounded border border-zinc-800 bg-black/25 px-2.5 py-2 font-mono text-[11px] leading-5 text-zinc-300">
                        {quotedDialoguePreview(activeShot.dialogue)}
                      </pre>
                    )}
                  </label>

                  <label className="block space-y-1 text-xs">
                    <span className="flex items-center gap-2 text-zinc-400">
                      <span>Refined H3 prompt</span>
                      {activeShot.prompt_rewrite_source === 'llm' && (
                        <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 text-[10px] text-emerald-300">LLM rewrite</span>
                      )}
                      {activeShot.prompt_rewrite_source === 'structured_template' && (
                        <span className="rounded border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 text-[10px] text-amber-300">Template fallback</span>
                      )}
                    </span>
                    <textarea
                      rows={15}
                      className="w-full resize-y bg-zinc-950 border border-zinc-800 rounded p-3 font-mono text-[11px] leading-5"
                      placeholder="The prompt upscaler's complete production prompt appears here as one editable document."
                      value={refinedPromptForShot(activeShot)}
                      onChange={(e) => updateActiveShot({ raw_prompt: e.target.value })}
                    />
                  </label>
                </div>

                {/* Candidate Takes (inline below prompt editor) */}
                {activeShot && activeShot.takes.length > 0 && (
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-zinc-400">
                    <span>Candidate Takes ({activeShot.takes.length})</span>
                    {shotTotalDurationMs(activeShot, clockNow) > 0 && (
                      <span className="font-mono normal-case text-zinc-300">
                        Total: {formatDurationMs(shotTotalDurationMs(activeShot, clockNow))}
                      </span>
                    )}
                  </div>
                  <div className="grid grid-cols-2 gap-3">
                    {activeShot.takes.map((take, idx) => (
                      <div
                        key={take.id}
                        className={`relative p-2.5 rounded-lg border bg-zinc-900 space-y-2 ${
                          activeShot.approved_take_id === take.id ? 'border-emerald-500' : 'border-zinc-800'
                        }`}
                      >
                        {take.generation_prompt && (
                          <button
                            type="button"
                            onClick={() => setInspectedPrompt({ takeId: take.id, prompt: take.generation_prompt! })}
                            className="absolute right-1.5 top-1.5 z-10 rounded border border-sky-500/35 bg-zinc-950/90 p-1 text-sky-300 hover:bg-sky-500/15 hover:text-sky-200"
                            title="Show the exact prompt sent to H3 for this take"
                            aria-label={`Show generation prompt for take ${idx + 1}`}
                          >
                            <Info className="h-3.5 w-3.5" />
                          </button>
                        )}
                        <div className="grid grid-cols-3 items-center gap-2 pr-6 text-xs">
                          <span className="truncate font-medium" title={`seed ${take.seed}`}>Take {idx + 1} (seed {take.seed})</span>
                          <span className={`text-center font-mono text-sm font-semibold tabular-nums ${take.status === 'running' ? 'text-amber-300' : 'text-zinc-300'}`}>
                            {take.status === 'running' ? formatElapsed(take.started_at, clockNow) : formatDurationMs(take.duration_ms)}
                          </span>
                          <span className="flex items-center justify-end gap-1.5 text-zinc-400">
                            <span className={take.status === 'failed' ? 'text-rose-400' : ''}>
                              {take.status}
                            </span>
                            {take.status === 'failed' && (
                              <>
                                <button
                                  onClick={() => handleRetryShot(activeShot.id, 1)}
                                  className="px-1.5 py-0.5 rounded bg-rose-500/20 hover:bg-rose-500/35 text-rose-200 border border-rose-500/40 text-[10px] inline-flex items-center gap-1"
                                >
                                  <RotateCcw className="w-2.5 h-2.5" /> Retry
                                </button>
                                <button
                                  onClick={() => handleDismissTake(activeShot.id, take.id)}
                                  className="p-0.5 rounded bg-zinc-800 hover:bg-zinc-700 text-zinc-300 hover:text-white border border-zinc-700"
                                  title="Dismiss failed take"
                                  aria-label="Dismiss failed take"
                                >
                                  <X className="w-3 h-3" />
                                </button>
                              </>
                            )}
                          </span>
                        </div>
                        {take.video_url ? (
                          <TakeVideoPlayer
                            videoUrl={api.takePreviewUrl(project.id, activeShot.id, take.id)}
                            thumbnailUrl={take.last_frame_url}
                            className="w-full rounded bg-black max-h-52 h-40"
                          />
                        ) : (
                          <div className={`h-36 rounded bg-zinc-950 p-2.5 text-xs ${take.error ? 'overflow-auto break-words text-left text-rose-300' : 'flex items-center justify-center text-zinc-500'}`}>
                            {take.error ? `Error: ${take.error}` : take.status}
                          </div>
                        )}
                        {take.status === 'completed' && (
                          <div className="flex gap-1.5">
                            <button
                              onClick={() => handleApproveAndAdvance(take.id, 'continue')}
                              className="flex-1 py-1 rounded bg-amber-600/20 hover:bg-amber-600/30 border border-amber-500/40 text-amber-200 text-xs flex items-center justify-center gap-1"
                            >
                              <CheckCircle2 className="w-3.5 h-3.5" /> Approve & Continue
                            </button>
                            <button
                              onClick={() => handleApproveAndAdvance(take.id, 'cut')}
                              className="flex-1 py-1 rounded bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/40 text-emerald-200 text-xs flex items-center justify-center gap-1"
                            >
                              <CheckCircle2 className="w-3.5 h-3.5" /> Approve & Cut
                            </button>
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
                )}
              </>
            )}
          </main>

          {/* Right Rail: Reference Library & LoRAs */}
          <aside className="col-span-3 border-l border-zinc-800 bg-zinc-900/30 p-3 space-y-4 overflow-y-auto">
            <div className="space-y-2">
              <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
                <ImageIcon className="w-3.5 h-3.5 text-sky-400" /> Reference Library
              </div>
              <p className="text-[11px] leading-4 text-zinc-500">
                Upload once. Click only the references used by this shot.
              </p>
              <input
                className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-xs"
                placeholder="Optional role label (e.g. Protagonist)"
                value={assetRole}
                onChange={(e) => setAssetRole(e.target.value)}
              />
              <div className="grid grid-cols-3 gap-1.5">
                <label className="cursor-pointer text-[11px] text-center py-1.5 rounded bg-zinc-800 hover:bg-zinc-700">
                  + Picture
                  <input type="file" accept="image/*,.png,.jpg,.jpeg,.webp,.gif,.heic,.heif" multiple className="sr-only" onChange={(e) => handleUploadAsset('picture', e)} />
                </label>
                <label className="cursor-pointer text-[11px] text-center py-1.5 rounded bg-zinc-800 hover:bg-zinc-700">
                  + Video
                  <input type="file" accept="video/*,.mp4,.mov,.m4v,.webm,.mkv" className="sr-only" onChange={(e) => handleUploadAsset('video', e)} />
                </label>
                <label className="cursor-pointer text-[11px] text-center py-1.5 rounded bg-zinc-800 hover:bg-zinc-700">
                  + Audio
                  <input type="file" accept="audio/*,.mp3,.wav,.flac,.m4a,.aac,.ogg,.opus" className="sr-only" onChange={(e) => handleUploadAsset('audio', e)} />
                </label>
              </div>
              <div className="flex items-center justify-between text-[11px] text-zinc-500">
                <span>Images</span>
                <span>{activePictures?.ids.length || 0} selected for this shot</span>
              </div>
              <div className="grid grid-cols-2 gap-2 max-h-80 overflow-y-auto pr-1">
                {project.assets.filter((asset) => asset.kind === 'picture').map((asset) => {
                  const selectedIndex = activePictures?.ids.indexOf(asset.id) ?? -1;
                  const attached = selectedIndex >= 0;
                  return (
                    <button
                      key={asset.id}
                      disabled={attached ? !activeShot?.picture_asset_ids.includes(asset.id) : (activePictures?.ids.length ?? 0) >= 9}
                      title={attached && !activeShot?.picture_asset_ids.includes(asset.id) ? 'Remove the tag in the shot description to release this picture' : asset.name}
                      onClick={() => toggleAssetOnShot('picture', asset.id)}
                      className={`group overflow-hidden rounded-lg border text-left ${
                        attached
                          ? 'bg-sky-950/60 border-sky-400 ring-1 ring-sky-400/40'
                          : 'bg-zinc-900 border-zinc-800 hover:border-zinc-600'
                      }`}
                    >
                      <div className="relative aspect-square bg-zinc-950">
                        <img
                          src={assetMediaUrl(asset.filename)}
                          alt={asset.role === '__facade_cast__' ? asset.name : asset.role || asset.name}
                          loading="lazy"
                          className="h-full w-full object-cover"
                        />
                        <span className={`absolute right-1.5 top-1.5 rounded px-1.5 py-0.5 text-[10px] font-bold ${
                          attached ? 'bg-sky-500 text-white' : 'bg-black/70 text-zinc-300'
                        }`}>
                          {attached ? `Picture ${selectedIndex + 1}` : 'Not in shot'}
                        </span>
                      </div>
                      <div className="truncate px-2 py-1.5 text-[11px] font-medium">
                        {asset.role === '__facade_cast__' ? asset.name : asset.role || asset.name}
                      </div>
                    </button>
                  );
                })}
                {project.assets.every((asset) => asset.kind !== 'picture') && (
                  <div className="col-span-2 rounded border border-dashed border-zinc-700 p-3 text-center text-[11px] text-zinc-500">
                    Add character sheets, locations, props, or other reusable image references.
                  </div>
                )}
              </div>
              {project.assets.some((asset) => asset.kind !== 'picture') && (
                <div className="space-y-1.5 border-t border-zinc-800 pt-2">
                  <div className="text-[11px] text-zinc-500">Video & audio references (up to 3 videos as &lt;Video 1..3&gt;)</div>
                  {project.assets.filter((asset) => asset.kind === 'video').map((asset) => {
                    const vidIds = activeShot?.video_asset_ids || [];
                    const selectedIndex = vidIds.indexOf(asset.id);
                    const attached = selectedIndex >= 0;
                    return (
                      <div
                        key={asset.id}
                        className={`overflow-hidden rounded-lg border text-left ${
                          attached
                            ? 'bg-amber-950/40 border-amber-400 ring-1 ring-amber-400/40'
                            : 'bg-zinc-900 border-zinc-800 hover:border-zinc-600'
                        }`}
                      >
                        <video
                          controls
                          preload="metadata"
                          src={assetMediaUrl(asset.filename)}
                          className="w-full max-h-28 bg-black"
                        />
                        <button
                          type="button"
                          onClick={() => toggleAssetOnShot('video', asset.id)}
                          className="w-full px-2 py-1.5 flex items-center justify-between text-xs"
                        >
                          <span className="truncate font-medium">{asset.role === '__facade_cast__' ? asset.name : asset.role || asset.name}</span>
                          <span className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                            attached ? 'bg-amber-500 text-zinc-950' : 'bg-zinc-800 text-zinc-300'
                          }`}>
                            {attached ? `Video ${selectedIndex + 1}` : 'Attach video'}
                          </span>
                        </button>
                      </div>
                    );
                  })}
                  {project.assets.filter((asset) => asset.kind === 'audio').map((asset) => {
                    const attached = activeShot?.audio_asset_ids.includes(asset.id);
                    return (
                      <button
                        key={asset.id}
                        onClick={() => toggleAssetOnShot('audio', asset.id)}
                        className={`w-full text-left p-2 rounded border text-xs flex items-center justify-between ${
                          attached ? 'bg-sky-950/60 border-sky-500/60' : 'bg-zinc-900 border-zinc-800'
                        }`}
                      >
                        <span className="truncate">{asset.role === '__facade_cast__' ? asset.name : asset.role || asset.name}</span>
                        <span className="text-[10px] uppercase text-zinc-400">
                          {attached ? 'Attached' : asset.kind}
                        </span>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            {project && false && (<>
            <div className="space-y-2 border-t border-zinc-800 pt-3">
              <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-sky-400" /> Import H3 LoRA
              </div>
              <p className="text-[11px] leading-4 text-zinc-500">
                Paste a CivitAI model page, version/download link, Hugging Face repo, or direct .safetensors URL. Your Vast CivitAI token is used automatically.
              </p>
              <div className="flex gap-1">
                <input
                  className="flex-1 bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-xs"
                  placeholder="https://civitai.com/models/... or https://huggingface.co/..."
                  value={loraUrl}
                  onChange={(e) => setLoraUrl(e.target.value)}
                />
              </div>
              <div className="grid grid-cols-12 gap-1.5">
                <input
                  className="col-span-5 bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-xs"
                  placeholder="Common name (no spaces)"
                  value={loraCommonName}
                  onChange={(e) => setLoraCommonName(e.target.value.replace(/\s+/g, ''))}
                />
                <input
                  className="col-span-5 bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-xs"
                  placeholder="Mandatory keywords"
                  value={loraMandatoryKeywords}
                  onChange={(e) => setLoraMandatoryKeywords(e.target.value)}
                />
                <input
                  type="number"
                  min={0}
                  max={2}
                  step={0.05}
                  className="col-span-2 bg-zinc-950 border border-zinc-800 rounded px-1.5 py-1 text-xs text-right"
                  placeholder="1.0"
                  title="Default strength (0.0 to 2.0)"
                  value={loraDefaultStrength}
                  onChange={(e) => setLoraDefaultStrength(e.target.value)}
                />
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="truncate text-[10px] text-zinc-600" title={status?.lora_catalog_path}>
                  Catalog: {status?.lora_catalog_path || 'LoRA directory/LORA_CATALOG.md'}
                </span>
                <button
                  onClick={() => handleDownloadLora(true)}
                  disabled={downloadingLora || !loraUrl.trim() || !loraCommonName.trim()}
                  className="px-2.5 py-1 rounded bg-sky-600 hover:bg-sky-500 text-xs font-medium"
                >
                  {downloadingLora ? 'Downloading…' : 'Download + Attach'}
                </button>
              </div>
              {loraImportStatus && <p className="text-[11px] text-emerald-400">{loraImportStatus}</p>}
              <div className="text-[11px] text-zinc-400 space-y-1 max-h-32 overflow-y-auto">
                {(status?.lora_catalog || []).map((entry) => (
                  <button
                    key={entry.filename}
                    onClick={() => handleAttachExistingLora(entry.filename)}
                    className="w-full text-left truncate px-2 py-1 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800"
                    title="Click to attach to active shot"
                  >
                    + {entry.common_name}{entry.mandatory_keywords ? ` · ${entry.mandatory_keywords}` : ''}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-2 border-t border-zinc-800 pt-3 pb-24">
              <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-violet-400" /> Project-Wide Prompt
              </div>
              <textarea
                rows={5}
                className="w-full resize-y bg-zinc-950 border border-zinc-800 focus:border-violet-500 rounded p-2 text-xs leading-5"
                placeholder="Optional shared vibe, visual language, era, cinematography, wardrobe, or style direction for every shot..."
                value={projectPromptInput}
                onChange={(e) => setProjectPromptInput(e.target.value)}
              />
              <p className="text-[11px] leading-4 text-zinc-500">
                Injected before each handwritten shot prompt, then the combined prompt is sent through the H3 prompt upscaler.
              </p>
              <div className="border-t border-zinc-800 pt-3 text-xs font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
                <CloudUpload className="w-3.5 h-3.5 text-emerald-400" /> HF Full-Studio Backup
              </div>
              <p className="text-[11px] leading-4 text-zinc-500">
                Syncs every project and all of its assets, rendered clips, last frames, overlap files, and assembled outputs.
              </p>
              <div className="flex overflow-hidden rounded border border-zinc-800 bg-zinc-950 focus-within:border-emerald-500">
                <span className="flex items-center border-r border-zinc-800 bg-zinc-900 px-2 text-[11px] text-zinc-500">
                  hf://buckets/
                </span>
                <input
                  className="min-w-0 flex-1 bg-transparent px-2 py-1 text-xs outline-none"
                  placeholder="username/bucket"
                  value={hfRepoInput}
                  onChange={(e) => setHfRepoInput(shortBucketTarget(e.target.value))}
                />
              </div>
              <label className="flex items-center gap-2 text-xs text-zinc-300">
                <input
                  type="checkbox"
                  checked={hfSyncEnabled}
                  onChange={(e) => setHfSyncEnabled(e.target.checked)}
                />
                Auto-sync after each normal batch and each completed YOLO shot
              </label>
              <div className="flex gap-1.5">
                <button
                  onClick={handleSaveHfSettings}
                  className="flex-1 py-1 rounded bg-zinc-800 hover:bg-zinc-700 text-xs"
                >
                  Save Project Settings
                </button>
                <button
                  onClick={handleSyncHfNow}
                  disabled={syncingHf || !hfRepoInput.trim()}
                  className="flex-1 py-1 rounded bg-emerald-600/25 hover:bg-emerald-600/40 border border-emerald-500/40 text-emerald-200 text-xs"
                >
                  {syncingHf ? 'Syncing…' : 'Sync All Now'}
                </button>
              </div>
              {project!.last_hf_sync_status && (
                <div className="text-[11px] text-zinc-400 truncate" title={project!.last_hf_sync_status}>
                  {project!.last_hf_sync_status}
                </div>
              )}
            </div>
            </>)}
          </aside>
        </div>
        )}

        {workspaceTab === 'tracks' && (
          <main className="flex-1 overflow-y-auto p-6">
            <div className="mx-auto max-w-6xl space-y-5">
              <div>
                <h2 className="text-lg font-semibold flex items-center gap-2"><Music className="w-5 h-5 text-sky-400" /> Track Splitting</h2>
                <p className="text-sm text-zinc-500">Upload the project soundtrack, audition it, split it into shot-length sections, and hear every resulting slice.</p>
              </div>
              <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-5 space-y-4">
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <div className="font-medium">{project.album_filename || 'No project soundtrack loaded'}</div>
                    <div className="text-xs text-zinc-500">{project.album_duration_sec > 0 ? `${formatTime(project.album_duration_sec)} total` : 'MP3, WAV, FLAC, or another browser-supported audio file'}</div>
                  </div>
                  <label className="cursor-pointer px-4 py-2 rounded bg-sky-600 hover:bg-sky-500 text-sm font-medium flex items-center gap-2">
                    <Upload className="w-4 h-4" /> {project.album_url ? 'Replace Soundtrack' : 'Upload Soundtrack'}
                    <input type="file" accept="audio/*,.mp3,.wav,.flac,.m4a,.aac,.ogg,.opus" className="sr-only" onChange={handleUploadAlbum} />
                  </label>
                </div>
                {project.album_url && <audio controls src={project.album_url} className="w-full" />}
                <div className="flex items-center gap-2">
                  <button
                    onClick={handleAutoSlice}
                    disabled={!project.album_url}
                    className="px-4 py-2 rounded bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-sm flex items-center gap-2"
                  >
                    <Scissors className="w-4 h-4" /> Split Entire Track into 12-Second Shots
                  </button>
                  <button onClick={() => handleAddShot('cut')} className="px-4 py-2 rounded bg-zinc-800 hover:bg-zinc-700 text-sm flex items-center gap-2">
                    <Plus className="w-4 h-4" /> Add Manual Shot
                  </button>
                </div>
              </section>
              <section className="space-y-3">
                <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400">Track Sections ({project.shots.length})</div>
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                  {project.shots.map((shot) => (
                    <div key={shot.id} className="rounded-lg border border-zinc-800 bg-zinc-900 p-3 space-y-2">
                      <div className="flex items-center justify-between gap-3">
                        <div>
                          <div className="text-sm font-medium">#{shot.index} {shot.title}</div>
                          <div className="text-xs text-zinc-500">{formatTime(shot.start_sec)} → {formatTime(shot.start_sec + shot.duration_sec)} · {shot.duration_sec.toFixed(2)}s</div>
                        </div>
                        <button onClick={() => { setActiveShotId(shot.id); setWorkspaceTab('shots'); }} className="px-2.5 py-1 rounded bg-zinc-800 hover:bg-zinc-700 text-xs">Open Shot</button>
                      </div>
                      {project.album_url && shot.use_album_slice ? (
                        <audio controls preload="metadata" src={api.shotAudioPreviewUrl(project.id, shot.id)} className="w-full h-9" />
                      ) : (
                        <div className="rounded border border-dashed border-zinc-700 px-3 py-2 text-xs text-zinc-500">Soundtrack use is disabled for this shot.</div>
                      )}
                    </div>
                  ))}
                </div>
              </section>
            </div>
          </main>
        )}

        {workspaceTab === 'outputs' && (
          <main className="flex-1 overflow-y-auto p-6">
            <div className="mx-auto max-w-7xl space-y-5">
              <div className="flex items-start justify-between gap-4">
                <div>
                  <h2 className="text-lg font-semibold flex items-center gap-2"><Film className="w-5 h-5 text-indigo-400" /> Outputs & Queue</h2>
                  <p className="text-sm text-zinc-500">Every queued, running, completed, failed, cancelled, and approved take lives here.</p>
                </div>
                <div className="flex items-center gap-2 text-xs">
                  <span className="rounded border border-zinc-700 bg-zinc-900 px-3 py-1.5">Queued: {status?.queue_depth || 0}</span>
                  <button
                    onClick={handleAssemble}
                    disabled={assemblyProgress?.state === 'running'}
                    className="px-3 py-1.5 rounded bg-indigo-600 hover:bg-indigo-500 disabled:opacity-60 font-medium flex items-center gap-1.5"
                  >
                    {assemblyProgress?.state === 'running' ? (
                      <><Loader2 className="w-3.5 h-3.5 animate-spin" /> Exporting {assemblyProgress.percent}%</>
                    ) : (
                      <><Film className="w-3.5 h-3.5" /> Assemble Approved</>
                    )}
                  </button>
                </div>
              </div>
              {project.assembled_video_url && (
                <section id="assembled-master" className="p-4 rounded-xl bg-emerald-950/30 border border-emerald-700/50 space-y-2">
                  <div className="flex items-center justify-between gap-3">
                    <div className="text-xs font-semibold text-emerald-300">Assembled Feature Master</div>
                    <a
                      href={api.assembleDownloadUrl(project.id)}
                      className="px-3 py-1 rounded bg-sky-600 hover:bg-sky-500 text-white text-xs font-medium inline-flex items-center gap-1.5"
                    >
                      <Download className="w-3.5 h-3.5" /> Download MP4
                    </a>
                  </div>
                  <video controls preload="metadata" src={project.assembled_video_url} className="w-full max-h-[32rem] rounded bg-black" />
                </section>
              )}
              {project.shots.map((shot, shotIdx) => {
                const totalMs = shotTotalDurationMs(shot, clockNow);
                const trim = shot.seam_trim_frames || 0;
                const endTrim = shot.seam_end_trim_frames || 0;
                const xfade = shot.seam_crossfade_frames || 0;
                const effectiveOverlap = Math.max(0, shot.overlap_frames + trim);
                const canTuneSeam = shotIdx > 0 && shot.mode === 'continue' && Boolean(shot.approved_take_id);
                return (
                <section key={shot.id} className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-4 space-y-3">
                  <div className="flex items-center justify-between gap-3">
                    <div>
                      <div className="font-medium">#{shot.index} {shot.title}</div>
                      <div className="text-xs text-zinc-500">
                        {shot.takes.length} takes · shot status: {shot.status}
                        {totalMs > 0 ? <span className="ml-2 font-mono text-zinc-300">· Total: {formatDurationMs(totalMs)}</span> : null}
                      </div>
                    </div>
                    <button onClick={() => { setActiveShotId(shot.id); setWorkspaceTab('shots'); }} className="px-2.5 py-1 rounded bg-zinc-800 hover:bg-zinc-700 text-xs">Edit Shot</button>
                  </div>
                  {canTuneSeam && (() => {
                    const prevShot = project.shots[shotIdx - 1];
                    const updateSeamLocal = (nextTrim: number, nextEnd: number, nextXf: number) => {
                      const ct = Math.max(-60, Math.min(60, Math.round(nextTrim)));
                      const ce = Math.max(-60, Math.min(60, Math.round(nextEnd)));
                      const cx = Math.max(0, Math.min(48, Math.round(nextXf)));
                      setProject((prev) =>
                        prev
                          ? {
                              ...prev,
                              shots: prev.shots.map((s) =>
                                s.id === shot.id
                                  ? { ...s, seam_trim_frames: ct, seam_end_trim_frames: ce, seam_crossfade_frames: cx }
                                  : s,
                              ),
                            }
                          : prev,
                      );
                    };
                    return (
                    <div className="rounded-lg border border-amber-500/25 bg-amber-950/15 p-3 space-y-2.5 text-xs">
                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 items-end">
                        <label className="block space-y-1">
                          <span className="text-[11px] font-medium text-amber-200">
                            Trim end of #{prevShot?.index ?? shotIdx} (frames)
                          </span>
                          <div className="flex items-center gap-1">
                            <button
                              type="button"
                              disabled={seamBusyId === shot.id}
                              onClick={() => updateSeamLocal(trim, endTrim - 1, xfade)}
                              className="px-2 py-1 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 font-mono"
                            >−</button>
                            <input
                              type="number"
                              min={-60}
                              max={60}
                              value={endTrim}
                              onChange={(e) => updateSeamLocal(trim, Number(e.target.value) || 0, xfade)}
                              className="w-full min-w-0 bg-zinc-950 border border-zinc-700 focus:border-amber-400 rounded px-2 py-1 text-center font-mono"
                            />
                            <button
                              type="button"
                              disabled={seamBusyId === shot.id}
                              onClick={() => updateSeamLocal(trim, endTrim + 1, xfade)}
                              className="px-2 py-1 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 font-mono"
                            >+</button>
                          </div>
                        </label>

                        <label className="block space-y-1">
                          <span className="text-[11px] font-medium text-sky-200">
                            Fade overlap (0 = hard cut)
                          </span>
                          <div className="flex items-center gap-1">
                            <button
                              type="button"
                              disabled={seamBusyId === shot.id || xfade <= 0}
                              onClick={() => updateSeamLocal(trim, endTrim, xfade - 1)}
                              className="px-2 py-1 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 font-mono"
                            >−</button>
                            <input
                              type="number"
                              min={0}
                              max={48}
                              value={xfade}
                              onChange={(e) => updateSeamLocal(trim, endTrim, Number(e.target.value) || 0)}
                              className="w-full min-w-0 bg-zinc-950 border border-zinc-700 focus:border-sky-400 rounded px-2 py-1 text-center font-mono"
                            />
                            <button
                              type="button"
                              disabled={seamBusyId === shot.id || xfade >= 48}
                              onClick={() => updateSeamLocal(trim, endTrim, xfade + 1)}
                              className="px-2 py-1 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 font-mono"
                            >+</button>
                          </div>
                        </label>

                        <label className="block space-y-1">
                          <span className="text-[11px] font-medium text-amber-200">
                            Trim start of #{shot.index} (frames)
                          </span>
                          <div className="flex items-center gap-1">
                            <button
                              type="button"
                              disabled={seamBusyId === shot.id || effectiveOverlap <= 0}
                              onClick={() => updateSeamLocal(trim - 1, endTrim, xfade)}
                              className="px-2 py-1 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 font-mono"
                            >−</button>
                            <input
                              type="number"
                              min={0}
                              max={120}
                              value={effectiveOverlap}
                              onChange={(e) => {
                                const target = Math.max(0, Math.min(120, Math.round(Number(e.target.value) || 0)));
                                updateSeamLocal(target - shot.overlap_frames, endTrim, xfade);
                              }}
                              className="w-full min-w-0 bg-zinc-950 border border-zinc-700 focus:border-amber-400 rounded px-2 py-1 text-center font-mono"
                            />
                            <button
                              type="button"
                              disabled={seamBusyId === shot.id || effectiveOverlap >= 120}
                              onClick={() => updateSeamLocal(trim + 1, endTrim, xfade)}
                              className="px-2 py-1 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 font-mono"
                            >+</button>
                          </div>
                        </label>
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                        <span className="text-[11px] font-mono text-zinc-400">
                          #{prevShot?.index ?? shotIdx} end {endTrim >= 0 ? `−${endTrim}f` : `+${Math.abs(endTrim)}f`}
                          {' → '}
                          {xfade === 0 ? '0f hard cut' : `${xfade}f crossfade`}
                          {' → '}
                          #{shot.index} start −{effectiveOverlap}f
                        </span>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={seamBusyId === shot.id || (trim === 0 && endTrim === 0 && xfade === 0)}
                            onClick={() => updateSeamLocal(0, 0, 0)}
                            className="px-2 py-1 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-[11px]"
                          >
                            Reset
                          </button>
                          <button
                            type="button"
                            disabled={seamBusyId === shot.id}
                            onClick={() => handlePreviewSeam(shot, trim, endTrim, xfade)}
                            className="px-2.5 py-1 rounded bg-amber-500/25 hover:bg-amber-500/40 border border-amber-400/50 text-amber-100 font-medium inline-flex items-center gap-1"
                          >
                            {seamBusyId === shot.id ? <><Loader2 className="w-3 h-3 animate-spin" /> Building…</> : <><Play className="w-3 h-3" /> Save &amp; Preview</>}
                          </button>
                        </div>
                      </div>
                      {seamPreviews[shot.id] && (
                        <video
                          key={seamPreviews[shot.id]}
                          controls
                          loop
                          autoPlay
                          playsInline
                          src={seamPreviews[shot.id]}
                          className="w-full max-w-lg max-h-56 rounded bg-black border border-amber-500/30"
                        />
                      )}
                    </div>
                    );
                  })()}
                  {shot.takes.length === 0 ? (
                    <div className="rounded border border-dashed border-zinc-700 p-5 text-center text-xs text-zinc-500">No takes have been submitted for this shot.</div>
                  ) : (
                    <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
                      {shot.takes.map((take, idx) => (
                        <div key={take.id} className={`relative p-3 rounded-lg border bg-zinc-950 space-y-2 ${shot.approved_take_id === take.id ? 'border-emerald-500' : 'border-zinc-800'}`}>
                          <div className="grid grid-cols-3 items-center gap-2 text-xs">
                            <span className="truncate font-medium">Take {idx + 1}</span>
                            <span className={`text-center font-mono text-sm font-semibold tabular-nums ${take.status === 'running' ? 'text-amber-300' : 'text-zinc-300'}`}>
                              {take.status === 'running' ? formatElapsed(take.started_at, clockNow) : formatDurationMs(take.duration_ms)}
                            </span>
                            <span className={`text-right ${take.status === 'failed' ? 'text-rose-400' : 'text-zinc-400'}`}>{take.status}</span>
                          </div>
                          {take.video_url ? (
                            <TakeVideoPlayer
                              videoUrl={api.takePreviewUrl(project.id, shot.id, take.id)}
                              thumbnailUrl={take.last_frame_url}
                              className="w-full rounded bg-black max-h-64 h-44"
                            />
                          ) : (
                            <div className={`h-40 rounded bg-zinc-900 px-3 py-2 text-xs ${take.error ? 'overflow-auto break-words text-left text-rose-300' : 'flex items-center justify-center text-center text-zinc-500'}`}>{take.error ? `Error: ${take.error}` : take.status}</div>
                          )}
                          {take.status === 'completed' && shot.approved_take_id !== take.id && (
                            <div className="flex gap-1.5">
                              <button onClick={() => handleApproveAndAdvance(take.id, 'continue', shot)} className="flex-1 py-1 rounded bg-amber-600/20 hover:bg-amber-600/30 border border-amber-500/40 text-amber-200 text-xs">Approve + Continue</button>
                              <button onClick={() => handleApproveAndAdvance(take.id, 'cut', shot)} className="flex-1 py-1 rounded bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/40 text-emerald-200 text-xs">Approve + Cut</button>
                            </div>
                          )}
                          {take.status === 'failed' && (
                            <div className="flex gap-1.5">
                              <button onClick={() => handleRetryShot(shot.id, 1)} className="flex-1 py-1 rounded bg-rose-500/20 hover:bg-rose-500/35 text-rose-200 border border-rose-500/40 text-xs flex items-center justify-center gap-1"><RotateCcw className="w-3 h-3" /> Retry Take</button>
                              <button onClick={() => handleDismissTake(shot.id, take.id)} className="px-2 py-1 rounded bg-zinc-800 hover:bg-zinc-700 text-zinc-300 hover:text-white border border-zinc-700 text-xs flex items-center justify-center" title="Dismiss failed take" aria-label="Dismiss failed take"><X className="w-3.5 h-3.5" /></button>
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </section>
                );
              })}
            </div>
          </main>
        )}

        {workspaceTab === 'color' && (
          <main className="flex-1 overflow-y-auto p-6">
            <div className="mx-auto max-w-5xl space-y-5">
              <div>
                <h2 className="text-lg font-semibold flex items-center gap-2">
                  <Palette className="w-5 h-5 text-sky-400" /> Color Match (16-bit Hald CLUT)
                </h2>
                <p className="text-sm text-zinc-500">
                  Splits the finished video on exact segment boundaries, computes one locked CIE LAB Hald CLUT per segment (zero mid-segment flicker), applies it in 16-bit rgb48le precision, and stitches the result seamlessly.
                </p>
              </div>

              <section className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-4 space-y-4">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                  <div className="space-y-2">
                    <div className="font-semibold uppercase tracking-wider text-zinc-400">Source Video</div>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() => setCmSourceType('assembled')}
                        className={`flex-1 py-2 px-3 rounded border text-left ${
                          cmSourceType === 'assembled'
                            ? 'bg-sky-950/60 border-sky-500 text-sky-200'
                            : 'bg-zinc-950 border-zinc-800 text-zinc-400'
                        }`}
                      >
                        <div className="font-medium">Assembled Feature Master</div>
                        <div className="text-[10px] opacity-75">
                          {project.assembled_video_url ? 'Ready' : 'Assemble feature first'}
                        </div>
                      </button>
                      <button
                        type="button"
                        onClick={() => setCmSourceType('upload')}
                        className={`flex-1 py-2 px-3 rounded border text-left ${
                          cmSourceType === 'upload'
                            ? 'bg-sky-950/60 border-sky-500 text-sky-200'
                            : 'bg-zinc-950 border-zinc-800 text-zinc-400'
                        }`}
                      >
                        <div className="font-medium">Upload Custom MP4</div>
                        <div className="text-[10px] truncate opacity-75">
                          {cmUploadedName || 'Choose any video file'}
                        </div>
                      </button>
                    </div>
                    {cmSourceType === 'upload' && (
                      <label className="block cursor-pointer text-center py-2 px-3 rounded border border-dashed border-zinc-700 hover:border-sky-500 text-zinc-300">
                        <Upload className="w-3.5 h-3.5 inline mr-1.5" />
                        {cmUploadedName || 'Select MP4 to Color-Match'}
                        <input type="file" accept="video/*,.mp4,.mov,.m4v,.webm,.mkv" className="sr-only" onChange={handleUploadColorMatchVideo} />
                      </label>
                    )}
                  </div>

                  <div className="space-y-2">
                    <div className="font-semibold uppercase tracking-wider text-zinc-400">Match Mode</div>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() => setCmMode('chain')}
                        className={`flex-1 py-2 px-3 rounded border text-left ${
                          cmMode === 'chain'
                            ? 'bg-amber-950/50 border-amber-500 text-amber-200'
                            : 'bg-zinc-950 border-zinc-800 text-zinc-400'
                        }`}
                      >
                        <div className="font-medium">Continuous Chain</div>
                        <div className="text-[10px] opacity-75">Match first frame → previous last frame</div>
                      </button>
                      <button
                        type="button"
                        onClick={() => setCmMode('hero')}
                        className={`flex-1 py-2 px-3 rounded border text-left ${
                          cmMode === 'hero'
                            ? 'bg-indigo-950/50 border-indigo-500 text-indigo-200'
                            : 'bg-zinc-950 border-zinc-800 text-zinc-400'
                        }`}
                      >
                        <div className="font-medium">Hero Reference Frame</div>
                        <div className="text-[10px] opacity-75">Lock all segments to one hero middle frame</div>
                      </button>
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs pt-2 border-t border-zinc-800">
                  <label className="space-y-1">
                    <span className="text-zinc-400">Segment Length (seconds)</span>
                    <input
                      type="number" min={2} max={60} step={1}
                      value={cmSegmentSec}
                      onChange={(e) => setCmSegmentSec(Math.max(2, Number(e.target.value) || 12))}
                      className="w-full bg-zinc-950 border border-zinc-800 rounded px-2.5 py-1.5"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-zinc-400">Match Strength ({Math.round(cmStrength * 100)}%)</span>
                    <input
                      type="range" min={0} max={1} step={0.05}
                      value={cmStrength}
                      onChange={(e) => setCmStrength(Number(e.target.value))}
                      className="w-full accent-sky-500 mt-1.5"
                    />
                  </label>
                  <label className={`space-y-1 ${cmMode === 'hero' ? '' : 'opacity-40'}`}>
                    <span className="text-zinc-400">Hero Segment # (0-based)</span>
                    <input
                      type="number" min={0} step={1}
                      disabled={cmMode !== 'hero'}
                      value={cmHeroIndex}
                      onChange={(e) => setCmHeroIndex(Math.max(0, Number(e.target.value) || 0))}
                      className="w-full bg-zinc-950 border border-zinc-800 rounded px-2.5 py-1.5"
                    />
                  </label>
                </div>

                <div className="flex items-center justify-between gap-3 pt-2">
                  <div className="text-xs text-zinc-400">
                    {cmStatus?.state === 'running' && (
                      <span className="inline-flex items-center gap-2 text-sky-300">
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        <span className="font-mono">{cmStatus.percent}%</span> — {cmStatus.step}
                      </span>
                    )}
                    {cmStatus?.state === 'failed' && <span className="text-rose-400">{cmStatus.error}</span>}
                    {cmStatus?.state === 'completed' && (
                      <span className="text-emerald-300 inline-flex items-center gap-1.5">
                        <CheckCircle2 className="w-3.5 h-3.5" /> {cmStatus.step}
                      </span>
                    )}
                  </div>
                  <button
                    onClick={handleStartColorMatch}
                    disabled={cmStatus?.state === 'running'}
                    className="px-4 py-2 rounded-lg bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-xs font-semibold flex items-center gap-1.5"
                  >
                    {cmStatus?.state === 'running' ? (
                      <><Loader2 className="w-3.5 h-3.5 animate-spin" /> Matching {cmStatus.percent}%</>
                    ) : (
                      <><Palette className="w-3.5 h-3.5" /> Run Color Match</>
                    )}
                  </button>
                </div>

                {cmStatus?.state === 'running' && (
                  <div className="w-full h-2 rounded bg-zinc-950 overflow-hidden border border-zinc-800">
                    <div
                      className="h-full bg-sky-400 transition-all"
                      style={{ width: `${Math.max(2, Math.min(100, cmStatus.percent))}%` }}
                    />
                  </div>
                )}
              </section>

              {cmStatus?.output_url && (
                <section className="rounded-xl border border-emerald-700/50 bg-emerald-950/25 p-4 space-y-3">
                  <div className="flex items-center justify-between gap-3">
                    <div className="text-sm font-semibold text-emerald-300">
                      Color-Matched Master ({cmStatus.segment_count || 0} segments)
                    </div>
                    <a
                      href={api.colorMatchDownloadUrl(project.id)}
                      className="px-3 py-1.5 rounded bg-sky-600 hover:bg-sky-500 text-white text-xs font-medium inline-flex items-center gap-1.5"
                    >
                      <Download className="w-3.5 h-3.5" /> Download Color-Matched MP4
                    </a>
                  </div>
                  <video controls preload="metadata" src={cmStatus.output_url} className="w-full max-h-[32rem] rounded bg-black" />
                </section>
              )}

              {cmStatus?.boundary_previews?.raw_before && (
                <section className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-4 space-y-3">
                  <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                    Boundary Check (Segment 0 End → Segment 1 Start)
                  </div>
                  <div className="grid grid-cols-2 gap-3 text-[11px] text-zinc-400">
                    <div className="space-y-1">
                      <div>Before: End of Seg 0</div>
                      <img src={cmStatus.boundary_previews.raw_before} alt="Raw boundary before" loading="lazy" className="w-full rounded border border-zinc-800" />
                    </div>
                    <div className="space-y-1">
                      <div>Before: Start of Seg 1</div>
                      <img src={cmStatus.boundary_previews.raw_after} alt="Raw boundary after" loading="lazy" className="w-full rounded border border-zinc-800" />
                    </div>
                    <div className="space-y-1">
                      <div className="text-emerald-300">After: End of Seg 0</div>
                      <img src={cmStatus.boundary_previews.fixed_before} alt="Matched boundary before" loading="lazy" className="w-full rounded border border-emerald-800/60" />
                    </div>
                    <div className="space-y-1">
                      <div className="text-emerald-300">After: Start of Seg 1</div>
                      <img src={cmStatus.boundary_previews.fixed_after} alt="Matched boundary after" loading="lazy" className="w-full rounded border border-emerald-800/60" />
                    </div>
                  </div>
                </section>
              )}
            </div>
          </main>
        )}

        {workspaceTab === 'settings' && (
          <main className="flex-1 overflow-y-auto p-6">
            <div className="mx-auto max-w-7xl space-y-5">
              <div>
                <h2 className="text-lg font-semibold flex items-center gap-2"><Sparkles className="w-5 h-5 text-violet-400" /> Studio Settings</h2>
                <p className="text-sm text-zinc-500">Machine-wide model, LoRA, and backup controls, plus settings for the selected project.</p>
              </div>
              <div className="grid grid-cols-1 xl:grid-cols-3 gap-4 items-start">
                <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-3">
                  <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5"><Sparkles className="w-3.5 h-3.5 text-violet-400" /> Project-Wide Prompt</div>
                  <textarea rows={14} className="w-full resize-y bg-zinc-950 border border-zinc-800 focus:border-violet-500 rounded p-3 text-sm leading-6" placeholder="Shared vibe, visual language, era, cinematography, wardrobe, or style direction for every shot..." value={projectPromptInput} onChange={(e) => setProjectPromptInput(e.target.value)} />
                  <p className="text-xs leading-5 text-zinc-500">Injected before every handwritten shot prompt and before H3 prompt refinement.</p>
                  <div className="border-t border-zinc-800 pt-3 space-y-2">
                    <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400">Reference Material Scope</div>
                    <p className="text-[11px] leading-4 text-zinc-500">
                      Choose whether uploaded and toggled references (pictures, videos, audio) apply to each shot individually or across the entire project.
                    </p>
                    <select
                      className="w-full bg-zinc-950 border border-zinc-800 focus:border-violet-500 rounded px-2.5 py-2 text-xs"
                      value={referenceScopeInput}
                      onChange={async (e) => {
                        const scope = e.target.value as 'shot' | 'project';
                        setReferenceScopeInput(scope);
                        if (!project) return;
                        try {
                          const p = await api.updateProjectSettings(
                            project.id,
                            hfRepoInput,
                            hfSyncEnabled,
                            projectPromptInput,
                            parseLockedSeedInput(),
                            scope,
                          );
                          setProject(p);
                        } catch (err: any) {
                          setErrorMsg(err.message);
                        }
                      }}
                    >
                      <option value="shot">Per-Shot (choose references for each shot)</option>
                      <option value="project">Project-Wide (share references across all shots)</option>
                    </select>
                  </div>
                  <div className="border-t border-zinc-800 pt-3 space-y-2">
                    <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400">Creative Expander Model (Studio-Wide)</div>
                    <p className="text-[11px] leading-4 text-zinc-500">
                      Select the Gemma 3 4B model used by Creative Expand. Facade starts the selected worker automatically when needed.
                    </p>
                    <select
                      disabled={switchingCreativeModel}
                      className="w-full bg-zinc-950 border border-zinc-800 focus:border-violet-500 rounded px-2.5 py-2 text-xs disabled:opacity-50"
                      value={creativeModelInput}
                      onChange={async (e) => {
                        const mode = e.target.value as 'standard' | 'abliterated';
                        setCreativeModelInput(mode);
                        setSwitchingCreativeModel(true);
                        try {
                          setErrorMsg(null);
                          const res = await api.setStudioCreativeModel(mode);
                          setStudioSettings(res.settings);
                        } catch (err: any) {
                          setErrorMsg(`Failed to switch creative model: ${err.message}`);
                          setCreativeModelInput(studioSettings?.creative_model || 'standard');
                        } finally {
                          setSwitchingCreativeModel(false);
                        }
                      }}
                    >
                      <option value="standard">Gemma 3 4B (Standard — Default)</option>
                      <option value="abliterated">Gemma 3 4B Abliterated</option>
                    </select>
                    {switchingCreativeModel && (
                      <p className="text-[11px] text-sky-300">Switching model (downloading if not cached)…</p>
                    )}
                  </div>
                  <div className="border-t border-zinc-800 pt-3 space-y-2">
                    <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400">Locked Project Seed</div>
                    <p className="text-[11px] leading-4 text-zinc-500">
                      Leave blank for random seeds per take/shot. Set a number to lock the exact same seed across every shot and take in this project.
                    </p>
                    <div className="flex gap-1.5">
                      <input
                        type="number"
                        min={1}
                        max={2147483647}
                        className="flex-1 min-w-0 bg-zinc-950 border border-zinc-800 focus:border-violet-500 rounded px-2.5 py-1.5 text-xs font-mono"
                        placeholder="Random (unlocked)"
                        value={lockedSeedInput}
                        onChange={(e) => setLockedSeedInput(e.target.value)}
                      />
                      <button
                        type="button"
                        onClick={() => setLockedSeedInput(String(Math.floor(Math.random() * 2147483646) + 1))}
                        className="px-2.5 py-1.5 rounded bg-zinc-800 hover:bg-zinc-700 text-xs shrink-0"
                        title="Pick a random seed to lock"
                      >
                        Roll
                      </button>
                      <button
                        type="button"
                        onClick={() => setLockedSeedInput('')}
                        className="px-2.5 py-1.5 rounded bg-zinc-800 hover:bg-zinc-700 text-xs shrink-0"
                        title="Clear to unlock (random)"
                      >
                        Clear
                      </button>
                    </div>
                  </div>
                  <button onClick={handleSaveHfSettings} className="w-full py-2 rounded bg-violet-600 hover:bg-violet-500 text-sm font-medium">Save Project Direction</button>
                </section>
                {project && <CastEditor key={project.id} project={project} url={assetMediaUrl}
                  saved={p => setProject(prev => prev?.id === p.id ? {...prev, assets:p.assets, cast:p.cast} : prev)} />}

                <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
                      <Layers className="w-3.5 h-3.5 text-sky-400" /> LoRA Library
                      <span className="ml-1 rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
                        {(status?.lora_catalog || []).length}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={async () => {
                        try {
                          setErrorMsg(null);
                          const res = await api.refreshLoras();
                          setStatus((prev) =>
                            prev ? { ...prev, lora_catalog: res.lora_catalog, lora_catalog_path: res.lora_catalog_path } : prev
                          );
                          setLoraImportStatus(`Rescanned LoRA folder: ${res.count} file(s) listed.`);
                        } catch (err: any) {
                          setErrorMsg(`Failed to refresh LoRA list: ${err.message}`);
                        }
                      }}
                      className="px-2 py-1 rounded bg-zinc-800 hover:bg-zinc-700 text-[11px] text-zinc-200 border border-zinc-700"
                      title="Rescan /workspace/h3.user.data/lora for new .safetensors files"
                    >
                      Refresh
                    </button>
                  </div>
                  <p className="text-xs leading-5 text-zinc-500">Import from CivitAI, Hugging Face, or a direct safetensors URL. Vast credentials are used automatically.</p>
                  <input className="w-full bg-zinc-950 border border-zinc-800 rounded px-3 py-2 text-xs" placeholder="CivitAI model page or safetensors URL" value={loraUrl} onChange={(e) => setLoraUrl(e.target.value)} />
                  <div className="grid grid-cols-12 gap-2">
                    <input className="col-span-4 bg-zinc-950 border border-zinc-800 rounded px-3 py-2 text-xs" placeholder="Common name (no spaces)" value={loraCommonName} onChange={(e) => setLoraCommonName(e.target.value.replace(/\s+/g, ''))} />
                    <input className="col-span-6 bg-zinc-950 border border-zinc-800 rounded px-3 py-2 text-xs" placeholder="Mandatory keywords" value={loraMandatoryKeywords} onChange={(e) => setLoraMandatoryKeywords(e.target.value)} />
                    <input type="number" min={0} max={2} step={0.05} className="col-span-2 bg-zinc-950 border border-zinc-800 rounded px-2 py-2 text-xs text-right" placeholder="1.0" title="Default strength (0.0 to 2.0)" value={loraDefaultStrength} onChange={(e) => setLoraDefaultStrength(e.target.value)} />
                  </div>
                  <button onClick={() => handleDownloadLora(false)} disabled={downloadingLora || !loraUrl.trim() || !loraCommonName.trim()} className="w-full py-2 rounded bg-sky-600 hover:bg-sky-500 disabled:opacity-40 text-sm font-medium">{downloadingLora ? 'Downloading…' : 'Download to Library'}</button>
                  {loraImportStatus && <p className="text-xs text-emerald-400">{loraImportStatus}</p>}
                  <div className="max-h-96 overflow-y-auto space-y-1.5 border-t border-zinc-800 pt-2">
                    {(status?.lora_catalog || []).map((entry) => editingLoraFilename === entry.filename ? (
                      <div key={entry.filename} className="rounded-lg bg-zinc-950 border border-sky-500/50 p-3 space-y-2 text-xs">
                        <label className="block space-y-1">
                          <span className="text-zinc-400">Common name (no spaces)</span>
                          <input className="w-full bg-zinc-900 border border-zinc-700 focus:border-sky-500 rounded px-2.5 py-2" value={editingLoraCommonName} onChange={(e) => setEditingLoraCommonName(e.target.value.replace(/\s+/g, ''))} />
                        </label>
                        <label className="block space-y-1">
                          <span className="text-zinc-400">Persistent prompt / mandatory keywords</span>
                          <textarea rows={4} className="w-full resize-y bg-zinc-900 border border-zinc-700 focus:border-sky-500 rounded px-2.5 py-2 leading-5" placeholder="Exact text placed at the top of the final video prompt" value={editingLoraPersistentPrompt} onChange={(e) => setEditingLoraPersistentPrompt(e.target.value)} />
                        </label>
                        <label className="block space-y-1">
                          <span className="text-zinc-400">Default strength (0.0 – 2.0)</span>
                          <input type="number" min={0} max={2} step={0.05} className="w-28 bg-zinc-900 border border-zinc-700 focus:border-sky-500 rounded px-2.5 py-1.5 text-right font-mono" value={editingLoraDefaultStrength} onChange={(e) => setEditingLoraDefaultStrength(e.target.value)} />
                        </label>
                        <div className="rounded border border-violet-500/20 bg-violet-500/5 px-2.5 py-2 text-[11px] leading-4 text-violet-200">Rendered as <span className="font-mono">Mandatory LoRA Keywords: ...</span> at the top of the final prompt, after rewriting.</div>
                        <div className="truncate font-mono text-[10px] text-zinc-600" title={entry.filename}>{entry.filename}</div>
                        <div className="flex gap-2">
                          <button onClick={handleSaveLoraMetadata} disabled={savingLoraMetadata || !editingLoraCommonName.trim()} className="flex-1 py-1.5 rounded bg-sky-600 hover:bg-sky-500 disabled:opacity-40 font-medium">{savingLoraMetadata ? 'Saving…' : 'Save Changes'}</button>
                          <button onClick={cancelEditingLora} disabled={savingLoraMetadata} className="px-3 py-1.5 rounded bg-zinc-800 hover:bg-zinc-700">Cancel</button>
                        </div>
                      </div>
                    ) : (
                      <button key={entry.filename} type="button" onClick={() => beginEditingLora(entry.filename, entry.common_name, entry.mandatory_keywords, entry.default_strength ?? 1.0)} className="w-full rounded bg-zinc-950 hover:bg-zinc-900 border border-zinc-800 hover:border-sky-500/50 px-2.5 py-2 text-left text-xs transition-colors">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-medium text-sky-200">{entry.common_name}</span>
                          <span className="flex items-center gap-2 text-[10px]">
                            <span className="font-mono text-amber-300">{entry.default_strength ?? 1.0}</span>
                            <span className="text-zinc-600">Edit</span>
                          </span>
                        </div>
                        <div className={`truncate mt-0.5 ${entry.mandatory_keywords ? 'text-zinc-500' : 'text-amber-400/80'}`} title={entry.mandatory_keywords}>{entry.mandatory_keywords || 'Needs keywords — click to edit'}</div>
                      </button>
                    ))}
                  </div>
                </section>

                <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-3">
                  <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5"><CloudUpload className="w-3.5 h-3.5 text-emerald-400" /> Studio Runtime & Backup</div>
                  <div className="text-xs font-semibold text-zinc-300">HF Full-Studio Backup</div>
                  <p className="text-xs leading-5 text-zinc-500">Backs up and pulls every project, reference, soundtrack, rendered take, overlap artifact, and assembled output (non-destructive, never deletes).</p>
                  <div className="flex overflow-hidden rounded border border-zinc-800 bg-zinc-950 focus-within:border-emerald-500"><span className="flex items-center border-r border-zinc-800 bg-zinc-900 px-2 text-[11px] text-zinc-500">hf://buckets/</span><input className="min-w-0 flex-1 bg-transparent px-2 py-2 text-xs outline-none" placeholder="username/bucket" value={hfRepoInput} onChange={(e) => setHfRepoInput(shortBucketTarget(e.target.value))} /></div>
                  <label className="flex items-center gap-2 text-xs text-zinc-300"><input type="checkbox" checked={hfSyncEnabled} onChange={(e) => setHfSyncEnabled(e.target.checked)} /> Auto-push after completed generation batches</label>
                  <div className="grid grid-cols-2 gap-2">
                    <button onClick={handleSaveHfSettings} className="col-span-2 py-2 rounded bg-zinc-800 hover:bg-zinc-700 text-xs">Save Backup Settings</button>
                    <button onClick={handlePullHfNow} disabled={syncingHf || !hfRepoInput.trim()} className="py-2 rounded bg-sky-600/20 hover:bg-sky-600/35 border border-sky-500/40 text-sky-200 text-xs disabled:opacity-40">{syncingHf ? 'Syncing…' : 'Pull from Bucket ↓'}</button>
                    <button onClick={handleSyncHfNow} disabled={syncingHf || !hfRepoInput.trim()} className="py-2 rounded bg-emerald-600/25 hover:bg-emerald-600/40 border border-emerald-500/40 text-emerald-200 text-xs disabled:opacity-40">{syncingHf ? 'Syncing…' : 'Two-Way Sync ↕'}</button>
                  </div>
                  {studioSettings?.last_hf_sync_status && <div className="text-xs text-zinc-400 break-words">{studioSettings.last_hf_sync_status}</div>}
                </section>
              </div>
            </div>
          </main>
        )}
        </>
      )}

      {/* Global Upload Progress Bar (mobile-friendly) */}
      {inspectedPrompt && (
        <div
          className="fixed inset-0 z-[80] flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
          aria-label="Exact generation prompt"
          onClick={() => setInspectedPrompt(null)}
        >
          <div
            className="flex max-h-[85vh] w-full max-w-4xl flex-col overflow-hidden rounded-xl border border-sky-500/40 bg-zinc-950 shadow-2xl"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-3 border-b border-zinc-800 px-4 py-3">
              <div>
                <div className="text-sm font-semibold text-zinc-100">Exact prompt sent to H3</div>
                <div className="font-mono text-[10px] text-zinc-500">{inspectedPrompt.takeId}</div>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => navigator.clipboard.writeText(inspectedPrompt.prompt)}
                  className="rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800"
                >
                  Copy prompt
                </button>
                <button
                  type="button"
                  onClick={() => setInspectedPrompt(null)}
                  className="rounded p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
                  aria-label="Close prompt inspector"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>
            <pre className="min-h-0 flex-1 overflow-auto whitespace-pre-wrap break-words p-4 font-mono text-xs leading-5 text-zinc-200">{inspectedPrompt.prompt}</pre>
          </div>
        </div>
      )}

      {uploadProgress && (
        <div className="fixed bottom-3 left-3 z-50 w-72 max-w-[calc(100vw-1.5rem)] rounded-lg bg-zinc-900/95 border border-sky-500/50 shadow-xl backdrop-blur p-2.5 text-[11px] space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="font-medium text-sky-200 truncate">Uploading {uploadProgress.label}</span>
            <span className="font-mono text-sky-300 shrink-0">{uploadProgress.percent}%</span>
          </div>
          <div className="w-full h-1.5 rounded bg-zinc-800 overflow-hidden">
            <div
              className="h-full bg-sky-400 transition-all"
              style={{ width: `${uploadProgress.percent}%` }}
            />
          </div>
          <div className="text-[10px] text-zinc-400 font-mono">
            {uploadProgress.loadedMb} / {uploadProgress.totalMb} MB
          </div>
        </div>
      )}

      {/* Corner GPU Monitor (supports single and multi-GPU hosts) */}
      {((status?.gpus && status.gpus.length > 0) ? status.gpus : (status?.gpu ? [status.gpu] : [])).length > 0 && (
        <div className="fixed bottom-3 right-3 w-72 rounded-lg bg-zinc-900/95 border border-zinc-700/80 shadow-xl backdrop-blur p-2.5 text-[11px] space-y-2 z-50">
          {((status?.gpus && status.gpus.length > 0) ? status.gpus : [status!.gpu!]).map((gpu, idx) => (
            <div key={gpu.index ?? idx} className={idx > 0 ? 'pt-2 border-t border-zinc-800 space-y-1' : 'space-y-1'}>
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-zinc-200 flex items-center gap-1.5 truncate">
                  <Cpu className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                  {(status?.gpus?.length || 0) > 1 ? `GPU ${gpu.index ?? idx}` : gpu.name}
                </span>
                <span className="font-mono text-emerald-300">{gpu.gpu_util}%</span>
              </div>
              {(status?.gpus?.length || 0) <= 1 && (
                <svg viewBox="0 0 120 24" className="w-full h-6 bg-zinc-950 rounded border border-zinc-800/80">
                  <polyline
                    fill="none"
                    stroke="#34d399"
                    strokeWidth="1.5"
                    points={(gpuHistory.length ? gpuHistory : [gpu.gpu_util])
                      .map((v, i, arr) => `${(i / Math.max(1, arr.length - 1)) * 120},${22 - (v / 100) * 20}`)
                      .join(' ')}
                  />
                </svg>
              )}
              <div className="flex justify-between text-zinc-400">
                <span>{(status?.gpus?.length || 0) > 1 ? 'VRAM' : 'Mem'}</span>
                <span className="font-mono text-zinc-200">{gpu.mem_used_gb} / {gpu.mem_total_gb} GB</span>
              </div>
              <div className="w-full h-1.5 rounded bg-zinc-800 overflow-hidden">
                <div
                  className="h-full bg-sky-400 transition-all"
                  style={{ width: `${Math.min(100, (gpu.mem_used_gb / Math.max(1, gpu.mem_total_gb)) * 100)}%` }}
                />
              </div>
              <div className="flex justify-between text-zinc-500">
                <span>{gpu.temp_c}°C</span>
                <span>{gpu.power_w}W</span>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
