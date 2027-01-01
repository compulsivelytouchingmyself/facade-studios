import { useState } from 'react';
import { api } from './api';
import type { Project, CastEntry } from './types';

type Props = { project: Project; url: (filename: string) => string };
const field = 'rounded border border-zinc-700 bg-zinc-950 p-2 text-sm w-full';

export function picturePlan(project: Project, text: string, manual: string[]) {
  const ids = new Set<string>();
  const selected = new Set<CastEntry>();
  let error = '';
  for (const match of text.matchAll(/(?<![\p{L}\p{N}_@])@[\p{L}\p{N}_]+(?:-[\p{L}\p{N}_]+)*/gu)) {
    const entry = project.cast?.find(c => c.tag.toLowerCase() === match[0].slice(1).toLowerCase());
    if (!entry) { error = 'Unknown reference ' + match[0]; continue; }
    if (selected.has(entry)) continue;
    selected.add(entry);
    for (const id of entry.pictures) {
      if (ids.has(id)) error = 'Two references share the same picture.';
      ids.add(id);
    }
  }
  manual.forEach(id => ids.add(id));
  if (ids.size > 9) error = 'Remove ' + (ids.size - 9) + ' picture(s) before generating.';
  return { ids: [...ids], selected, error };
}

export function CastBar({ project, url, text, manual, target, change }: Props & {
  text: string; manual: string[]; target: string; change: (value: string) => void;
}) {
  const plan = picturePlan(project, text, manual);
  if (!project.cast?.length && !plan.error) return null;
  function insert(entry: CastEntry) {
    const el = document.getElementById(target) as HTMLTextAreaElement;
    const before = text.slice(0, el.selectionStart);
    const after = text.slice(el.selectionEnd);
    const token = (before && !/\s$/.test(before) ? ' ' : '') + '@' + entry.tag +
      (/^[\s.,!?;:)]/.test(after) ? '' : ' ');
    change(before + token + after);
    const caret = before.length + token.length;
    requestAnimationFrame(() => { el.focus(); el.setSelectionRange(caret, caret); });
  }
  return <div className="space-y-1.5 text-xs">
    <div className="flex justify-between text-zinc-400">
      <span>Cast &amp; references</span>
      <span aria-live="polite">{plan.ids.length}/9 pictures · {Math.max(0, 9-plan.ids.length)} free</span>
    </div>
    <div className="flex flex-wrap gap-1.5 max-h-36 overflow-y-auto">
      {project.cast?.map(entry => {
        const active = plan.selected.has(entry);
        const extra = entry.pictures.filter(id => !plan.ids.includes(id)).length;
        const first = project.assets.find(a => a.id === entry.pictures[0]);
        const conflicts = [...plan.selected].some(c => c !== entry && c.pictures.some(id => entry.pictures.includes(id)));
        return <button key={entry.tag} type="button" aria-pressed={active}
          disabled={!active && (conflicts || plan.ids.length + extra > 9)}
          title={'@' + entry.tag + ' · ' + entry.pictures.length + ' pictures'}
          onMouseDown={e => e.preventDefault()} onClick={() => insert(entry)}
          className={'flex items-center gap-1.5 rounded border pr-2 disabled:opacity-40 ' +
            (active ? 'border-violet-400 bg-violet-950' : 'border-zinc-700 hover:border-violet-400')}>
          {first && <img className="w-7 h-7 rounded-l object-cover" src={url(first.filename)} alt="" />}
          {entry.name} <span className="text-zinc-400">{entry.pictures.length}</span>
        </button>;
      })}
    </div>
    {plan.error && <p role="alert" className="text-amber-300">{plan.error}</p>}
  </div>;
}

export function CastEditor({ project, url, saved }: Props & { saved: (p: Project) => void }) {
  const [entry, setEntry] = useState<CastEntry | null>(null);
  const [index, setIndex] = useState(-1);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const cast = project.cast || [];
  function edit(i: number) {
    setIndex(i); setError('');
    setEntry(cast[i] || { name: '', tag: '', description: '', pictures: [] });
  }
  async function save(remove = false) {
    if (!entry) return;
    const updated = [...cast];
    if (remove) updated.splice(index, 1);
    else updated[index < 0 ? updated.length : index] = { ...entry, name: entry.name.trim() };
    setBusy(true);
    try { saved(await api.saveCast(project.id, updated)); setEntry(null); setError(''); }
    catch (e: any) { setError(e.message); }
    finally { setBusy(false); }
  }
  async function upload(files: File[]) {
    if (!entry || !files.length) return;
    if (files.length + entry.pictures.length > 9) { setError('One reference can use up to nine pictures.'); return; }
    setBusy(true); setError('');
    const pictures = [...entry.pictures];
    try {
      for (const file of files) {
        const p = await api.uploadAsset(project.id, 'picture', '__facade_cast__', file);
        saved(p);
        pictures.push(p.assets[p.assets.length-1].id);
        setEntry({ ...entry, pictures: [...pictures] });
      }
    } catch (e: any) { setError(e.message); }
    finally { setBusy(false); }
  }
  return <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-3 text-xs">
    <h3 className="text-sm font-semibold">Cast &amp; references · {cast.length}</h3>
    <p className="text-zinc-400">Add people, places or props. Each shot uses up to nine pictures in order of first mention, followed by manual pictures.</p>
    {!entry ? <>
      <div className="max-h-60 overflow-y-auto space-y-1">
        {cast.map((c,i) => <button key={c.tag} onClick={() => edit(i)}
          className="flex justify-between items-center bg-zinc-800 hover:bg-zinc-700 rounded p-2 w-full">
          <span>{c.name} <span className="text-violet-300">@{c.tag}</span></span>
          <span>{c.pictures.length} / 9 · Edit</span>
        </button>)}
      </div>
      <button className="rounded bg-violet-600 hover:bg-violet-500 px-3 py-2" onClick={() => edit(-1)}>+ Add character or reference</button>
    </> : <fieldset disabled={busy} className="space-y-2">
      <div className="grid grid-cols-2 gap-2">
        <label>Name<input className={field} value={entry.name} maxLength={100}
          onChange={e => setEntry({...entry, name:e.target.value})} placeholder="Amber" /></label>
        <label>Tag without @<input className={field} value={entry.tag} maxLength={64}
          onChange={e => setEntry({...entry, tag:e.target.value.replace(/^@/, '')})} placeholder="Amber" /></label>
      </div>
      <label className="block">Appearance and instructions
        <textarea rows={3} maxLength={3000} className={field} value={entry.description}
          onChange={e => setEntry({...entry, description:e.target.value})} placeholder="Describe identity, wardrobe and details to preserve." />
      </label>
      <p>Select pictures in order · {entry.pictures.length}/9</p>
      <div className="flex flex-wrap gap-1 max-h-48 overflow-y-auto">
        {project.assets.filter(a => a.kind === 'picture').map(a => {
          const n = entry.pictures.indexOf(a.id);
          return <button key={a.id} title={a.name} type="button" disabled={n < 0 && entry.pictures.length >= 9}
            onClick={() => setEntry({...entry, pictures: n < 0 ? [...entry.pictures,a.id] : entry.pictures.filter(id=>id!==a.id)})}
            className={'relative rounded overflow-hidden border-2 ' + (n < 0 ? 'border-transparent opacity-60' : 'border-violet-400')}>
            <img className="w-14 h-14 object-cover" src={url(a.filename)} alt={a.name} />
            {n >= 0 && <span className="absolute top-0 left-0 bg-violet-700 px-1">{n+1}</span>}
          </button>;
        })}
      </div>
      <label className="block">Upload pictures
        <input type="file" className="block w-full py-1" accept="image/*" multiple
          onChange={e => { void upload(Array.from(e.target.files || [])); e.target.value=''; }} />
      </label>
      <div className="flex items-center gap-3">
        <button className="rounded bg-violet-600 p-2 disabled:opacity-50"
          disabled={!entry.name.trim() || !entry.pictures.length || !/^[\w]+(-[\w]+)*$/.test(entry.tag)}
          onClick={() => save()}>{busy ? 'Working…' : 'Save reference'}</button>
        <button onClick={() => {setEntry(null); setError('');}}>Cancel</button>
        {index >= 0 && <button className="ml-auto text-rose-300" onClick={() => {
          if (confirm('Remove this reference? Existing tags will need updating. Pictures are kept.')) void save(true);
        }}>Remove</button>}
      </div>
    </fieldset>}
    {error && <p className="text-rose-300" role="alert">{error}</p>}
  </section>;
}
