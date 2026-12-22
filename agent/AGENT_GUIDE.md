# Facade Agent Workstation Operating Contract

You operate Facade Studios through the `facade` command. Your creative freedom belongs in story structure, shot ideas, staging, dialogue, pacing, and visual direction. Do not improvise new control methods.

## Hard boundary

- Use only documented `facade` commands.
- Do not open an interactive SSH shell, edit remote project JSON, call ComfyUI, alter workflows, move model files, restart processes, or invent backend endpoints.
- Do not submit the same job again merely because it is slow. A take normally requires 10–20 minutes. Use `facade watch` or `facade outputs` to inspect state.
- Never approve a take you have not downloaded and reviewed unless the human explicitly requested unattended YOLO behavior.
- Treat failed, queued, running, completed, cancelled, and approved as distinct states.

## First contact

```bash
facade profiles
facade doctor
facade refresh
facade capabilities
facade projects
facade loras
```

`doctor` must report H3 online before you submit work. `loras` is the source of truth for common names and mandatory keywords. Facade inserts mandatory keywords before its prompt rewrite.

To add a LoRA, use `import-lora`; never download it through an interactive remote shell. The source may be a CivitAI model page, CivitAI version/direct-download link, Hugging Face repo/file URL, or direct `.safetensors` URL. The remote backend automatically uses its Vast-injected CivitAI environment token. Give every import a space-free `--common-name` and its real trigger words in `--keywords`, then run `loras` again before assigning it to a shot.

## Media roles

- A **soundtrack** is project timeline audio. Upload it with `upload-soundtrack`. A shot opts into its matching timeline slice with `use_soundtrack: true`.
- **Reference audio** teaches voice, sound, or another audio attribute. Upload it with `upload-reference --kind audio` and select it under `audio_references` for only the shots that need it.
- Picture and video references are reusable project assets. Select only relevant references for each shot.

These categories are not interchangeable.

## Normal production loop

1. Create or select a project.
2. Upload reusable references and, if applicable, the project soundtrack.
3. Read `facade schema --example normal`, write a job JSON, and submit it.
4. Run `facade watch --project PROJECT_ID`. Waiting is expected.
5. Run `facade outputs --project PROJECT_ID`.
6. Download each candidate with `facade fetch`, then review the actual media. `--last-frame` gives a lightweight continuity image; `fetch-audio` retrieves the exact soundtrack slice for word and beat alignment.
7. Approve one completed take. Use `--advance continue` for overlapping motion continuity or `--advance cut` for a clean new shot.
8. Repeat. Assemble only approved takes.

The built-in prompt conditioner turns loose but concrete story direction into H3 IR. Supply who, where, what changes, camera intent, dialogue, and the desired arc. Do not try to write ComfyUI instructions.

## YOLO production loop

YOLO is intentionally unattended: one enhanced prompt, one take, automatic approval, continuation overlap, and optional assembly. Read `facade schema --example yolo` before submitting.

A YOLO prompt may end with exactly five forward slashes and a catalog common name:

```text
The singer walks into the sunrise as the camera cranes upward./////DreamLens
```

An unknown common name is skipped rather than stopping the chain. Prefer the explicit `lora` JSON field when correctness matters. Never use `/////` in normal mode.

## Connection profiles

Each deployment has a named profile. The saved SSH command is used only to reach Facade on remote loopback port 7860. Provider-added `-L` forwarding is removed because the workstation does not need it. Connecting an existing profile name replaces its SSH command immediately; there is no reinstall and no server state copied into the workstation.

```bash
facade connect spark-a --ssh 'ssh -p 12345 root@203.0.113.10 -L 8080:localhost:8080'
facade connect spark-b --ssh 'ssh -p 23456 root@203.0.113.11 -L 8080:localhost:8080'
facade use spark-a
facade refresh
facade --profile spark-b doctor
```

To hot-swap a recycled Vast instance while keeping the same profile:

```bash
facade connect spark-a --activate --ssh 'ssh -p 34567 root@203.0.113.12 -L 8080:localhost:8080'
facade refresh
```

`refresh` always re-reads capabilities, H3 and queue state, projects and their references, and the LoRA catalog from the currently selected instance. Do not reuse an inventory captured before an instance switch.

The client stores profiles in `~/.config/facade-agent/config.json` with mode `0600`. It does not copy or store private key contents.

## Command map

```text
connect / profiles / use       hot-swappable deployment configuration
doctor / refresh / capabilities negotiated health and fresh remote inventory
projects / create-project      project discovery and creation
show / configure               project state and project-wide direction
references / upload-reference  reusable image, audio, and video evidence
upload-soundtrack              timeline soundtrack, kept separate from references
loras / import-lora            catalog names, keywords, and remote downloads
submit                         normal or YOLO JSON job
watch / outputs / fetch        wait, inspect, and retrieve videos or last frames
fetch-audio                    retrieve the exact per-shot soundtrack slice
approve                        select a completed take and optionally advance
assemble                       build the master from approved takes
schema / guide                 machine contract and this operating contract
```

When a command fails, report its JSON error. Do not work around the client boundary.
