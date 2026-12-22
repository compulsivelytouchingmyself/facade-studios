#!/usr/bin/env python3
"""Facade Agent Workstation: a narrow SSH-backed client for Facade Studios."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any
from urllib.parse import quote


VERSION = "0.1.0"
PROTOCOL_VERSION = 1
DEFAULT_PORT = 7860
PACKAGE_DIR = Path(__file__).resolve().parent


class FacadeError(RuntimeError):
    pass


def _config_path() -> Path:
    override = os.environ.get("FACADE_AGENT_CONFIG")
    return Path(override).expanduser() if override else Path.home() / ".config" / "facade-agent" / "config.json"


def _load_config() -> dict[str, Any]:
    path = _config_path()
    if not path.is_file():
        return {"version": 1, "active_profile": "", "profiles": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FacadeError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(data.get("profiles"), dict):
        raise FacadeError(f"Invalid Facade configuration: {path}")
    return data


def _save_config(config: dict[str, Any]) -> None:
    path = _config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


SSH_OPTIONS_WITH_VALUE = {
    "-B", "-b", "-c", "-E", "-e", "-F", "-I", "-i", "-J", "-l", "-m",
    "-O", "-o", "-p", "-Q", "-S", "-W", "-w",
}
SSH_OPTIONS_NO_VALUE = {"-4", "-6", "-A", "-a", "-C", "-G", "-g", "-K", "-k", "-M", "-q", "-T", "-t", "-V", "-v", "-X", "-x", "-Y", "-y"}
SSH_FORWARD_OPTIONS = {"-L", "-R", "-D"}


def normalize_ssh_command(command: str) -> list[str]:
    """Keep connection options while removing provider-added tunnels and remote commands."""
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError as exc:
        raise FacadeError(f"Invalid SSH command: {exc}") from exc
    if not tokens or Path(tokens[0]).name not in {"ssh", "ssh.exe"}:
        raise FacadeError("Connection must be a complete ssh command.")

    result = [tokens[0]]
    destination_seen = False
    i = 1
    while i < len(tokens):
        token = tokens[i]
        prefix = token[:2]
        if prefix in SSH_FORWARD_OPTIONS:
            i += 1 if len(token) > 2 else 2
            continue
        if token in {"-N", "-f"}:
            i += 1
            continue
        if destination_seen:
            raise FacadeError(
                f"Unexpected text after SSH destination: {token!r}. Configure a connection command, not a remote shell command."
            )
        if token in SSH_OPTIONS_WITH_VALUE:
            if i + 1 >= len(tokens):
                raise FacadeError(f"SSH option {token} is missing its value.")
            result.extend([token, tokens[i + 1]])
            i += 2
            continue
        if prefix in SSH_OPTIONS_WITH_VALUE and len(token) > 2:
            result.append(token)
            i += 1
            continue
        if token in SSH_OPTIONS_NO_VALUE or (token.startswith("-v") and set(token[1:]) == {"v"}):
            if token not in {"-t", "-T"}:
                result.append(token)
            i += 1
            continue
        if token.startswith("-"):
            raise FacadeError(f"Unsupported SSH option in connection command: {token}")
        result.append(token)
        destination_seen = True
        i += 1

    if not destination_seen:
        raise FacadeError("SSH command does not contain a destination such as root@host.")
    result.insert(1, "-T")
    return result


class SSHTransport:
    def __init__(self, profile: dict[str, Any]):
        self.ssh = normalize_ssh_command(str(profile["ssh"]))
        self.port = int(profile.get("backend_port", DEFAULT_PORT))

    def _run(self, remote_parts: list[str], body: bytes | None = None, timeout: int = 120) -> bytes:
        remote_command = shlex.join(remote_parts)
        try:
            proc = subprocess.run(
                self.ssh + [remote_command],
                input=body,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise FacadeError("ssh is not installed or is not on PATH.") from exc
        except subprocess.TimeoutExpired as exc:
            raise FacadeError(f"Remote request exceeded {timeout} seconds.") from exc
        if proc.returncode != 0:
            detail = (proc.stdout + b"\n" + proc.stderr).decode("utf-8", errors="replace").strip()
            raise FacadeError(detail or f"SSH request failed with exit code {proc.returncode}.")
        return proc.stdout

    def _run_upload(self, remote_parts: list[str], source: Path, timeout: int = 900) -> bytes:
        remote_command = shlex.join(remote_parts)
        try:
            with source.open("rb") as stream:
                proc = subprocess.run(
                    self.ssh + [remote_command],
                    stdin=stream,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=timeout,
                    check=False,
                )
        except FileNotFoundError as exc:
            raise FacadeError("ssh is not installed or is not on PATH.") from exc
        except subprocess.TimeoutExpired as exc:
            raise FacadeError(f"Remote upload exceeded {timeout} seconds.") from exc
        if proc.returncode != 0:
            detail = (proc.stdout + b"\n" + proc.stderr).decode("utf-8", errors="replace").strip()
            raise FacadeError(detail or f"SSH upload failed with exit code {proc.returncode}.")
        return proc.stdout

    def request(self, method: str, path: str, payload: Any | None = None, timeout: int = 120) -> Any:
        if not path.startswith("/") or "://" in path:
            raise FacadeError("Client paths must target the Facade loopback API.")
        parts = [
            "curl", "--silent", "--show-error", "--fail-with-body",
            "--request", method.upper(),
        ]
        body = None
        if payload is not None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            parts += ["--header", "Content-Type: application/json", "--data-binary", "@-"]
        parts.append(f"http://127.0.0.1:{self.port}{path}")
        raw = self._run(parts, body=body, timeout=timeout)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise FacadeError(f"Facade returned non-JSON data for {path}: {raw[:300]!r}") from exc

    def upload(self, path: str, local_file: Path, fields: dict[str, str] | None = None, timeout: int = 900) -> Any:
        if not local_file.is_file():
            raise FacadeError(f"Local file not found: {local_file}")
        parts = ["curl", "--silent", "--show-error", "--fail-with-body", "--request", "POST"]
        for key, value in (fields or {}).items():
            parts += ["--form-string", f"{key}={value}"]
        safe_name = local_file.name.replace('"', "_").replace("\n", "_").replace("\r", "_")
        parts += ["--form", f'file=@-;filename="{safe_name}"', f"http://127.0.0.1:{self.port}{path}"]
        raw = self._run_upload(parts, local_file, timeout=timeout)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise FacadeError(f"Facade returned non-JSON upload data: {raw[:300]!r}") from exc

    def download(self, path: str, destination: Path, timeout: int = 900) -> Path:
        if not path.startswith("/") or "://" in path:
            raise FacadeError("Downloads must use a Facade media path.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = destination.with_suffix(destination.suffix + ".part")
        remote_command = shlex.join(
            ["curl", "--silent", "--show-error", "--fail-with-body", f"http://127.0.0.1:{self.port}{path}"]
        )
        try:
            with tmp.open("wb") as output:
                proc = subprocess.run(
                    self.ssh + [remote_command],
                    stdout=output,
                    stderr=subprocess.PIPE,
                    timeout=timeout,
                    check=False,
                )
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            tmp.unlink(missing_ok=True)
            raise FacadeError(f"Media download failed: {exc}") from exc
        if proc.returncode != 0:
            tmp.unlink(missing_ok=True)
            detail = proc.stderr.decode("utf-8", errors="replace").strip()
            raise FacadeError(detail or f"Media download failed with exit code {proc.returncode}.")
        os.replace(tmp, destination)
        return destination


class FacadeClient:
    def __init__(self, transport: SSHTransport):
        self.transport = transport

    def get(self, path: str) -> Any:
        return self.transport.request("GET", path)

    def post(self, path: str, payload: Any | None = None, timeout: int = 120) -> Any:
        return self.transport.request("POST", path, payload, timeout=timeout)

    def patch(self, path: str, payload: Any) -> Any:
        return self.transport.request("PATCH", path, payload)

    def projects(self) -> list[dict[str, Any]]:
        return self.get("/api/projects")

    def resolve_project(self, value: str) -> dict[str, Any]:
        projects = self.projects()
        direct = next((item for item in projects if item.get("id") == value), None)
        if direct:
            return direct
        matches = [item for item in projects if str(item.get("name", "")).casefold() == value.casefold()]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            ids = ", ".join(str(item["id"]) for item in matches)
            raise FacadeError(f"Project name {value!r} is ambiguous. Use one of these IDs: {ids}")
        raise FacadeError(f"Project not found: {value}")

    @staticmethod
    def resolve_assets(project: dict[str, Any], values: list[str], kind: str) -> list[str]:
        assets = [item for item in project.get("assets", []) if item.get("kind") == kind]
        result: list[str] = []
        for value in values:
            direct = next((item for item in assets if item.get("id") == value), None)
            if direct:
                result.append(str(direct["id"]))
                continue
            matches = [
                item for item in assets
                if value.casefold() in {str(item.get("role", "")).casefold(), str(item.get("name", "")).casefold()}
            ]
            if len(matches) == 1:
                result.append(str(matches[0]["id"]))
            elif len(matches) > 1:
                raise FacadeError(f"Reference {value!r} is ambiguous; use its asset ID.")
            else:
                raise FacadeError(f"No {kind} reference matches {value!r}.")
        return result

    def resolve_lora(self, value: str, status: dict[str, Any] | None = None) -> str:
        if not value:
            return ""
        status = status or self.get("/api/system/status")
        for entry in status.get("lora_catalog", []):
            if value.casefold() in {
                str(entry.get("common_name", "")).casefold(),
                str(entry.get("filename", "")).casefold(),
            }:
                return str(entry["filename"])
        raise FacadeError(f"Unknown LoRA {value!r}. Run `facade loras` and use a catalog common name.")


def negotiate_capabilities(client: FacadeClient) -> dict[str, Any]:
    """Negotiate with current servers and safely recognize pre-protocol Facade releases."""
    try:
        return client.get("/api/agent/v1/capabilities")
    except FacadeError as protocol_error:
        # The first public containers predate the manifest endpoint, but already
        # expose the exact project/asset/render API used by this client.
        try:
            status = client.get("/api/system/status")
        except FacadeError:
            raise protocol_error
        return {
            "protocol": "facade-agent",
            "protocol_version": 1,
            "minimum_client_version": "0.1.0",
            "server_declared": False,
            "compatibility": "legacy Facade API inferred from /api/system/status",
            "features": {
                "projects": True,
                "references": True,
                "soundtrack_upload": True,
                "normal_multi_take": True,
                "yolo_continuous_chain": True,
                "lora_catalog": "lora_catalog" in status,
                "take_review_and_approval": True,
            },
        }


def _profile(args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    config = _load_config()
    name = getattr(args, "profile", None) or config.get("active_profile")
    if not name:
        raise FacadeError("No active deployment. Run `facade connect NAME --ssh 'ssh ...'` first.")
    profile = config.get("profiles", {}).get(name)
    if not profile:
        raise FacadeError(f"Unknown deployment profile: {name}")
    return str(name), profile


def _client(args: argparse.Namespace) -> FacadeClient:
    _, profile = _profile(args)
    return FacadeClient(SSHTransport(profile))


def _read_json(path: str) -> dict[str, Any]:
    if path == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(path).read_text(encoding="utf-8")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise FacadeError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise FacadeError("Job document must be a JSON object.")
    return value


def _emit(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def _shot_by_id(project: dict[str, Any], shot_id: str) -> dict[str, Any]:
    shot = next((item for item in project.get("shots", []) if item.get("id") == shot_id), None)
    if not shot:
        raise FacadeError(f"Shot not found: {shot_id}")
    return shot


def _latest_approved(project: dict[str, Any]) -> tuple[str, str] | None:
    for shot in sorted(project.get("shots", []), key=lambda item: item.get("index", 0), reverse=True):
        if shot.get("approved_take_id"):
            return str(shot["id"]), str(shot["approved_take_id"])
    return None


def submit_normal(client: FacadeClient, job: dict[str, Any]) -> dict[str, Any]:
    project = client.resolve_project(str(job.get("project", "")))
    spec = job.get("shot") if isinstance(job.get("shot"), dict) else job
    idea = str(spec.get("prompt") or spec.get("idea") or "").strip()
    if not idea:
        raise FacadeError("Normal job requires shot.prompt.")
    mode = str(spec.get("mode", "cut"))
    if mode not in {"cut", "continue"}:
        raise FacadeError("shot.mode must be cut or continue.")
    parent_shot_id = spec.get("parent_shot_id")
    parent_take_id = spec.get("parent_take_id")
    if mode == "continue" and not (parent_shot_id and parent_take_id):
        latest = _latest_approved(project)
        if not latest:
            raise FacadeError("Continuation requested, but this project has no approved take to continue.")
        parent_shot_id, parent_take_id = latest

    created = client.post(
        f"/api/projects/{project['id']}/shots",
        {
            "title": spec.get("title"),
            "start_sec": spec.get("start_sec"),
            "duration_sec": float(spec.get("duration_sec", 12)),
            "mode": mode,
            "parent_shot_id": parent_shot_id,
            "parent_take_id": parent_take_id,
            "overlap_frames": int(spec.get("overlap_frames", 39)),
        },
    )
    shot = created["shots"][-1]
    picture_ids = client.resolve_assets(created, list(spec.get("references", [])), "picture")
    audio_ids = client.resolve_assets(created, list(spec.get("audio_references", [])), "audio")
    status = client.get("/api/system/status")
    lora_specs = list(spec.get("loras", []))
    if spec.get("lora"):
        lora_specs.append({"name": spec["lora"], "strength": spec.get("lora_strength", 1.0)})
    loras = []
    for item in lora_specs:
        if isinstance(item, str):
            item = {"name": item}
        loras.append({
            "name": client.resolve_lora(str(item.get("name", "")), status),
            "strength": float(item.get("strength", 1.0)),
            "enabled": bool(item.get("enabled", True)),
        })

    shot.update({
        "megapixels": float(spec.get("megapixels", shot["megapixels"])),
        "aspect_ratio": str(spec.get("aspect_ratio", shot["aspect_ratio"])),
        "steps": int(spec.get("steps", shot["steps"])),
        "picture_asset_ids": picture_ids,
        "audio_asset_ids": audio_ids,
        "use_album_slice": bool(spec.get("use_soundtrack", True)),
        "loras": loras,
    })
    if bool(spec.get("rewrite", True)):
        asset_map = {item["id"]: item for item in created.get("assets", [])}
        rewritten = client.post(
            "/api/prompt/rewrite",
            {
                "project_id": project["id"],
                "idea": idea,
                "duration_sec": shot["duration_sec"],
                "aspect_ratio": shot["aspect_ratio"],
                "mode": mode,
                "overlap_frames": shot["overlap_frames"],
                "picture_roles": [asset_map[item].get("role") or asset_map[item].get("name") for item in picture_ids],
                "picture_asset_ids": picture_ids,
                "audio_roles": [asset_map[item].get("role") or asset_map[item].get("name") for item in audio_ids],
                "lora_names": [item["name"] for item in loras if item["enabled"]],
            },
            timeout=900,
        )
        shot["sections"] = rewritten["sections"]
        shot["raw_prompt"] = rewritten["compiled_prompt"]
    else:
        shot["raw_prompt"] = idea
    updated = client.patch(f"/api/projects/{project['id']}/shots/{shot['id']}", shot)
    queued = client.post(
        f"/api/projects/{project['id']}/shots/{shot['id']}/render",
        {"num_takes": int(job.get("takes", project.get("takes_per_render", 4))), "base_seed": job.get("base_seed")},
    )
    return {
        "accepted": True,
        "mode": "normal",
        "project_id": project["id"],
        "shot_id": shot["id"],
        "takes": _shot_by_id(queued, shot["id"])["takes"],
        "expected_minutes_per_take": "10-20",
        "next": f"facade watch --project {project['id']}",
    }


def submit_yolo(client: FacadeClient, job: dict[str, Any]) -> dict[str, Any]:
    project = client.resolve_project(str(job.get("project", "")))
    shots = job.get("shots")
    if not isinstance(shots, list) or not shots:
        raise FacadeError("YOLO job requires a non-empty shots array.")
    status = client.get("/api/system/status")
    payload_shots = []
    for index, item in enumerate(shots, start=1):
        if not isinstance(item, dict):
            raise FacadeError(f"YOLO shot {index} must be an object.")
        idea = str(item.get("prompt") or item.get("idea") or "").strip()
        if not idea:
            raise FacadeError(f"YOLO shot {index} has no prompt.")
        lora_name = ""
        if item.get("lora"):
            lora_name = client.resolve_lora(str(item["lora"]), status)
        payload_shots.append({
            "title": item.get("title"),
            "idea": idea,
            "duration_sec": float(item.get("duration_sec", job.get("duration_sec", 12))),
            "lora_name": lora_name,
            "lora_strength": float(item.get("lora_strength", 1.0)),
            "picture_asset_ids": client.resolve_assets(project, list(item.get("references", [])), "picture"),
            "audio_asset_ids": client.resolve_assets(project, list(item.get("audio_references", [])), "audio"),
        })
    queued = client.post(
        f"/api/projects/{project['id']}/yolo-run",
        {
            "shots": payload_shots,
            "megapixels": float(job.get("megapixels", 0.6)),
            "aspect_ratio": str(job.get("aspect_ratio", "16:9 (Widescreen)")),
            "steps": int(job.get("steps", 8)),
            "overlap_frames": int(job.get("overlap_frames", 39)),
            "use_album_slice": bool(job.get("use_soundtrack", True)),
            "auto_assemble": bool(job.get("auto_assemble", True)),
        },
    )
    batch = next((item.get("yolo_batch_id") for item in reversed(queued["shots"]) if item.get("yolo_batch_id")), None)
    batch_shots = [item for item in queued["shots"] if item.get("yolo_batch_id") == batch]
    return {
        "accepted": True,
        "mode": "yolo",
        "project_id": project["id"],
        "batch_id": batch,
        "shot_ids": [item["id"] for item in batch_shots],
        "shot_count": len(batch_shots),
        "expected_minutes_per_shot": "10-20",
        "next": f"facade watch --project {project['id']}",
    }


def command_connect(args: argparse.Namespace) -> Any:
    normalized = normalize_ssh_command(args.ssh)
    config = _load_config()
    config.setdefault("profiles", {})[args.name] = {
        "ssh": args.ssh,
        "backend_port": args.backend_port,
        "normalized_preview": shlex.join(normalized),
    }
    if args.activate or not config.get("active_profile"):
        config["active_profile"] = args.name
    _save_config(config)
    result = {"saved": True, "profile": args.name, "active": config.get("active_profile") == args.name}
    if not args.no_check:
        caps = negotiate_capabilities(FacadeClient(SSHTransport(config["profiles"][args.name])))
        result["server"] = caps
    return result


def command_profiles(args: argparse.Namespace) -> Any:
    config = _load_config()
    return {
        "active": config.get("active_profile"),
        "profiles": [
            {"name": name, "backend_port": item.get("backend_port", DEFAULT_PORT), "active": name == config.get("active_profile")}
            for name, item in sorted(config.get("profiles", {}).items())
        ],
    }


def command_use(args: argparse.Namespace) -> Any:
    config = _load_config()
    if args.name not in config.get("profiles", {}):
        raise FacadeError(f"Unknown deployment profile: {args.name}")
    config["active_profile"] = args.name
    _save_config(config)
    return {"active": args.name}


def command_doctor(args: argparse.Namespace) -> Any:
    name, _ = _profile(args)
    client = _client(args)
    caps = negotiate_capabilities(client)
    if int(caps.get("protocol_version", -1)) != PROTOCOL_VERSION:
        raise FacadeError(f"Protocol mismatch: client {PROTOCOL_VERSION}, server {caps.get('protocol_version')}")
    status = client.get("/api/system/status")
    return {
        "ok": bool(status.get("comfy", {}).get("online")),
        "profile": name,
        "client_version": VERSION,
        "protocol_version": caps["protocol_version"],
        "h3": status.get("comfy"),
        "queue_depth": status.get("queue_depth"),
        "active_render": status.get("active_render"),
        "lora_count": len(status.get("lora_catalog", [])),
    }


def command_refresh(args: argparse.Namespace) -> Any:
    """Discard any caller-side inventory and read the active instance again."""
    name, profile = _profile(args)
    client = FacadeClient(SSHTransport(profile))
    capabilities = negotiate_capabilities(client)
    status = client.get("/api/system/status")
    projects = client.projects()
    return {
        "profile": name,
        "connection": {
            "backend_port": profile.get("backend_port", DEFAULT_PORT),
            "ssh": profile.get("ssh", ""),
        },
        "capabilities": capabilities,
        "system": status,
        "projects": projects,
        "inventory": {
            "project_count": len(projects),
            "lora_count": len(status.get("lora_catalog", [])),
            "loras": status.get("lora_catalog", []),
        },
    }


def command_projects(args: argparse.Namespace) -> Any:
    client = _client(args)
    return client.projects()


def command_create_project(args: argparse.Namespace) -> Any:
    return _client(args).post("/api/projects", {"name": args.name})


def command_show(args: argparse.Namespace) -> Any:
    return _client(args).resolve_project(args.project)


def command_configure(args: argparse.Namespace) -> Any:
    client = _client(args)
    project = client.resolve_project(args.project)
    payload: dict[str, Any] = {}
    if args.prompt is not None:
        payload["project_prompt"] = args.prompt
    if args.takes is not None:
        payload["takes_per_render"] = args.takes
    if args.hf_bucket is not None:
        payload["hf_sync_repo"] = args.hf_bucket
        payload["hf_sync_enabled"] = bool(args.hf_bucket)
    return client.patch(f"/api/projects/{project['id']}/settings", payload)


def command_references(args: argparse.Namespace) -> Any:
    project = _client(args).resolve_project(args.project)
    return project.get("assets", [])


def command_upload_reference(args: argparse.Namespace) -> Any:
    client = _client(args)
    project = client.resolve_project(args.project)
    return client.transport.upload(
        f"/api/projects/{project['id']}/assets/upload",
        Path(args.file).expanduser(),
        {"kind": args.kind, "role": args.role},
    )


def command_upload_soundtrack(args: argparse.Namespace) -> Any:
    client = _client(args)
    project = client.resolve_project(args.project)
    return client.transport.upload(
        f"/api/projects/{project['id']}/album",
        Path(args.file).expanduser(),
    )


def command_loras(args: argparse.Namespace) -> Any:
    status = _client(args).get("/api/system/status")
    return status.get("lora_catalog", [])


def command_import_lora(args: argparse.Namespace) -> Any:
    return _client(args).post(
        "/api/loras/download",
        {
            "source": args.source,
            "filename": args.filename,
            "common_name": args.common_name,
            "mandatory_keywords": args.keywords,
        },
        timeout=1800,
    )


def command_submit(args: argparse.Namespace) -> Any:
    job = _read_json(args.job)
    if int(job.get("version", -1)) != 1:
        raise FacadeError("Job version must be 1. Read `facade schema` before submitting.")
    mode = str(job.get("mode", "normal")).casefold()
    client = _client(args)
    if mode == "normal":
        return submit_normal(client, job)
    if mode == "yolo":
        return submit_yolo(client, job)
    raise FacadeError("Job mode must be normal or yolo.")


def _project_snapshot(project: dict[str, Any], system: dict[str, Any]) -> dict[str, Any]:
    shots = []
    for shot in sorted(project.get("shots", []), key=lambda item: item.get("index", 0)):
        shots.append({
            "id": shot["id"],
            "index": shot["index"],
            "title": shot.get("title"),
            "status": shot.get("status"),
            "approved_take_id": shot.get("approved_take_id"),
            "takes": [
                {"id": take["id"], "status": take["status"], "duration_ms": take.get("duration_ms"), "error": take.get("error")}
                for take in shot.get("takes", [])
            ],
        })
    pending = sum(
        1 for shot in project.get("shots", []) for take in shot.get("takes", [])
        if take.get("status") in {"queued", "running"}
    )
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "project_id": project["id"],
        "pending_takes": pending,
        "queue_depth": system.get("queue_depth"),
        "active_render": system.get("active_render"),
        "shots": shots,
        "assembled_video_url": project.get("assembled_video_url"),
    }


def command_watch(args: argparse.Namespace) -> Any:
    client = _client(args)
    resolved = client.resolve_project(args.project)
    deadline = time.monotonic() + args.timeout if args.timeout else None
    last = ""
    while True:
        project = client.get(f"/api/projects/{resolved['id']}")
        system = client.get("/api/system/status")
        snapshot = _project_snapshot(project, system)
        encoded = json.dumps(snapshot, sort_keys=True)
        if encoded != last:
            print(json.dumps(snapshot, ensure_ascii=False), flush=True)
            last = encoded
        active = system.get("active_render", {})
        if snapshot["pending_takes"] == 0 and active.get("project_id") != resolved["id"]:
            return None
        if deadline and time.monotonic() >= deadline:
            raise FacadeError("Watch timeout reached while the project still has pending work.")
        time.sleep(args.interval)


def command_outputs(args: argparse.Namespace) -> Any:
    project = _client(args).resolve_project(args.project)
    outputs = []
    for shot in sorted(project.get("shots", []), key=lambda item: item.get("index", 0)):
        for number, take in enumerate(shot.get("takes", []), start=1):
            outputs.append({
                "shot_id": shot["id"], "shot_index": shot["index"], "shot_title": shot.get("title"),
                "take_number": number, "take_id": take["id"], "status": take["status"],
                "approved": take["id"] == shot.get("approved_take_id"),
                "video_url": take.get("video_url"), "last_frame_url": take.get("last_frame_url"),
                "error": take.get("error"),
            })
    return {"project_id": project["id"], "outputs": outputs, "master": project.get("assembled_video_url")}


def command_fetch(args: argparse.Namespace) -> Any:
    client = _client(args)
    project = client.resolve_project(args.project)
    if args.master:
        media_path = project.get("assembled_video_url")
        if not media_path:
            raise FacadeError("Project has no assembled master.")
        default_name = f"{project['id']}-master.mp4"
    else:
        if not args.shot or not args.take:
            raise FacadeError("Take download requires --shot and --take, or use --master.")
        shot = _shot_by_id(project, args.shot)
        take = next((item for item in shot.get("takes", []) if item.get("id") == args.take), None)
        media_key = "last_frame_url" if args.last_frame else "video_url"
        if not take or not take.get(media_key):
            raise FacadeError("Completed take media not found.")
        media_path = take[media_key]
        suffix = "-last.png" if args.last_frame else ".mp4"
        default_name = f"{project['id']}-{shot['id']}-{take['id']}{suffix}"
    destination = Path(args.output or default_name).expanduser().resolve()
    client.transport.download(str(media_path), destination)
    return {"downloaded": str(destination), "bytes": destination.stat().st_size}


def command_fetch_audio(args: argparse.Namespace) -> Any:
    client = _client(args)
    project = client.resolve_project(args.project)
    shot = _shot_by_id(project, args.shot)
    destination = Path(args.output or f"{project['id']}-{shot['id']}-soundtrack.wav").expanduser().resolve()
    client.transport.download(
        f"/api/projects/{quote(str(project['id']), safe='')}/shots/{quote(str(shot['id']), safe='')}/audio-preview",
        destination,
    )
    return {
        "downloaded": str(destination),
        "bytes": destination.stat().st_size,
        "start_sec": shot.get("start_sec"),
        "duration_sec": shot.get("duration_sec"),
    }


def command_approve(args: argparse.Namespace) -> Any:
    client = _client(args)
    project = client.resolve_project(args.project)
    shot = _shot_by_id(project, args.shot)
    take = next((item for item in shot.get("takes", []) if item.get("id") == args.take), None)
    if not take:
        raise FacadeError(f"Take not found: {args.take}")
    if take.get("status") != "completed":
        raise FacadeError(f"Take {args.take} is {take.get('status')}, not completed.")
    approved = client.post(
        f"/api/projects/{project['id']}/shots/{shot['id']}/approve",
        {"take_id": take["id"]},
    )
    next_shot = None
    if args.advance != "none":
        advanced = client.post(
            f"/api/projects/{project['id']}/shots",
            {
                "title": args.next_title,
                "duration_sec": args.duration,
                "mode": args.advance,
                "parent_shot_id": shot["id"] if args.advance == "continue" else None,
                "parent_take_id": take["id"] if args.advance == "continue" else None,
                "overlap_frames": args.overlap_frames,
            },
        )
        next_shot = advanced["shots"][-1]
    return {"approved": take["id"], "shot_id": shot["id"], "next_shot": next_shot, "project": approved["id"]}


def command_assemble(args: argparse.Namespace) -> Any:
    client = _client(args)
    project = client.resolve_project(args.project)
    return client.post(f"/api/projects/{project['id']}/assemble", timeout=1800)


def command_guide(_args: argparse.Namespace) -> None:
    print((PACKAGE_DIR / "AGENT_GUIDE.md").read_text(encoding="utf-8"))


def command_schema(args: argparse.Namespace) -> Any:
    schema = json.loads((PACKAGE_DIR / "job.schema.json").read_text(encoding="utf-8"))
    if args.example:
        return json.loads((PACKAGE_DIR / "examples" / f"{args.example}.json").read_text(encoding="utf-8"))
    return schema


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="facade", description="SSH-backed Facade Studios agent workstation")
    parser.add_argument("--version", action="version", version=f"facade-agent {VERSION}")
    parser.add_argument("--profile", help="Deployment profile (defaults to the active profile)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("connect", help="Save and verify a Facade deployment")
    p.add_argument("name")
    p.add_argument("--ssh", required=True, help="Complete provider SSH command, quoted as one argument")
    p.add_argument("--backend-port", type=int, default=DEFAULT_PORT)
    p.add_argument("--activate", action="store_true")
    p.add_argument("--no-check", action="store_true")
    p.set_defaults(func=command_connect)
    p = sub.add_parser("profiles", help="List configured deployments")
    p.set_defaults(func=command_profiles)
    p = sub.add_parser("use", help="Select the active deployment")
    p.add_argument("name")
    p.set_defaults(func=command_use)
    p = sub.add_parser("doctor", help="Verify SSH, protocol, H3, queue, and LoRA catalog")
    p.set_defaults(func=command_doctor)
    p = sub.add_parser("refresh", help="Reload capabilities, queue, projects, references, and LoRAs from the active instance")
    p.set_defaults(func=command_refresh)
    p = sub.add_parser("capabilities", help="Read the server's negotiated control surface")
    p.set_defaults(func=lambda a: negotiate_capabilities(_client(a)))

    p = sub.add_parser("projects", help="List projects")
    p.set_defaults(func=command_projects)
    p = sub.add_parser("create-project", help="Create a project")
    p.add_argument("name")
    p.set_defaults(func=command_create_project)
    p = sub.add_parser("show", help="Show one project by ID or exact name")
    p.add_argument("project")
    p.set_defaults(func=command_show)
    p = sub.add_parser("configure", help="Set project-wide direction, takes, or HF backup bucket")
    p.add_argument("project")
    p.add_argument("--prompt")
    p.add_argument("--takes", type=int, choices=range(1, 9))
    p.add_argument("--hf-bucket")
    p.set_defaults(func=command_configure)

    p = sub.add_parser("references", help="List reusable project references")
    p.add_argument("project")
    p.set_defaults(func=command_references)
    p = sub.add_parser("upload-reference", help="Upload a picture, audio, or video reference")
    p.add_argument("project")
    p.add_argument("--kind", required=True, choices=["picture", "audio", "video"])
    p.add_argument("--role", required=True)
    p.add_argument("--file", required=True)
    p.set_defaults(func=command_upload_reference)
    p = sub.add_parser("upload-soundtrack", help="Upload project soundtrack audio (not reference audio)")
    p.add_argument("project")
    p.add_argument("--file", required=True)
    p.set_defaults(func=command_upload_soundtrack)

    p = sub.add_parser("loras", help="List LoRA common names, filenames, and mandatory keywords")
    p.set_defaults(func=command_loras)
    p = sub.add_parser("import-lora", help="Download and catalog a Hugging Face or CivitAI LoRA on the remote instance")
    p.add_argument("--source", required=True, help="CivitAI model/version/download URL or Hugging Face URL")
    p.add_argument("--common-name", required=True)
    p.add_argument("--keywords", default="")
    p.add_argument("--filename")
    p.set_defaults(func=command_import_lora)

    p = sub.add_parser("submit", help="Submit a normal or YOLO JSON job")
    p.add_argument("job", help="JSON filename, or - for stdin")
    p.set_defaults(func=command_submit)
    p = sub.add_parser("watch", help="Poll a project until its queued/running takes finish")
    p.add_argument("--project", required=True)
    p.add_argument("--interval", type=float, default=30.0)
    p.add_argument("--timeout", type=float, default=0.0)
    p.set_defaults(func=command_watch)
    p = sub.add_parser("outputs", help="List every take and its review media")
    p.add_argument("--project", required=True)
    p.set_defaults(func=command_outputs)
    p = sub.add_parser("fetch", help="Download a completed take or assembled master locally")
    p.add_argument("--project", required=True)
    p.add_argument("--shot")
    p.add_argument("--take")
    p.add_argument("--master", action="store_true")
    p.add_argument("--last-frame", action="store_true", help="Download the take's final PNG instead of its video")
    p.add_argument("--output")
    p.set_defaults(func=command_fetch)
    p = sub.add_parser("fetch-audio", help="Download the exact soundtrack slice assigned to a shot")
    p.add_argument("--project", required=True)
    p.add_argument("--shot", required=True)
    p.add_argument("--output")
    p.set_defaults(func=command_fetch_audio)
    p = sub.add_parser("approve", help="Approve a completed take and optionally create the next shot")
    p.add_argument("--project", required=True)
    p.add_argument("--shot", required=True)
    p.add_argument("--take", required=True)
    p.add_argument("--advance", choices=["none", "cut", "continue"], default="none")
    p.add_argument("--next-title")
    p.add_argument("--duration", type=float, default=12.0)
    p.add_argument("--overlap-frames", type=int, default=39)
    p.set_defaults(func=command_approve)
    p = sub.add_parser("assemble", help="Assemble approved takes into the project master")
    p.add_argument("--project", required=True)
    p.set_defaults(func=command_assemble)

    p = sub.add_parser("guide", help="Print the strict operating guide for agents")
    p.set_defaults(func=command_guide)
    p = sub.add_parser("schema", help="Print the job schema or a complete example")
    p.add_argument("--example", choices=["normal", "yolo"])
    p.set_defaults(func=command_schema)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.func(args)
        if result is not None:
            _emit(result)
        return 0
    except (FacadeError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
