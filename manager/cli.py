"""Verbose update and process lifecycle commands for Facade Studios."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "frontend"
BACKEND_DIR = ROOT / "backend"
STATE_DIR = Path(os.environ.get("FACADE_MANAGER_STATE_DIR", ROOT / ".facade-manager"))
LOG_DIR = Path(os.environ.get("FACADE_MANAGER_LOG_DIR", STATE_DIR / "logs"))
BACKEND_PID = STATE_DIR / "backend.pid"
FRONTEND_PID = STATE_DIR / "frontend.pid"
DEFAULT_EXTRAS_BUCKET = "hf://buckets/Quantumbraid/h3.lora"
SUPERVISOR_CONF_DIR = Path("/etc/supervisor/conf.d")
CREATIVE_PORT = 8012
H3_UPSCALER_NODE = "MiniMaxH3LatentUpscale2DT8"
H3_CORE_NODE = "MiniMaxH3ReferenceToVideo"


class ManagerError(RuntimeError):
    pass


@dataclass
class RunningState:
    supervisor: bool = False
    backend: bool = False
    frontend: bool = False


def announce(phase: str, message: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] [facade:{phase}] {message}", flush=True)


def command_text(command: Iterable[str]) -> str:
    return " ".join(str(part) for part in command)


def run(
    command: list[str],
    *,
    cwd: Path = ROOT,
    check: bool = True,
    capture: bool = False,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    announce("exec", f"{cwd}$ {command_text(command)}")
    return subprocess.run(
        command,
        cwd=cwd,
        check=check,
        text=True,
        env=env,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )


def captured(command: list[str], *, cwd: Path = ROOT, check: bool = True) -> str:
    result = run(command, cwd=cwd, check=check, capture=True)
    if result.stdout:
        print(result.stdout.rstrip(), flush=True)
    return (result.stdout or "").strip()


def require_checkout() -> None:
    required = [ROOT / ".git", FRONTEND_DIR / "package.json", BACKEND_DIR / "app.py"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise ManagerError(
            "This command must run from a Git source checkout. Missing: " + ", ".join(missing)
            + ". Immutable container instances should be recreated from the latest image instead."
        )


def current_branch() -> str:
    result = subprocess.run(
        ["git", "branch", "--show-current"], cwd=ROOT, text=True, capture_output=True, check=True
    )
    return result.stdout.strip() or "main"


def tracked_changes() -> str:
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    return result.stdout.strip()


def supervisor_available() -> bool:
    if not shutil.which("supervisorctl"):
        return False
    result = subprocess.run(
        ["supervisorctl", "status", "h3-studio"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return "h3-studio" in (result.stdout or "") and "no such process" not in (result.stdout or "").lower()


def read_pid(path: Path) -> int | None:
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        return pid
    except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
        path.unlink(missing_ok=True)
        return None


def root_owned_processes() -> dict[int, str]:
    """Find only Vite/uvicorn processes whose cwd or command points into this checkout."""
    found: dict[int, str] = {}
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return found
    root_text = str(ROOT.resolve())
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
            cwd = str((entry / "cwd").resolve())
        except (FileNotFoundError, PermissionError, OSError):
            continue
        is_app = any(marker in command for marker in ("uvicorn app:app", "vite", "npm run dev", "npm run preview"))
        belongs_here = cwd.startswith(root_text) or root_text in command
        if is_app and belongs_here:
            found[int(entry.name)] = command.strip()
    return found


def process_state() -> RunningState:
    state = RunningState(supervisor=supervisor_available())
    if state.supervisor:
        output = subprocess.run(
            ["supervisorctl", "status", "h3-studio"], text=True, capture_output=True
        ).stdout
        state.backend = "RUNNING" in output
        return state
    processes = root_owned_processes()
    state.backend = bool(read_pid(BACKEND_PID)) or any("uvicorn app:app" in cmd for cmd in processes.values())
    state.frontend = bool(read_pid(FRONTEND_PID)) or any("vite" in cmd for cmd in processes.values())
    return state


def terminate_pids(pids: set[int], label: str) -> None:
    if not pids:
        announce("stop", f"No separately running {label} process found.")
        return
    for pid in sorted(pids):
        announce("stop", f"Sending TERM to {label} PID {pid}.")
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 12
    remaining = set(pids)
    while remaining and time.monotonic() < deadline:
        remaining = {pid for pid in remaining if _pid_exists(pid)}
        if remaining:
            time.sleep(0.25)
    for pid in sorted(remaining):
        announce("stop", f"PID {pid} did not exit; sending KILL.")
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def stop_services() -> RunningState:
    state = process_state()
    if state.supervisor:
        announce("stop", "Supervisor installation detected; stopping h3-studio (backend plus compiled frontend).")
        run(["supervisorctl", "stop", "h3-studio"], check=False)
        return state
    processes = root_owned_processes()
    backend_pids = {pid for pid, cmd in processes.items() if "uvicorn app:app" in cmd}
    frontend_pids = {pid for pid, cmd in processes.items() if "vite" in cmd or "npm run dev" in cmd or "npm run preview" in cmd}
    managed_backend = read_pid(BACKEND_PID)
    managed_frontend = read_pid(FRONTEND_PID)
    if managed_backend:
        backend_pids.add(managed_backend)
    if managed_frontend:
        frontend_pids.add(managed_frontend)
    terminate_pids(frontend_pids, "frontend")
    terminate_pids(backend_pids, "backend")
    BACKEND_PID.unlink(missing_ok=True)
    FRONTEND_PID.unlink(missing_ok=True)
    return state


def comfy_supervisor_programs() -> list[str]:
    """Return every source-install Comfy worker managed by Supervisor."""
    if not shutil.which("supervisorctl"):
        return []
    result = subprocess.run(
        ["supervisorctl", "status"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    programs: list[str] = []
    for line in (result.stdout or "").splitlines():
        name = line.split(maxsplit=1)[0] if line.strip() else ""
        if name == "comfyui-h3" or name.startswith("comfyui-h3-"):
            programs.append(name)
    return programs


def ensure_arm64_torchaudio() -> bool:
    """Install torchaudio via plain pip on ARM64/GB10 when missing; never alter x86_64 pins."""
    if platform.machine().lower() not in {"aarch64", "arm64"}:
        return False
    probe = subprocess.run(
        [sys.executable, "-c", "import torchaudio"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if probe.returncode == 0:
        return False
    announce("comfy", "Installing torchaudio for ARM64/GB10 (required by T8 H3 upscaler).")
    run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "torchaudio"])
    return True


def refresh_h3_comfy_extension() -> bool:
    """Fast-forward the T8 H3 node used by source installations."""
    installed_ta = ensure_arm64_torchaudio()
    comfy_dir = Path(os.environ.get("H3_COMFY_DIR", "/workspace/ComfyUI")).expanduser()
    extension = comfy_dir / "custom_nodes" / "comfyui-minimax-h3-audio-T8"
    if not (extension / ".git").is_dir():
        announce(
            "comfy",
            f"T8 extension is not a mutable Git checkout at {extension}; leaving immutable/container files intact.",
        )
        return installed_ta
    dirty = captured(["git", "status", "--porcelain", "--untracked-files=no"], cwd=extension)
    if dirty:
        raise ManagerError(
            "The T8 H3 custom node has tracked local changes; refusing to overwrite them:\n" + dirty
        )
    announce("comfy", f"Fast-forwarding H3 custom nodes in {extension}.")
    run(["git", "pull", "--ff-only"], cwd=extension)
    requirements = extension / "requirements.txt"
    if requirements.is_file():
        run([sys.executable, "-m", "pip", "install", "-r", str(requirements)])
    return True


def refresh_comfy_core() -> bool:
    """Keep mutable source installs compatible with the current H3 node pack."""
    comfy_dir = Path(os.environ.get("H3_COMFY_DIR", "/workspace/ComfyUI")).expanduser()
    if not (comfy_dir / ".git").is_dir():
        announce("comfy", f"ComfyUI core is immutable at {comfy_dir}; leaving the container-pinned copy intact.")
        return False
    raw_dirty = captured(["git", "status", "--porcelain", "--untracked-files=no"], cwd=comfy_dir)
    dirty_lines = [
        line for line in raw_dirty.splitlines()
        if line.strip() and line.strip() != "D output/_output_images_will_be_put_here"
    ]
    if dirty_lines:
        raise ManagerError("ComfyUI core has tracked local changes; refusing to overwrite them:\n" + "\n".join(dirty_lines))
    announce("comfy", f"Fast-forwarding ComfyUI core in {comfy_dir} before updating its H3 node pack.")
    run(["git", "pull", "--ff-only"], cwd=comfy_dir)
    requirements = comfy_dir / "requirements.txt"
    if requirements.is_file():
        run([sys.executable, "-m", "pip", "install", "-r", str(requirements)])
    return True


def restart_comfy_workers(programs: list[str]) -> None:
    if not programs:
        announce("comfy", "No Supervisor-managed ComfyUI worker was found to restart.")
        return
    announce("comfy", f"Restarting ComfyUI workers: {', '.join(programs)}")
    run(["supervisorctl", "restart", *programs])


def _print_comfy_log_tail(programs: list[str], lines: int = 120) -> None:
    log_root = Path("/workspace/logs")
    for program in programs or ["comfyui-h3"]:
        for suffix in (".err.log", ".log"):
            path = log_root / f"{program}{suffix}"
            if not path.is_file():
                continue
            try:
                content = path.read_text(encoding="utf-8", errors="replace").splitlines()
                announce("comfy-log", f"Last {min(lines, len(content))} lines of {path}:")
                for line in content[-lines:]:
                    print(line, flush=True)
            except OSError as exc:
                announce("comfy-log", f"Could not read {path}: {exc}")


def wait_for_comfy_node(node_name: str = H3_UPSCALER_NODE, timeout: int = 90) -> None:
    announce("comfy", f"Waiting for ComfyUI to register {node_name} on 127.0.0.1:8188.")
    deadline = time.monotonic() + timeout
    last_error = "not ready"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:8188/object_info/{node_name}", timeout=3
            ) as response:
                payload = json.load(response)
            if node_name not in payload:
                raise ValueError(f"response did not contain {node_name}")
            announce("comfy", f"ComfyUI registered {node_name} successfully.")
            return
        except (OSError, ValueError, urllib.error.URLError) as exc:
            last_error = str(exc)
            time.sleep(1)
    raise ManagerError(f"ComfyUI did not register {node_name} within {timeout}s: {last_error}")


def find_node_bin() -> Path:
    """Find Node/npm even when a non-login Vast SSH shell omits NVM from PATH."""
    candidates: list[Path] = []
    nvm_bin = (os.environ.get("NVM_BIN") or "").strip()
    if nvm_bin:
        candidates.append(Path(nvm_bin).expanduser())
    npm_on_path = shutil.which("npm")
    if npm_on_path:
        candidates.append(Path(npm_on_path).resolve().parent)
    for candidate in candidates:
        if (candidate / "node").is_file() and (candidate / "npm").exists():
            return candidate
    for root in (Path("/opt/nvm/versions/node"), Path("/root/.nvm/versions/node")):
        try:
            if not root.is_dir():
                continue
            root_candidates = sorted(root.glob("*/bin"), reverse=True)
        except OSError:
            continue
        for candidate in root_candidates:
            if (candidate / "node").is_file() and (candidate / "npm").exists():
                return candidate
    raise ManagerError("Node/npm were not found in PATH, NVM_BIN, /opt/nvm, or /root/.nvm.")


def install_and_build() -> None:
    announce("backend", "Refreshing Python backend dependencies in the current environment.")
    run([sys.executable, "-m", "pip", "install", "-r", str(BACKEND_DIR / "requirements.txt")])
    announce("frontend", "Installing JavaScript dependencies from GitHub checkout.")
    node_bin = find_node_bin()
    node_env = os.environ.copy()
    node_env["PATH"] = f"{node_bin}{os.pathsep}{node_env.get('PATH', '')}"
    npm = str(node_bin / "npm")
    run([npm, "install", "--no-audit", "--no-fund"], cwd=FRONTEND_DIR, env=node_env)
    announce("frontend", "Building the production React interface.")
    run([npm, "run", "build"], cwd=FRONTEND_DIR, env=node_env)


def reconcile_supervisor_config(conf_dir: Path = SUPERVISOR_CONF_DIR) -> list[Path]:
    """Migrate older source installs to the current Creative Expander endpoint."""
    replacements = {
        conf_dir / "h3-prompt-rewriter.conf": (
            ("--port 8002 ", f"--port {CREATIVE_PORT} "),
        ),
        conf_dir / "h3-studio.conf": (
            ("http://127.0.0.1:8002/v1", f"http://127.0.0.1:{CREATIVE_PORT}/v1"),
        ),
    }
    changed: list[Path] = []
    for path, rules in replacements.items():
        if not path.is_file():
            continue
        original = path.read_text(encoding="utf-8")
        updated = original
        for old, new in rules:
            updated = updated.replace(old, new)
        if updated == original:
            continue
        backup = path.with_suffix(path.suffix + ".pre-creative-8012")
        if not backup.exists():
            shutil.copy2(path, backup)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(updated, encoding="utf-8")
        os.replace(temporary, path)
        changed.append(path)
        announce("migrate", f"Aligned Creative Expander service configuration to port {CREATIVE_PORT}: {path}")

    if changed and shutil.which("supervisorctl"):
        run(["supervisorctl", "reread"], check=False)
        run(["supervisorctl", "update"], check=False)
    return changed


def start_unmanaged(*, separate_frontend: bool = False) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    backend_log = (LOG_DIR / "backend.log").open("ab", buffering=0)
    announce("backend", f"Launching FastAPI on 0.0.0.0:7860; log: {LOG_DIR / 'backend.log'}")
    backend = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"],
        cwd=BACKEND_DIR,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=backend_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    BACKEND_PID.write_text(f"{backend.pid}\n", encoding="utf-8")
    if separate_frontend:
        frontend_log = (LOG_DIR / "frontend.log").open("ab", buffering=0)
        announce("frontend", f"Launching Vite development frontend on 0.0.0.0:5173; log: {LOG_DIR / 'frontend.log'}")
        frontend = subprocess.Popen(
            ["npm", "run", "dev", "--", "--host", "0.0.0.0", "--port", "5173"],
            cwd=FRONTEND_DIR,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=frontend_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        FRONTEND_PID.write_text(f"{frontend.pid}\n", encoding="utf-8")
    else:
        announce("frontend", "Production React build is served by FastAPI on the same port; no redundant frontend daemon is needed.")


def start_services(previous: RunningState | None = None) -> None:
    if supervisor_available() or (previous and previous.supervisor):
        announce("backend", "Starting h3-studio through Supervisor.")
        run(["supervisorctl", "start", "h3-studio"])
        announce("frontend", "Compiled React frontend is now served by h3-studio on port 7860.")
        return
    separate_frontend = bool(previous and previous.frontend) or os.environ.get("FACADE_MANAGER_DEV_FRONTEND") == "1"
    start_unmanaged(separate_frontend=separate_frontend)


def wait_for_health(timeout: int = 90) -> None:
    announce("health", "Waiting for http://127.0.0.1:7860/api/health ...")
    deadline = time.monotonic() + timeout
    last_error = "not ready"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:7860/api/health", timeout=3) as response:
                payload = json.load(response)
            with urllib.request.urlopen("http://127.0.0.1:7860/", timeout=3) as response:
                frontend_html = response.read(4096).decode("utf-8", "replace")
            if "Facade Studios" not in frontend_html and '<div id="root"></div>' not in frontend_html:
                raise ValueError("backend is ready but the compiled frontend shell was not served")
            announce("health", f"Backend and compiled frontend responded successfully: {json.dumps(payload, sort_keys=True)}")
            return
        except (OSError, ValueError, urllib.error.URLError) as exc:
            last_error = str(exc)
            time.sleep(1)
    raise ManagerError(f"Studio did not become healthy within {timeout}s: {last_error}")


def _extras_lora_dir() -> Path:
    data_root = Path(os.environ.get("H3_DATA_ROOT", "/workspace/h3.user.data")).expanduser()
    return Path(os.environ.get("H3_LORA_DIR", str(data_root / "lora"))).expanduser()


def _extras_bucket_uri() -> str:
    raw = (os.environ.get("H3_EXTRAS_BUCKET") or DEFAULT_EXTRAS_BUCKET).strip()
    if raw.startswith("hf://buckets/"):
        return raw.rstrip("/")
    return f"hf://buckets/{raw.lstrip('/')}".rstrip("/")


def sync_extras_bucket() -> None:
    bucket_src = _extras_bucket_uri()
    lora_dir = _extras_lora_dir()
    lora_dir.mkdir(parents=True, exist_ok=True)
    announce("extras", f"Syncing LoRAs from {bucket_src} -> {lora_dir}")
    sys.path.insert(0, str(BACKEND_DIR))
    from hf_bucket_sync import download_tree

    stats = download_tree(bucket_src, lora_dir)
    announce("extras", f"Extras LoRA bucket sync completed ({stats.copied} copied, {stats.skipped} unchanged).")


def update(*, remote: str, branch: str | None, dry_run: bool, extras: bool = False) -> None:
    require_checkout()
    branch = branch or current_branch()
    announce("update", f"Checkout: {ROOT}")
    announce("update", f"Source: {remote}/{branch}")
    dirty = tracked_changes()
    if dirty:
        raise ManagerError("Tracked files have local changes; commit or stash them before updating:\n" + dirty)
    if dry_run:
        msg = "Would fetch GitHub, stop Facade/Vite, fast-forward, install dependencies, build React, relaunch, and health-check."
        if extras:
            msg += f" Would also sync extras from {_extras_bucket_uri()} -> {_extras_lora_dir()}."
        announce("dry-run", msg)
        return

    announce("git", "Fetching the requested GitHub branch before downtime.")
    run(["git", "fetch", remote, branch])
    state = stop_services()
    comfy_programs = comfy_supervisor_programs()
    restarted = False
    comfy_restarted = False
    try:
        announce("git", "Fast-forwarding the working checkout.")
        run(["git", "merge", "--ff-only", f"{remote}/{branch}"])
        install_and_build()
        models_root = Path(os.environ.get("H3_COMFY_DIR", "/workspace/ComfyUI")).expanduser() / "models"
        run([sys.executable, str(BACKEND_DIR / "generation_modes.py"), str(models_root)])
        reconcile_supervisor_config()
        refreshed_core = refresh_comfy_core()
        refreshed_comfy = refresh_h3_comfy_extension()
        if refreshed_core or refreshed_comfy or comfy_programs:
            restart_comfy_workers(comfy_programs)
            comfy_restarted = bool(comfy_programs)
            if comfy_programs:
                try:
                    wait_for_comfy_node(H3_CORE_NODE, timeout=120)
                except ManagerError:
                    _print_comfy_log_tail(comfy_programs)
                    raise
        if extras:
            sync_extras_bucket()
        start_services(state)
        restarted = True
        wait_for_health()
        if comfy_programs:
            try:
                wait_for_comfy_node(H3_UPSCALER_NODE, timeout=10)
            except ManagerError as exc:
                announce("warning", f"Studio is live, but the learned H3 upscaler is unavailable: {exc}")
                _print_comfy_log_tail(comfy_programs)
        revision = captured(["git", "rev-parse", "--short", "HEAD"])
        announce("done", f"Facade Studios is updated to {revision} and running.")
    finally:
        if not restarted:
            announce("recovery", "Update did not reach relaunch; attempting to bring the previous Studio service back.")
            if comfy_programs and not comfy_restarted:
                try:
                    restart_comfy_workers(comfy_programs)
                except Exception as exc:
                    announce("recovery", f"ComfyUI relaunch attempt failed: {exc}")
            try:
                start_services(state)
            except Exception as exc:  # best-effort recovery with visible error
                announce("recovery", f"Relaunch attempt failed: {exc}")


def status() -> None:
    state = process_state()
    revision = "unknown"
    if (ROOT / ".git").exists():
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, capture_output=True)
        revision = result.stdout.strip() or revision
    announce("status", f"revision={revision} supervisor={state.supervisor} backend={state.backend} separate_frontend={state.frontend}")
    if state.backend and not state.frontend:
        announce("status", "Frontend mode: compiled React served by FastAPI.")


def repair_comfy() -> None:
    """Refresh, restart, and prove the H3 Comfy extension independently."""
    programs = comfy_supervisor_programs()
    refresh_comfy_core()
    refresh_h3_comfy_extension()
    restart_comfy_workers(programs)
    if not programs:
        raise ManagerError(
            "No Supervisor-managed comfyui-h3 worker was found. Restart the container or ComfyUI process manually."
        )
    try:
        wait_for_comfy_node()
    except ManagerError:
        _print_comfy_log_tail(programs)
        raise
    announce("done", f"ComfyUI is running with {H3_UPSCALER_NODE} registered.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 -m manager", description="Facade Studios lifecycle manager")
    sub = parser.add_subparsers(dest="command", required=True)
    update_parser = sub.add_parser("update", help="Stop, update from GitHub, rebuild, relaunch, and health-check")
    update_parser.add_argument("--remote", default="origin")
    update_parser.add_argument("--branch")
    update_parser.add_argument("--dry-run", action="store_true")
    update_parser.add_argument(
        "--extras",
        action="store_true",
        help=f"Also sync LoRAs (and LORA_CATALOG.md) from {DEFAULT_EXTRAS_BUCKET} into H3_LORA_DIR",
    )
    sub.add_parser("status", help="Show the managed Studio process state")
    sub.add_parser("repair-comfy", help="Update/restart ComfyUI and verify the official H3 upscaler node")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "update":
            update(remote=args.remote, branch=args.branch, dry_run=args.dry_run, extras=args.extras)
        elif args.command == "status":
            status()
        elif args.command == "repair-comfy":
            repair_comfy()
        return 0
    except (ManagerError, subprocess.CalledProcessError, OSError) as exc:
        announce("error", str(exc))
        return 1
