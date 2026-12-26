import subprocess
import sys
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import app as facade_app
from models import StudioSettings


def test_studio_settings_exist_without_a_project(tmp_path: Path):
    original_path = facade_app.STUDIO_SETTINGS_PATH
    original_projects = facade_app.PROJECTS_DIR
    facade_app.STUDIO_SETTINGS_PATH = tmp_path / "studio-settings.json"
    facade_app.PROJECTS_DIR = tmp_path / "projects"
    try:
        settings = facade_app.load_studio_settings()
        assert settings.creative_model == "standard"
        assert settings.hf_sync_repo == ""

        settings.hf_sync_repo = "owner/facade-backup"
        settings.creative_model = "abliterated"
        facade_app.save_studio_settings(settings)

        restored = facade_app.load_studio_settings()
        assert restored.hf_sync_repo == "owner/facade-backup"
        assert restored.creative_model == "abliterated"
    finally:
        facade_app.STUDIO_SETTINGS_PATH = original_path
        facade_app.PROJECTS_DIR = original_projects


def test_empty_studio_restore_pulls_directly_into_projects(tmp_path: Path):
    original_path = facade_app.STUDIO_SETTINGS_PATH
    original_projects = facade_app.PROJECTS_DIR
    facade_app.STUDIO_SETTINGS_PATH = tmp_path / "studio-settings.json"
    facade_app.PROJECTS_DIR = tmp_path / "projects"
    settings = StudioSettings(hf_sync_repo="owner/facade-backup")
    completed = subprocess.CompletedProcess([], 0, stdout="ok", stderr="")
    try:
        with patch.object(facade_app.shutil, "which", return_value="hf"), patch.object(
            facade_app.subprocess, "run", return_value=completed
        ) as run:
            result = facade_app._pull_studio_from_hf(settings)

        run.assert_called_once_with(
            ["hf", "sync", "hf://buckets/owner/facade-backup", str(facade_app.PROJECTS_DIR)],
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert result.last_hf_sync_status == "Restored projects from hf://buckets/owner/facade-backup"
        assert facade_app.STUDIO_SETTINGS_PATH.is_file()
    finally:
        facade_app.STUDIO_SETTINGS_PATH = original_path
        facade_app.PROJECTS_DIR = original_projects
