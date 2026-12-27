import sys
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import app as facade_app
from models import StudioSettings
from hf_bucket_sync import SyncStats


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
    try:
        with patch.object(
            facade_app, "download_tree", return_value=SyncStats(copied=3, skipped=2)
        ) as download:
            result = facade_app._pull_studio_from_hf(settings)

        download.assert_called_once_with(
            "hf://buckets/owner/facade-backup", facade_app.PROJECTS_DIR
        )
        assert result.last_hf_sync_status == (
            "Restored projects from hf://buckets/owner/facade-backup (3 copied, 2 unchanged)"
        )
        assert facade_app.STUDIO_SETTINGS_PATH.is_file()
    finally:
        facade_app.STUDIO_SETTINGS_PATH = original_path
        facade_app.PROJECTS_DIR = original_projects


def test_two_way_studio_sync_uses_safe_two_way_sync_tree(tmp_path: Path):
    original_path = facade_app.STUDIO_SETTINGS_PATH
    original_projects = facade_app.PROJECTS_DIR
    facade_app.STUDIO_SETTINGS_PATH = tmp_path / "studio-settings.json"
    facade_app.PROJECTS_DIR = tmp_path / "projects"
    settings = StudioSettings(hf_sync_repo="owner/facade-backup")
    try:
        with patch.object(
            facade_app,
            "two_way_sync_tree",
            return_value=(SyncStats(copied=2, skipped=1), SyncStats(copied=1, skipped=2)),
        ) as sync_both:
            result = facade_app._two_way_sync_studio_hf(settings)

        sync_both.assert_called_once_with(
            facade_app.PROJECTS_DIR, "hf://buckets/owner/facade-backup"
        )
        assert result.last_hf_sync_status == (
            "Two-way synced with hf://buckets/owner/facade-backup (2 restored, 1 uploaded)"
        )
    finally:
        facade_app.STUDIO_SETTINGS_PATH = original_path
        facade_app.PROJECTS_DIR = original_projects
