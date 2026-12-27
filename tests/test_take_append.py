import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import app as facade_app
from models import Project, RenderShotRequest, Shot, TakeResult


def test_take_generation_prompt_round_trips_verbatim():
    prompt = (
        "Mandatory LoRA Keywords: cinematic grain, exact face\n\n"
        "subject_definitions:\n<Subject 1> is the woman in <Picture 1>.\n\n"
        "detailed_description:\n[Shot 1] She says: <d>[English] Not yet.</d>"
    )
    take = TakeResult(id="take-debug", seed=123, generation_prompt=prompt)

    restored = TakeResult.model_validate_json(take.model_dump_json())

    assert restored.generation_prompt == prompt


def test_queue_shot_render_appends_instead_of_replacing(tmp_path: Path):
    orig_projects_dir = facade_app.PROJECTS_DIR
    orig_queue = facade_app.render_queue
    facade_app.PROJECTS_DIR = tmp_path
    facade_app.render_queue = asyncio.Queue()
    try:
        existing_take_1 = TakeResult(id="take-1-aaa111", seed=101, status="completed")
        existing_take_2 = TakeResult(id="take-2-bbb222", seed=202, status="failed", error="boom")
        shot = Shot(
            id="shot-1",
            index=1,
            title="Shot 1",
            start_sec=0.0,
            duration_sec=12.0,
            takes=[existing_take_1, existing_take_2],
            approved_take_id="take-1-aaa111",
            status="approved",
        )
        proj = Project(
            id="proj-test",
            name="Test",
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
            shots=[shot],
        )
        facade_app.save_project(proj)

        updated = asyncio.run(
            facade_app.queue_shot_render("proj-test", "shot-1", RenderShotRequest(num_takes=2, base_seed=5000))
        )
        updated_shot = updated.shots[0]
        assert len(updated_shot.takes) == 4
        assert [t.id for t in updated_shot.takes[:2]] == ["take-1-aaa111", "take-2-bbb222"]
        assert updated_shot.takes[0].status == "completed"
        assert updated_shot.takes[1].status == "failed"
        assert updated_shot.takes[2].id.startswith("take-3-")
        assert updated_shot.takes[3].id.startswith("take-4-")
        assert updated_shot.takes[2].status == "queued"
        assert updated_shot.takes[3].status == "queued"
        assert updated_shot.approved_take_id == "take-1-aaa111"
    finally:
        facade_app.PROJECTS_DIR = orig_projects_dir
        facade_app.render_queue = orig_queue


def test_yolo_retry_appends_instead_of_replacing(tmp_path: Path):
    orig_projects_dir = facade_app.PROJECTS_DIR
    orig_queue = facade_app.render_queue
    facade_app.PROJECTS_DIR = tmp_path
    facade_app.render_queue = asyncio.Queue()
    try:
        prev_failed = TakeResult(id="yolo-old111", seed=42, status="failed", error="oom")
        shot = Shot(
            id="shot-y1",
            index=1,
            title="YOLO 1",
            start_sec=0.0,
            duration_sec=12.0,
            yolo_batch_id="batch-1",
            takes=[prev_failed],
            status="failed",
        )
        proj = Project(
            id="proj-yolo",
            name="YOLO Test",
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
            shots=[shot],
        )
        facade_app.save_project(proj)

        updated = asyncio.run(
            facade_app.queue_shot_render("proj-yolo", "shot-y1", RenderShotRequest(num_takes=1, base_seed=999))
        )
        updated_shot = updated.shots[0]
        assert len(updated_shot.takes) == 2
        assert updated_shot.takes[0].id == "yolo-old111"
        assert updated_shot.takes[0].status == "failed"
        assert updated_shot.takes[1].id.startswith("yolo-")
        assert updated_shot.takes[1].status == "queued"
    finally:
        facade_app.PROJECTS_DIR = orig_projects_dir
        facade_app.render_queue = orig_queue


def test_update_shot_preserves_server_takes_and_approval(tmp_path: Path):
    orig_projects_dir = facade_app.PROJECTS_DIR
    facade_app.PROJECTS_DIR = tmp_path
    try:
        server_take = TakeResult(id="take-1-done", seed=77, status="completed", video_url="/media/done.mp4")
        shot = Shot(
            id="shot-s1",
            index=1,
            title="Original",
            takes=[server_take],
            approved_take_id="take-1-done",
            status="approved",
        )
        proj = Project(
            id="proj-preserve",
            name="Preserve",
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
            shots=[shot],
        )
        facade_app.save_project(proj)

        stale_client_shot = Shot(
            id="shot-s1",
            index=1,
            title="Renamed Title",
            takes=[],
            approved_take_id=None,
            status="draft",
        )
        updated = facade_app.update_shot("proj-preserve", "shot-s1", stale_client_shot)
        saved_shot = updated.shots[0]
        assert saved_shot.title == "Renamed Title"
        assert [t.id for t in saved_shot.takes] == ["take-1-done"]
        assert saved_shot.approved_take_id == "take-1-done"
        assert saved_shot.status == "approved"
    finally:
        facade_app.PROJECTS_DIR = orig_projects_dir
