import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import app
from models import Project, Shot, TakeResult


def test_restart_reconciles_root_and_scene(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "PROJECTS_DIR", tmp_path)
    for key in ("film", "film--scene"):
        project = Project(id=key, name="Film", created_at="", updated_at="")
        for i, state in enumerate(("running", "queued", "running")):
            shot = Shot(id=str(i), index=i, status="rendering",
                        takes=[TakeResult(id="new", seed=1, status=state)])
            if i:
                shot.takes.append(TakeResult(id="old", seed=2, status="completed"))
            if i == 2:
                shot.approved_take_id = "old"
            project.shots.append(shot)
        app.save_project(project)
    app._recover_interrupted_renders()
    for key in ("film", "film--scene"):
        shots = app.load_project(key).shots
        assert [s.status for s in shots] == ["failed", "ready", "approved"]
        assert all(s.takes[0].status == "failed" and "restarted" in s.takes[0].error for s in shots)
        assert shots[2].takes[1].status == "completed"
    monkeypatch.setattr(app, "save_project", lambda p: writes.append(p))
    writes = []
    app._recover_interrupted_renders()
    assert not writes
