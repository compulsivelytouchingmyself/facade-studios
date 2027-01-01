import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import app
import cast_refs
from models import (AssetItem, CastEntry, CreateProjectRequest, Project, RewritePromptRequest,
                    Shot, ShotSections, UpdateProjectSettingsRequest, YoloRunRequest)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "PROJECTS_DIR", tmp_path)
    p = Project(id="film", name="Film", created_at="", updated_at="", project_prompt="Lighting by @Carl")
    for i in range(15):
        path = tmp_path / f"{i}.png"
        path.touch()
        p.assets.append(AssetItem(id=str(i), kind="picture", name=path.name,
                                  filename=path.name, path=str(path)))
    p.cast = [CastEntry(name="Amber", tag="Amber", description="Auburn hair.", pictures=["2","0","1"]),
              CastEntry(name="Lee", tag="Lee", pictures=["3"])]
    p.cast.extend(CastEntry(name=f"Person {i}", tag=f"P{i}", pictures=[str(i)]) for i in range(4,15))
    app.save_project(p)
    return p


def test_first_mention_and_manual(project):
    binding = cast_refs.resolve(project, "@Lee looks at @Amber. @lee turns.", ["1", "4"])
    assert binding.roles == ["Lee", "Amber", "Amber", "Amber", "4.png"]
    assert [Path(f).stem for f in binding.paths] == ["3", "2", "0", "1", "4"]
    assert "<Subject 2> is referred to as Amber." in binding.idea
    assert "<Picture 4> depicts Amber." in binding.idea
    assert "Auburn hair" in binding.idea and "@" not in binding.idea
    assert "<Subject 1> (Lee) turns." in binding.idea
    assert not cast_refs.resolve(project, "Empty room", []).paths


def test_limits(project):
    assert len(project.cast) > 9
    nine = "@Amber @Lee @P4 @P5 @P6 @P7 @P8"
    assert len(cast_refs.resolve(project, nine, []).paths) == 9
    for bad in (nine + " @P9", "@Unknown"):
        with pytest.raises(HTTPException):
            cast_refs.resolve(project, bad, [])
    with pytest.raises(HTTPException):
        cast_refs.resolve(project, nine, ["9"])
    with pytest.raises(HTTPException):
        cast_refs.validate(project, [project.cast[0], project.cast[0]])
    Path(project.assets[1].path).unlink()
    with pytest.raises(HTTPException):
        cast_refs.resolve(project, "@Amber", [])


def test_rewrite_and_render_order(project, monkeypatch):
    idea = "@Amber follows @Lee"
    writer = AsyncMock(return_value=(ShotSections(detailed_description="They walk."), "mock", "llm"))
    monkeypatch.setattr(app, "rewrite_prompt", writer)
    monkeypatch.setattr(app, "_ensure_prompt_rewriter_ready", AsyncMock())
    result = asyncio.run(app.api_rewrite_prompt(RewritePromptRequest(project_id="film", idea=idea)))
    args = writer.await_args.kwargs
    assert "@Amber" not in args["idea"] and "<Picture 3> depicts Amber" in args["idea"]
    assert "<Picture 4> depicts Lee" in result["compiled_prompt"]
    project.shots = [Shot(id="s", index=1, user_prompt=idea, raw_prompt=result["compiled_prompt"],
                          reference_key=result["reference_key"])]
    app.save_project(project)
    staged = []

    def stage(path, folder):
        staged.append(path)
        if len(staged) == 4:
            raise StopIterationError()
        return path

    class StopIterationError(Exception):
        pass

    monkeypatch.setattr(app, "ensure_h3_engine_ready", AsyncMock())
    monkeypatch.setattr(app, "stage_file_to_comfy_input", stage)
    with pytest.raises(StopIterationError):
        asyncio.run(app._render_single_shot("film", "s"))
    assert staged == args["picture_paths"]
    project.cast[0].pictures.reverse()
    app.save_project(project)
    with pytest.raises(HTTPException):
        asyncio.run(app.queue_shot_render("film", "s", app.RenderShotRequest()))


def test_yolo_before_writer(project, monkeypatch):
    writer = AsyncMock(return_value=(ShotSections(), "prompt", "llm"))
    monkeypatch.setattr(app, "rewrite_prompt", writer)
    monkeypatch.setattr(app, "_ensure_prompt_rewriter_ready", AsyncMock())
    monkeypatch.setattr(app, "_render_single_shot", AsyncMock(return_value=None))
    monkeypatch.setattr(app, "render_queue", AsyncMock())
    req = YoloRunRequest(shots=[{"idea":"@Amber waves at @Lee"}])
    p = asyncio.run(app.queue_yolo_run("film", req))
    asyncio.run(app._run_yolo_batch("film", [p.shots[0].id], False))
    assert writer.await_args.kwargs["picture_roles"] == ["Amber"]*3 + ["Lee"]
    assert "@" not in writer.await_args.kwargs["idea"]
    assert app.load_project("film").shots[0].reference_key


def test_settings_and_scene(project):
    app.update_project_settings("film", UpdateProjectSettingsRequest(cast=project.cast[:1]))
    scene = app.create_project(CreateProjectRequest(name="Return", parent_project_id="film"))
    assert scene.cast == project.cast[:1]
    assert len(scene.assets) == 3
    assert all(Path(a.path).is_file() for a in scene.assets)
