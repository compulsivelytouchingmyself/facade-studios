"""Resolve per-shot shorthand once, in first-mention order, before H3 sees it."""
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from fastapi import HTTPException
from models import CastEntry, Project, ShotSections
from prompt_rewriter import REFERENCE_TAG as TAG, compile_sections_to_prompt

LIBRARY_ROLE = "__facade_cast__"


def validate(project: Project, entries: list[CastEntry]) -> None:
    available = {a.id for a in project.assets if a.kind == "picture"}
    keys = set()
    for entry in entries:
        key = entry.tag.lower()
        if key in keys or not entry.name.strip():
            raise HTTPException(422, "Give each reference a name and unique tag.")
        keys.add(key)
        if TAG.search(entry.name + " " + entry.description) or re.search(r"<(?:Subject|Picture)\s+\d+>", entry.name + entry.description, re.I):
            raise HTTPException(422, "Use plain names in reference definitions, without nested @tags or fixed picture numbers.")
        if len(set(entry.pictures)) != len(entry.pictures) or not set(entry.pictures) <= available:
            raise HTTPException(422, f"Check missing or duplicate pictures for @{entry.tag}.")


@dataclass
class Binding:
    idea: str
    roles: list[str]
    paths: list[str]
    definitions: list[str]
    key: str

    def finalize(self, sections: ShotSections, compiled: str) -> str:
        if not self.key:
            return compiled
        # Keep grouping intact even if the writer treats each view as a person.
        sections.subject_definitions = "\n".join(self.definitions + [
            line for line in sections.subject_definitions.splitlines()
            if line.lstrip().startswith(("<Audio ", "<Video "))
        ])
        sections.retention_analysis = "\n".join(
            [f"<Subject {n}>: fully_preserved - retain appearance from the assigned pictures."
             for n in range(1, len(self.definitions) + 1)] +
            [line for line in sections.retention_analysis.splitlines()
             if line.lstrip().startswith(("<Audio ", "<Video "))]
        )
        compiled = compile_sections_to_prompt(sections)
        for kind, number in re.findall(r"<(Subject|Picture) (\d+)>", compiled):
            limit = len(self.paths) if kind == "Picture" else len(self.definitions)
            if not 1 <= int(number) <= limit:
                raise HTTPException(422, f"H3 returned an unassigned <{kind} {number}>. Retry rewriting.")
        return compiled


def resolve(project: Project, idea: str, manual: list[str]) -> Binding:
    registry = {entry.tag.lower(): entry for entry in project.cast}
    tags = list(dict.fromkeys(match[1:].lower() for match in TAG.findall(idea)))
    pictures = {a.id: a for a in project.assets if a.kind == "picture"}
    ids: list[str] = []
    roles: list[str] = []
    definitions: list[str] = []

    def add(name, members, description):
        subject = f"<Subject {len(definitions) + 1}>"
        lines = []
        for aid in members:
            if aid in ids:
                raise HTTPException(422, f"Two active references share a picture for {name}.")
            ids.append(aid)
            roles.append(name)
            lines.append(f"<Picture {len(ids)}> depicts {name}.")
        definitions.append(" ".join([f"{subject} is referred to as {name}.", *lines, description.strip()]).strip())

    for tag in tags:
        entry = registry.get(tag)
        if not entry:
            raise HTTPException(422, f"Unknown reference @{tag}. Add it in Project Settings.")
        add(entry.name.strip(), entry.pictures, entry.description)
    for aid in manual:
        if aid not in ids and aid in pictures:
            asset = pictures[aid]
            add(asset.role if asset.role and asset.role != LIBRARY_ROLE else asset.name, [aid], "")
        elif aid not in pictures:
            raise HTTPException(422, "A selected picture is missing. Check the shot references.")
    if len(ids) > 9:
        raise HTTPException(422, f"This shot uses {len(ids)} pictures. Remove {len(ids)-9} to fit nine.")
    paths = []
    for aid in ids:
        if aid not in pictures or not Path(pictures[aid].path).is_file():
            raise HTTPException(422, f"Picture {len(paths)+1} is unavailable. Restore it before rendering.")
        paths.append(pictures[aid].path)

    direction = project.project_prompt.strip()
    if registry:
        direction = TAG.sub(lambda m: registry[m[0][1:].lower()].name
                            if m[0][1:].lower() in registry else m[0][1:], direction)
    key = ""
    if tags:
        key = hashlib.sha256(json.dumps([idea.strip(), ids, definitions, direction]).encode()).hexdigest()
        def expand(match):
            tag = match[0][1:].lower()
            return f"<Subject {tags.index(tag)+1}> ({registry[tag].name.strip()})"
        idea = TAG.sub(expand, idea)
        direction += "\nPreserve these exact subject and picture assignments. Multiple views of one subject share its number.\n" + "\n".join(definitions)
    if direction:
        idea = f"PROJECT-WIDE DIRECTION:\n{direction.strip()}\n\nSHOT REQUEST:\n{idea.strip()}"
    return Binding(idea, roles, paths, definitions, key)
