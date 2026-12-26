"""Human-readable LoRA catalog and YOLO common-name resolution."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path


COMMON_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
YOLO_LORA_SEPARATOR = "/////"


@dataclass(frozen=True)
class CatalogEntry:
    common_name: str
    filename: str
    mandatory_keywords: str = ""
    default_strength: float = 1.0


def clamp_strength(value: object, default: float = 1.0) -> float:
    """Parse and clamp a LoRA strength value to [0.0, 2.0]."""
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except Exception:
        return default
    if parsed != parsed:  # NaN
        return default
    return round(max(0.0, min(2.0, parsed)), 3)


def validate_common_name(value: str) -> str:
    name = value.strip()
    if not name or not COMMON_NAME_RE.fullmatch(name):
        raise ValueError("Common name may contain only letters, numbers, periods, underscores, and hyphens (no spaces).")
    return name


def split_yolo_lora_directive(line: str) -> tuple[str, str]:
    """Split `prompt/////CommonName`; malformed/empty suffixes remain harmless."""
    prompt, separator, common_name = line.rpartition(YOLO_LORA_SEPARATOR)
    if not separator:
        return line.strip(), ""
    return prompt.strip(), common_name.strip()


def split_yolo_lora_directives(line: str) -> tuple[str, list[str]]:
    """Split `prompt/////LoraA,LoraB,...` into (prompt, deduplicated_common_names)."""
    prompt, raw_suffix = split_yolo_lora_directive(line)
    if not raw_suffix:
        return prompt, []
    names: list[str] = []
    seen: set[str] = set()
    for part in raw_suffix.split(","):
        candidate = part.strip()
        if not candidate:
            continue
        key = candidate.casefold()
        if key not in seen:
            seen.add(key)
            names.append(candidate)
    return prompt, names


def _single_line(value: str) -> str:
    return " ".join(value.replace("|", "\\|").split())


def read_catalog(path: Path) -> list[CatalogEntry]:
    if not path.is_file():
        return []
    entries: list[CatalogEntry] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or line.startswith("|---") or "Common Name" in line:
            continue
        cells = [cell.strip().replace("\\|", "|") for cell in re.split(r"(?<!\\)\|", line)[1:-1]]
        if len(cells) < 3 or len(cells) > 4:
            continue
        common_name, filename, keywords = cells[0], cells[1], cells[2]
        strength = clamp_strength(cells[3], 1.0) if len(cells) == 4 and cells[3] else 1.0
        try:
            common_name = validate_common_name(common_name.strip("`"))
        except ValueError:
            continue
        entries.append(CatalogEntry(common_name, filename.strip("`"), keywords, strength))
    return entries


def write_catalog(path: Path, entries: list[CatalogEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(entries, key=lambda item: item.common_name.casefold())
    lines = [
        "# Facade Studios LoRA Catalog",
        "",
        "This is the human-readable source of truth for LoRA common names and prompt keywords.",
        "Common names contain no spaces and may be used in YOLO shot lists as `prompt/////CommonName`.",
        "",
        "| Common Name | Safetensors File | Mandatory Keywords | Default Strength |",
        "|---|---|---|---|",
    ]
    for entry in ordered:
        strength_str = f"{clamp_strength(entry.default_strength):g}"
        lines.append(
            f"| `{_single_line(entry.common_name)}` | `{_single_line(entry.filename)}` | {_single_line(entry.mandatory_keywords)} | {strength_str} |"
        )
    lines.append("")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, path)


def _derived_common_name(filename: str, used: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(filename).stem).strip("-._") or "Lora"
    candidate = base
    suffix = 2
    while candidate.casefold() in used:
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def _strip_h3_prefix(filename: str) -> str:
    clean = filename.replace("\\", "/").lstrip("/")
    return clean[len("h3_studio/"):] if clean.startswith("h3_studio/") else clean


def sync_catalog(path: Path, loras_root: Path) -> list[CatalogEntry]:
    """Add safe, blank-keyword names for every .safetensors file without duplicating or deleting entries."""
    entries = read_catalog(path)
    known_files: set[str] = set()
    for entry in entries:
        known_files.add(entry.filename.casefold())
        known_files.add(_strip_h3_prefix(entry.filename).casefold())
    used = {entry.common_name.casefold() for entry in entries}
    changed = False
    if loras_root.is_dir():
        for file_path in sorted(loras_root.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() != ".safetensors":
                continue
            filename = file_path.relative_to(loras_root).as_posix()
            if filename.casefold() in known_files or _strip_h3_prefix(filename).casefold() in known_files:
                continue
            common_name = _derived_common_name(filename, used)
            entries.append(CatalogEntry(common_name, filename, ""))
            known_files.add(filename.casefold())
            known_files.add(_strip_h3_prefix(filename).casefold())
            used.add(common_name.casefold())
            changed = True
    if changed or not path.is_file():
        write_catalog(path, entries)
    return entries


def upsert_catalog_entry(path: Path, entry: CatalogEntry) -> list[CatalogEntry]:
    name = validate_common_name(entry.common_name)
    entries = read_catalog(path)
    conflict = next(
        (item for item in entries if item.common_name.casefold() == name.casefold() and item.filename != entry.filename),
        None,
    )
    if conflict:
        raise ValueError(f"Common name {name!r} is already assigned to {conflict.filename}.")
    entries = [
        item for item in entries
        if item.common_name.casefold() != name.casefold() and item.filename.casefold() != entry.filename.casefold()
    ]
    entries.append(
        CatalogEntry(
            name,
            entry.filename,
            _single_line(entry.mandatory_keywords),
            clamp_strength(entry.default_strength),
        )
    )
    write_catalog(path, entries)
    return entries


def resolve_common_name(entries: list[CatalogEntry], common_name: str) -> CatalogEntry | None:
    cleaned = common_name.strip().strip("\"'`;.")
    needle = cleaned.casefold()
    if not needle:
        return None
    exact = next((entry for entry in entries if entry.common_name.casefold() == needle), None)
    if exact:
        return exact
    loose = re.sub(r"[-_.]+", "", needle)
    if loose:
        return next(
            (entry for entry in entries if re.sub(r"[-_.]+", "", entry.common_name.casefold()) == loose),
            None,
        )
    return None


def mandatory_keywords_for_files(entries: list[CatalogEntry], filenames: list[str]) -> str:
    wanted = {name.casefold() for name in filenames}
    values: list[str] = []
    for entry in entries:
        if entry.filename.casefold() in wanted and entry.mandatory_keywords and entry.mandatory_keywords not in values:
            values.append(entry.mandatory_keywords)
    return ", ".join(values)
