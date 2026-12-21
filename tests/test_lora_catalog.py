from pathlib import Path

from backend.lora_catalog import (
    CatalogEntry,
    mandatory_keywords_for_files,
    read_catalog,
    resolve_common_name,
    split_yolo_lora_directive,
    sync_catalog,
    upsert_catalog_entry,
    validate_common_name,
)


def test_catalog_round_trip_and_keyword_lookup(tmp_path: Path):
    catalog = tmp_path / "LORA_CATALOG.md"
    entries = upsert_catalog_entry(
        catalog,
        CatalogEntry("VelvetMotion", "h3_studio/velvet.safetensors", "velvet motion, slow camera"),
    )

    assert read_catalog(catalog) == entries
    assert resolve_common_name(entries, "velvetmotion").filename == "h3_studio/velvet.safetensors"
    assert mandatory_keywords_for_files(entries, ["h3_studio/velvet.safetensors"]) == "velvet motion, slow camera"
    assert "prompt/////CommonName" in catalog.read_text(encoding="utf-8")


def test_existing_loras_get_safe_unique_common_names(tmp_path: Path):
    (tmp_path / "h3_studio").mkdir()
    (tmp_path / "h3_studio" / "My Style.safetensors").touch()
    (tmp_path / "h3_studio" / "My-Style.safetensors").touch()

    entries = sync_catalog(tmp_path / "LORA_CATALOG.md", tmp_path)

    assert len(entries) == 2
    assert len({entry.common_name.casefold() for entry in entries}) == 2
    assert all(" " not in entry.common_name for entry in entries)


def test_common_name_rejects_invalid_values():
    for name in ["has spaces", "slash/name", "", "five/////slashes"]:
        try:
            validate_common_name(name)
        except ValueError:
            continue
        raise AssertionError(f"Expected {name!r} to be rejected")


def test_yolo_directive_uses_last_separator_and_unknown_can_be_skipped():
    prompt, common_name = split_yolo_lora_directive("camera moves/////VelvetMotion")
    assert prompt == "camera moves"
    assert common_name == "VelvetMotion"

    entries = [CatalogEntry("Known", "h3_studio/known.safetensors", "trigger")]
    assert resolve_common_name(entries, "Typo") is None
