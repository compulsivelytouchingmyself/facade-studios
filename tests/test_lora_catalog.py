from pathlib import Path

from backend.lora_catalog import (
    CatalogEntry,
    mandatory_keywords_for_files,
    read_catalog,
    resolve_common_name,
    split_yolo_lora_directive,
    split_yolo_lora_directives,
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


def test_upsert_can_rename_existing_file_and_replace_persistent_prompt(tmp_path: Path):
    catalog = tmp_path / "LORA_CATALOG.md"
    upsert_catalog_entry(
        catalog,
        CatalogEntry("OldName", "h3_studio/style.safetensors", "old trigger"),
    )

    entries = upsert_catalog_entry(
        catalog,
        CatalogEntry("NewName", "h3_studio/style.safetensors", "exact persistent direction"),
    )

    assert resolve_common_name(entries, "OldName") is None
    renamed = resolve_common_name(entries, "NewName")
    assert renamed is not None
    assert renamed.filename == "h3_studio/style.safetensors"
    assert renamed.mandatory_keywords == "exact persistent direction"


def test_rename_rejects_common_name_owned_by_another_file(tmp_path: Path):
    catalog = tmp_path / "LORA_CATALOG.md"
    upsert_catalog_entry(catalog, CatalogEntry("First", "h3_studio/first.safetensors", "one"))
    upsert_catalog_entry(catalog, CatalogEntry("Second", "h3_studio/second.safetensors", "two"))

    try:
        upsert_catalog_entry(
            catalog,
            CatalogEntry("First", "h3_studio/second.safetensors", "replacement"),
        )
    except ValueError as exc:
        assert "already assigned" in str(exc)
    else:
        raise AssertionError("Expected a common-name conflict")


def test_yolo_directive_uses_last_separator_and_unknown_can_be_skipped():
    prompt, common_name = split_yolo_lora_directive("camera moves/////VelvetMotion")
    assert prompt == "camera moves"
    assert common_name == "VelvetMotion"

    entries = [CatalogEntry("Known", "h3_studio/known.safetensors", "trigger")]
    assert resolve_common_name(entries, "Typo") is None


def test_yolo_directives_support_multiple_comma_separated_loras():
    prompt, names = split_yolo_lora_directives("neon street/////VelvetMotion, neon_noir , velvetmotion, ")
    assert prompt == "neon street"
    assert names == ["VelvetMotion", "neon_noir"]

    prompt_single, single_names = split_yolo_lora_directives("plain prompt")
    assert prompt_single == "plain prompt"
    assert single_names == []
