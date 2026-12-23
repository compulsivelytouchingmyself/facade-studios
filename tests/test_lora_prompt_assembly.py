import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import app as app_module  # noqa: E402
from lora_catalog import CatalogEntry  # noqa: E402


def test_lora_keywords_are_prefixed_exactly_after_rewrite(monkeypatch):
    monkeypatch.setattr(
        app_module,
        "_catalog_entries",
        lambda: [
            CatalogEntry("DreamLens", "h3_studio/dream.safetensors", "dream lens, exact face"),
            CatalogEntry("Motion", "h3_studio/motion.safetensors", "smooth arc shot"),
        ],
    )
    rewritten_prompt = "[Shot 1]\nThe fully rewritten video direction."

    result = app_module._with_lora_keywords(
        rewritten_prompt,
        ["h3_studio/dream.safetensors", "h3_studio/motion.safetensors"],
    )

    assert result == (
        "Mandatory LoRA Keywords: dream lens, exact face, smooth arc shot\n\n"
        "[Shot 1]\nThe fully rewritten video direction."
    )


def test_lora_prompt_is_unchanged_when_no_persistent_prompt_exists(monkeypatch):
    monkeypatch.setattr(
        app_module,
        "_catalog_entries",
        lambda: [CatalogEntry("Blank", "h3_studio/blank.safetensors", "")],
    )

    assert app_module._with_lora_keywords("rewritten", ["h3_studio/blank.safetensors"]) == "rewritten"
