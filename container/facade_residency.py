"""Small ComfyUI nodes for Facade's model residency policy."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any


LOGGER = logging.getLogger("facade_residency")
IDLE_SECONDS = max(0.0, float(os.environ.get("H3_PROMPT_REWRITER_IDLE_SEC", "60")))
_timer_lock = threading.Lock()
_eviction_timers: dict[int, threading.Timer] = {}


def _patcher_for_clip(clip: Any) -> Any:
    patcher = getattr(clip, "patcher", None)
    if patcher is None:
        raise RuntimeError("Facade prompt residency expected a Comfy CLIP with a patcher")
    return patcher


def _cancel_timer(patcher: Any) -> None:
    key = id(patcher)
    with _timer_lock:
        timer = _eviction_timers.pop(key, None)
    if timer is not None:
        timer.cancel()


def _evict_patcher(patcher: Any) -> None:
    from comfy import model_management

    key = id(patcher)
    with _timer_lock:
        _eviction_timers.pop(key, None)

    loaded_models = model_management.current_loaded_models
    for loaded_model in list(loaded_models):
        if loaded_model.model is not patcher:
            continue
        try:
            loaded_model.currently_used = False
            loaded_model.model_unload(1e30)
            loaded_models.remove(loaded_model)
            model_management.soft_empty_cache()
            LOGGER.info("Evicted idle Facade prompt-rewriter CLIP after %.1fs", IDLE_SECONDS)
        except Exception:
            LOGGER.exception("Failed to evict idle Facade prompt-rewriter CLIP")
        return


def _schedule_eviction(patcher: Any) -> None:
    _cancel_timer(patcher)
    if IDLE_SECONDS <= 0:
        _evict_patcher(patcher)
        return
    timer = threading.Timer(IDLE_SECONDS, _evict_patcher, args=(patcher,))
    timer.daemon = True
    with _timer_lock:
        _eviction_timers[id(patcher)] = timer
    timer.start()


class FacadePromptResidencyAcquire:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip": ("CLIP",)}}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "acquire"
    CATEGORY = "Facade/residency"

    def acquire(self, clip):
        _cancel_timer(_patcher_for_clip(clip))
        return (clip,)


class FacadePromptResidencyRelease:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"source": ("STRING",), "clip": ("CLIP",)}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "release"
    CATEGORY = "Facade/residency"

    def release(self, source, clip):
        _schedule_eviction(_patcher_for_clip(clip))
        return (source,)


NODE_CLASS_MAPPINGS = {
    "FacadePromptResidencyAcquire": FacadePromptResidencyAcquire,
    "FacadePromptResidencyRelease": FacadePromptResidencyRelease,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FacadePromptResidencyAcquire": "Facade Prompt Rewriter Acquire",
    "FacadePromptResidencyRelease": "Facade Prompt Rewriter Release",
}
