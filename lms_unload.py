"""Unloading LM Studio models and confirming the VRAM is actually free.

Kept free of the ``lmstudio`` SDK (every entry point takes a duck-typed client
or handle) so it stays unit-testable, in line with the rest of the non-node
modules.

Three things make this more involved than calling ``handle.unload()``:

* A loaded model answers to two different names. The *instance identifier* is
  what it was served with (``lms load --identifier prompt-gen``); the *model
  key* is the repo path (``publisher/repo``). SDK handles carry only the
  identifier; the key costs a ``get_info()`` call.
* LM Studio frees VRAM asynchronously. Returning as soon as the unload is
  *requested* means the next ComfyUI node sizes its allocations against memory
  that has not been released yet - which is the whole reason the node offers to
  unload in the first place.
* LM Studio resolves the requested name against model keys too, oldest instance
  first. With another instance of the same model loaded earlier, a request for
  ours frees that one instead, so the request has to be repeated.
"""
import time
from typing import List, Optional

__all__ = ["alias_model_key", "list_loaded_llms", "unload_llm_instances"]


def alias_model_key(handle) -> Optional[str]:
    """Model key of a handle served under an alias, or None if it is not one.

    An alias (``lms load --identifier``, or LM Studio's own ``name:2``) stops
    resolving once unloaded. A key, a ``key@quant`` variant and a repo path all
    JIT-load again, so they return None. Never raises: this only feeds a hint.
    """
    try:
        info = handle.get_info()
        name = handle.identifier.split("@")[0].lower()
        if name == info.model_key.split("@")[0].lower() or name in info.path.lower():
            return None
        return info.model_key
    except Exception:
        return None


def list_loaded_llms(client) -> List:
    """Return the currently loaded LLM handles, tolerating SDK naming drift."""
    for attr in ("list_loaded", "listLoaded"):
        lister = getattr(client.llm, attr, None)
        if callable(lister):
            return list(lister())
    raise AttributeError("LM Studio SDK exposes no list_loaded() on client.llm")


def unload_llm_instances(
    client,
    wanted: List[Optional[str]],
    lines: List[str],
    timeout: float = 20.0,
    poll_interval: float = 0.25,
) -> None:
    """Unload the named instances and wait until LM Studio reports them gone.

    Matching is done against *already loaded* instances rather than by calling
    ``client.llm.model(id)``, which would JIT-load a model just to unload it.

    Diagnostics are appended to ``lines``; nothing here raises, because a failed
    unload must not turn an otherwise successful generation into a node error.
    """
    targets = {name for name in wanted if name}
    if not targets:
        return

    def _request(handle):
        try:
            handle.unload()
            lines.append(f"[INFO] Unload requested: {handle.identifier}")
        except Exception as e:
            lines.append(f"[WARNING] Failed to unload {handle.identifier}: {e}")

    try:
        loaded = list_loaded_llms(client)
    except Exception as e:
        lines.append(f"[WARNING] Could not enumerate loaded models: {e}")
        return

    matched = [h for h in loaded if h.identifier in targets]
    if not matched:
        lines.append(
            f"[INFO] Nothing to unload; no loaded instance matched {sorted(targets)}"
        )
        return

    others = {h.identifier for h in loaded} - targets
    for handle in matched:
        _request(handle)

    deadline = time.monotonic() + timeout
    while True:
        try:
            loaded = list_loaded_llms(client)
        except Exception as e:
            lines.append(f"[WARNING] Could not verify unload: {e}")
            return
        remaining = [h for h in loaded if h.identifier in targets]
        if not remaining:
            lines.append("[INFO] LM Studio confirmed all requested models unloaded")
            return
        if time.monotonic() >= deadline:
            lines.append(
                f"[WARNING] Still loaded after {timeout:.0f}s: "
                f"{[h.identifier for h in remaining]} - "
                "VRAM may not be free yet for the next node"
            )
            return
        # Repeat only when a bystander vanished: that is the wrong-instance case.
        # A plain slow unload must not be asked for twice.
        vanished = others - {h.identifier for h in loaded}
        if vanished:
            others -= vanished
            lines.append(
                f"[WARNING] LM Studio unloaded {sorted(vanished)} instead (another "
                "instance of the same model, loaded earlier) - asking again"
            )
            for handle in remaining:
                _request(handle)
        time.sleep(poll_interval)
