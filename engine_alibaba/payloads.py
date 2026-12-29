"""Request-body construction — pure functions, no I/O.

Split out of ``engine.py`` so the mapping from (profile, catalogue entry, input
file) to a provider request is testable on its own.

The rules, all of them learned from a provider rejecting a payload:

* a profile parameter the endpoint does not declare is dropped **with a visible
  warning** — the provider's per-field message is easy to miss in a batch;
* an unset value (``""``, nothing, an empty list) is omitted, never sent: an
  empty ``negative_prompt`` is a different request from no negative prompt;
* media goes to ``input.media`` as ``{type, url}``: the plain pictures are the
  first and last frame, a named slot is its own type; a third plain picture
  refuses loudly rather than being dropped.
"""

from __future__ import annotations

from typing import Any

from .catalog import NON_PAYLOAD_KEYS, PROMPT_KEY, EndpointSpec
from .datatypes import EngineError, InputFile

_TRUE = {"true", "yes", "1", "on"}
_FALSE = {"false", "no", "0", "off"}


def compose_prompt(profile: dict, item: InputFile) -> str:
    """``prompt_prefix`` + the file's prompt + ``prompt_suffix``, trimmed."""
    prefix = profile.get("prompt_prefix", "") or ""
    suffix = profile.get("prompt_suffix", "") or ""
    return f"{prefix}{item.prompt}{suffix}".strip()


def build_input(
    profile: dict,
    spec: EndpointSpec,
    params: dict,
    prompt: str,
    item: InputFile,
) -> tuple[dict, list[str]]:
    """Build the provider's request body for one input file.

    Returns ``{"input", "parameters"}`` and any advisory warnings. Raises
    ``EngineError`` only for a request that cannot be made honestly.
    """
    warnings: list[str] = []
    parameters: dict[str, Any] = {}

    for key, value in params.items():
        if key in NON_PAYLOAD_KEYS or key == PROMPT_KEY:
            continue
        if is_unset(value):
            continue
        if spec.known and not spec.declares(key):
            warnings.append(
                f"{spec.model} does not declare '{key}' — dropped "
                f"(the provider would reject it)"
            )
            continue
        parameters[key] = encode_param(key, value, spec)
    _add_duration(parameters, profile, spec, item, warnings)

    media = _media(item)
    task = parameters.get("reference_task_type")
    if task == "extend" and {entry["type"] for entry in media} != {"reference_video"}:
        raise EngineError(
            f"extend takes a video only: give {item.path.name} a reference_video and no other media"
        )
    if task in ("edit", "extend"):
        parameters["ratio"] = "adaptive"
    if task == "edit":
        parameters["duration"] = -1

    inputs: dict[str, Any] = {}
    if prompt and not spec.prompt_never:
        inputs[PROMPT_KEY] = prompt
    if media:
        inputs["media"] = media
    if not inputs:
        raise EngineError(f"{spec.model} needs a prompt or media, and {item.path.name} has neither")
    return {"input": inputs, "parameters": parameters}, warnings


def _media(item: InputFile) -> list[dict]:
    if len(item.reference_urls) > 2:
        raise EngineError(
            f"{item.path.name} has {len(item.reference_urls)} plain pictures; they are the first and "
            f"last frame, so at most 2 — name the others reference_image"
        )
    media = [{"type": kind, "url": url} for kind, url in zip(("first_frame", "last_frame"), item.reference_urls)]
    for slot, urls in (item.references or {}).items():
        media += [{"type": slot, "url": url} for url in urls]
    return media


def is_unset(value: Any) -> bool:
    """True for a value that means "not set" rather than a real input."""
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    if isinstance(value, (list, dict, tuple)) and not value:
        return True
    return False


def encode_param(key: str, value: Any, spec: EndpointSpec) -> Any:
    """Coerce one scalar parameter to the type its catalogue entry declares."""
    if spec.is_list_param(key) and isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    param_type = spec.param_type(key)
    if param_type == "integer":
        return _to_int(value)
    if param_type == "number":
        return _to_float(value)
    if param_type == "boolean":
        return _to_bool(value)
    if param_type == "text" and not isinstance(value, str):
        return str(value)
    return value


def _add_duration(
    payload: dict, profile: dict, spec: EndpointSpec, item: InputFile, warnings: list[str]
) -> None:
    duration = item.metadata.get("duration")
    if duration is None:
        return
    key = str(profile.get("duration_param_name") or spec.duration_param_name or "duration_seconds")
    if spec.known and not spec.declares(key):
        warnings.append(
            f"{spec.model} takes no '{key}' input — the output keeps the source length"
        )
        return
    payload[key] = encode_param(key, duration, spec)


def _to_int(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return value


def _to_float(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return value


def _to_bool(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    token = str(value).strip().lower()
    if token in _TRUE:
        return True
    if token in _FALSE:
        return False
    return value
