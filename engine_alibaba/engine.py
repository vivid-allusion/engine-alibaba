"""The Engine: one interface, one entry point, no provider knowledge in the
Generator.

``Engine(profile, output_dir, api_key, on_progress)`` and ``run(inputs) ->
list[OutputFile]``. Everything provider-specific lives in the sibling modules;
everything the Generator sees is here.

The shape of a run, per input file:

1. preflight once per batch — endpoint, key, concurrency;
2. per file: build the request from the profile, the catalogue entry and the
   file; submit; poll; download; save;
3. per file: exactly one result per saved file, or one error result that names
   the file it would have written.

What it refuses to do, on purpose: invent a media key, send an undeclared
parameter, treat a provider's empty answer as a success, or keep spending after
an error that will fail every remaining file.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from . import outputs, tasks, transport
from .catalog import Catalog, EndpointSpec, load_catalog
from .datatypes import EngineError, InputFile, OutputFile, ProgressEvent
from .payloads import OLD_WAN_IMAGES, build_input, compose_prompt

DEFAULT_POLL_INTERVAL = 2.0
DEFAULT_TASK_TIMEOUT = 3600.0

SUBMIT_PATH = "api/v1/services/aigc/video-generation/video-synthesis"
KF2V_PATH = "api/v1/services/aigc/image2video/video-synthesis"
DETECT_PATH = "api/v1/services/aigc/image2video/face-detect"
STATUS_PATH = "api/v1/tasks/{id}"
UPLOAD_PATH = "api/v1/uploads"
IMAGE_TASK_PATH = "api/v1/services/aigc/image-generation/generation"
T2I_TASK_PATH = "api/v1/services/aigc/text2image/image-synthesis"
I2I_TASK_PATH = "api/v1/services/aigc/image2image/image-synthesis"
VIRTUALMODEL_PATH = "api/v1/services/aigc/virtualmodel/generation"
SPEECH_PATH = "api/v1/services/audio/tts/SpeechSynthesizer"
IMAGE_PATH = "api/v1/services/aigc/multimodal-generation/generation"

#: HappyWan answers only on the workspace's own address, in the key's region.
REGIONS = ("ap-southeast-1", "cn-beijing", "us-east-1", "ap-northeast-1", "eu-central-1", "cn-hongkong")
DEFAULT_REGION = "eu-central-1"
#: Addresses Alibaba reads as they are; anything else is a local file.
REMOTE_PREFIXES = ("http://", "https://", "oss://", "data:")


class Engine:
    PLATFORM: str = "alibaba"
    PROVIDER_NAME: str = "Alibaba"
    PROVIDER_HOMEPAGE: str = "https://www.alibabacloud.com/help/en/model-studio/"
    API_KEY_ENV_VAR: str = "ALIBABA_API_KEY"
    API_KEY_PATTERN: str = r".+"

    def __init__(
        self,
        profile: dict,
        output_dir: str | Path,
        api_key: str | None = None,
        on_progress: Callable[[str], None] | None = None,
    ):
        self._profile = profile
        self._output_dir = Path(output_dir)
        self._api_key = api_key
        self._on_progress = on_progress
        self._prefix = profile.get("prompt_prefix", "")
        self._suffix = profile.get("prompt_suffix", "")
        self._base_url = str(profile.get("base_url") or profile.get("api_base_url") or "")
        self._poll_interval = _non_negative_float(profile.get("poll_interval"), DEFAULT_POLL_INTERVAL)
        self._task_timeout = _non_negative_float(profile.get("timeout_seconds"), DEFAULT_TASK_TIMEOUT)
        self._concurrency = profile.get("concurrency", 1)
        self._catalog: Catalog = load_catalog()
        self._client_instance: transport.Client | None = None
        self._client_lock = threading.Lock()
        self._consecutive_retryable = 0
        self._counter_lock = threading.Lock()

    # ── entry point ───────────────────────────────────────────────────────

    def run(self, inputs: list[InputFile]) -> list[OutputFile]:
        self._validate_preflight()
        self._output_dir.mkdir(parents=True, exist_ok=True)
        if self._concurrency > 1 and len(inputs) > 1:
            from . import runner

            return runner.run_batch(self, inputs)
        return self._run_serial(inputs)

    def _run_serial(self, inputs: list[InputFile]) -> list[OutputFile]:
        results: list[OutputFile] = []
        total = len(inputs)
        stop = threading.Event()
        for index, item in enumerate(inputs):
            results.extend(self._run_one(index, total, item, stop))
            if stop.is_set():
                break
        return results

    # ── one input file ────────────────────────────────────────────────────

    def _run_one(
        self, index: int, total: int, item: InputFile, stop: threading.Event | None = None
    ) -> list[OutputFile]:
        spec = self._catalog.get(self._profile["endpoint"])
        params = dict(self._profile.get("parameters", {}))
        media_type = self._media_type(spec)

        stem = item.path.stem
        current = index + 1
        prefix = f"[{current}/{total}]"
        rel_dir = str(item.metadata.get("relative_dir", "") or "")
        dest_dir = self._output_dir / rel_dir if rel_dir else self._output_dir
        ext = outputs.default_extension(self._profile, media_type)
        expected = dest_dir / f"{outputs.output_name(stem, index, ext)}"

        delay = float(self._profile.get("delay_between_requests", 0.0))
        if index > 0 and delay > 0:
            time.sleep(delay)

        prompt = compose_prompt(self._profile, item)
        if spec.prompt_required and not prompt:
            self._emit(f"{prefix} Empty prompt after applying prefix/suffix", level="error")
            return [self._error(item, expected, media_type, "Empty prompt after applying prefix/suffix")]

        self._emit(f"{prefix} 📡 Calling {self.PROVIDER_NAME} ({spec.model})...")
        self._emit(f"{prefix} 📝 Markdown: {item.path.name}")

        api_payload: dict | None = None
        check_picture = spec.model == "wan2.2-s2v" and params.pop("check_picture", True)
        try:
            api_payload, warnings = build_input(self._profile, spec, params, prompt, item)
            for warning in warnings:
                self._emit(f"{prefix} ⚠️  {warning}", level="warning")

            if check_picture:
                self._check_picture(api_payload["input"]["image_url"], prefix)

            for holder, key in _addresses(api_payload["input"]):
                if not holder[key].startswith(REMOTE_PREFIXES):
                    holder[key] = self._upload(spec.api_model or spec.model, holder[key], prefix)

            if spec.category == "AUD":
                urls = self._synthesize(api_payload, prefix, spec)
            elif spec.model.startswith(("wan2.7-image", "qwen-image", "z-image")):
                urls = self._generate_images(api_payload, prefix, spec)
            else:
                urls = tasks.output_urls(self._dispatch(api_payload, prefix, spec))
            self._emit(f"{prefix} 📦 Payload: {api_payload}")
            saved = self._save_results(
                urls, media_type, stem, index, prefix, current, total, rel_dir
            )
            if not saved:
                return [
                    self._error(
                        item,
                        expected,
                        media_type,
                        f"No output returned from {self.PROVIDER_NAME}",
                        api_payload=api_payload,
                    )
                ]
            self._reset_breaker()
            return [
                OutputFile(
                    source_path=item.path,
                    path=saved_path,
                    status="ok",
                    media_type=media_type,
                    metadata={"api_payload": api_payload},
                )
                for saved_path in saved
            ]

        except EngineError as exc:
            self._emit(f"{prefix} Error: {exc}", level="error", current=current,
                       total=total, api_payload=api_payload)
            return [self._error(item, expected, media_type, str(exc), api_payload=api_payload)]

        except Exception as exc:  # noqa: BLE001 - classified, then reported per file
            self._emit(f"{prefix} Error: {exc}", level="error", current=current,
                       total=total, api_payload=api_payload)
            output = self._error(item, expected, media_type, str(exc), api_payload=api_payload)
            if transport.is_batch_fatal(exc):
                self._emit(
                    f"{prefix} 🛑 Fatal provider error — aborting batch. "
                    f"Check the key, balance or spend cap. ({exc})",
                    level="error",
                )
                if stop is not None:
                    stop.set()
                return [output]
            if transport.is_retryable(exc):
                count = self._note_retryable()
                circuit_max = int(self._profile.get("circuit_breaker_max", 3))
                if count >= circuit_max:
                    self._emit(
                        f"{prefix} 🛑 Circuit breaker tripped after {count} "
                        f"consecutive temporary failures — aborting batch.",
                        level="error",
                    )
                    if stop is not None:
                        stop.set()
                    return [output]
            else:
                self._reset_breaker()
            return [output]

    # ── provider calls ────────────────────────────────────────────────────

    def _upload(self, model: str, ref: str, prefix: str) -> str:
        """A local file goes to Alibaba's temporary storage, bound to the model that reads it."""
        self._emit(f"{prefix} ⬆️  Uploading {Path(ref).name}...")
        policy = self._make_request(prefix)("GET", UPLOAD_PATH, params={"action": "getPolicy", "model": model})
        return self._client().upload(policy.get("data") or {}, ref)

    def _check_picture(self, picture: str, prefix: str) -> None:
        """Alibaba's own check of a speech-to-video picture; it answers at once and costs a fraction of a cent."""
        headers = {}
        if not picture.startswith(REMOTE_PREFIXES):
            picture = self._upload("wan2.2-s2v-detect", picture, prefix)
            headers["X-DashScope-OssResourceResolve"] = "enable"
        data = self._make_request(prefix, retries=0)(
            "POST", DETECT_PATH, {"model": "wan2.2-s2v-detect", "input": {"image_url": picture}}, headers=headers)
        output = data.get("output") or {}
        if output.get("check_pass") is not True:
            why = " (no person found)" if output.get("humanoid") is False else ""
            raise EngineError(f"Alibaba's check refused the picture{why}")

    def _generate_images(self, payload: dict, prefix: str, spec: EndpointSpec) -> list[str]:
        """The picture models answer in the same call. A resent call can be billed again."""
        data = self._make_request(prefix, retries=0)("POST", IMAGE_PATH, {"model": spec.model, **payload})
        return tasks.output_urls(data.get("output") or {})

    def _synthesize(self, payload: dict, prefix: str, spec: EndpointSpec) -> list[str]:
        """Speech answers in the same call, as a link to the sound. A resent call can be billed again."""
        path = IMAGE_PATH if spec.model == "qwen3-tts-flash" else SPEECH_PATH  # Qwen3-TTS has its own address
        data = self._make_request(prefix, retries=0)("POST", path, {"model": spec.model, **payload})
        url = ((data.get("output") or {}).get("audio") or {}).get("url")
        return [url] if url else []

    def _dispatch(self, payload: dict, prefix: str, spec: EndpointSpec) -> dict:
        """Submit the task, wait for it, return its finished ``output``."""
        headers = {"X-DashScope-Async": "enable"}
        if any(holder[key].startswith("oss://") for holder, key in _addresses(payload["input"])):
            headers["X-DashScope-OssResourceResolve"] = "enable"
        # A resent submit can be a second take, billed again.
        path = IMAGE_TASK_PATH if spec.category == "IMG" else SUBMIT_PATH
        if spec.model.startswith(OLD_WAN_IMAGES):
            path = I2I_TASK_PATH if spec.model.startswith("wan2.5-i2i") else T2I_TASK_PATH
        if spec.model in ("wanx-sketch-to-image-lite", "wanx2.1-imageedit", "wanx-x-painting") or spec.model.startswith("qwen-mt-image") or spec.model == "image-erase-completion":
            path = I2I_TASK_PATH
        if spec.model == "wanx-poster-generation-v1":
            path = T2I_TASK_PATH
        if spec.model in ("wanx-virtualmodel", "virtualmodel-v2"):
            path = VIRTUALMODEL_PATH
        if spec.model.startswith(("wan2.1-kf2v", "wanx2.1-kf2v", "wan2.2-kf2v", "wan2.2-s2v", "wan2.2-animate-", "videoretalk")):
            path = KF2V_PATH
        job = tasks.submit(self._make_request(prefix, retries=0), path, {"model": spec.api_model or spec.model, **payload},
                           headers=headers, emit=self._emit, prefix=prefix)
        return tasks.await_job(
            self._make_request(prefix),
            job,
            status_path=STATUS_PATH,
            poll_interval=self._poll_interval,
            timeout=self._task_timeout,
            emit=self._emit,
            prefix=prefix,
        )

    def _make_request(self, prefix: str, retries: int | None = None) -> Callable[..., dict]:
        """A retrying request function bound to this batch's retry policy."""

        def note(attempt: int, total: int, sleep: float, long_backoff: bool) -> None:
            label = "model unavailable" if long_backoff else "rate limit"
            self._emit(f"{prefix} ⏳ {label}, retry {attempt}/{total} in {sleep:.1f}s")

        def request(
            method: str,
            path: str,
            payload: dict | None = None,
            *,
            headers: dict[str, str] | None = None,
            params: dict[str, str] | None = None,
        ) -> dict:
            return transport.request_with_retry(
                self._client(),
                method,
                path,
                payload,
                headers=headers,
                params=params,
                retries=int(self._profile.get("retry_on_429", 4)) if retries is None else retries,
                base_delay=float(self._profile.get("retry_base_delay", 2.0)),
                on_retry=note,
            )

        return request

    # ── outputs ───────────────────────────────────────────────────────────

    def _save_results(
        self,
        urls: list[str],
        media_type: str,
        stem: str,
        index: int,
        prefix: str,
        current: int,
        total: int,
        rel_dir: str,
    ) -> list[Path]:
        dest_dir = self._output_dir / rel_dir if rel_dir else self._output_dir

        def on_saved(dest: Path) -> None:
            self._emit(
                f"{prefix} 💾 Saved: {dest.name}",
                current=current,
                total=total,
                saved_path=dest,
            )

        return outputs.save_results(
            self._client(),
            dest_dir,
            urls,
            media_type,
            stem,
            index,
            output_format=outputs.requested_format(self._profile, media_type),
            on_download=lambda: self._emit(f"{prefix} ⬇️  Downloading..."),
            on_saved=on_saved,
        )

    def _error(
        self,
        item: InputFile,
        expected: Path,
        media_type: str,
        message: str,
        api_payload: dict | None = None,
    ) -> OutputFile:
        metadata = {"api_payload": api_payload} if api_payload else {}
        return OutputFile(
            source_path=item.path,
            status="error",
            error_msg=message,
            media_type=media_type,
            expected_path=expected,
            metadata=metadata,
        )

    # ── preflight ─────────────────────────────────────────────────────────

    def _validate_preflight(self) -> None:
        if not self._profile.get("endpoint"):
            raise EngineError("Missing or empty 'endpoint' in profile")
        if (
            isinstance(self._concurrency, bool)
            or not isinstance(self._concurrency, int)
            or self._concurrency < 1
        ):
            raise EngineError(
                f"Invalid 'concurrency' in profile: {self._concurrency!r} — "
                "must be a whole number >= 1"
            )
        if not self._resolve_api_key():
            raise EngineError(f"{self.API_KEY_ENV_VAR} not set in environment or .env file")
        if not self._base_url:
            self._base_url = self._workspace_url()

    def _workspace_url(self) -> str:
        params = self._profile.get("parameters") or {}
        workspace = str(params.get("workspace_id") or os.environ.get("ALIBABA_WORKSPACE_ID") or "").strip()
        declared = self._catalog.get(self._profile["endpoint"]).params.get("region") or {}
        fallback = declared.get("default") or DEFAULT_REGION
        region = str(params.get("region") or os.environ.get("ALIBABA_REGION") or fallback).strip()
        if not workspace:
            raise EngineError(
                "No workspace id: set the workspace_id setting or ALIBABA_WORKSPACE_ID. Find it under "
                "https://modelstudio.console.alibabacloud.com/ap-southeast-1/settings/workspace"
            )
        offered = [str(option.get("value")) for option in declared.get("options") or ()]
        if region not in (offered or REGIONS):
            raise EngineError(
                f"Unknown region {region!r} in the region setting or ALIBABA_REGION: use the region your "
                f"workspace and key belong to, one of {', '.join(offered or REGIONS)}"
            )
        return f"https://{workspace}.{region}.maas.aliyuncs.com"

    def _resolve_api_key(self) -> str:
        if self._api_key:
            return self._api_key
        return os.environ.get(self.API_KEY_ENV_VAR, "")

    def _client(self) -> transport.Client:
        with self._client_lock:
            if self._client_instance is None:
                timeout = _positive_float(self._profile.get("http_timeout"), transport.DEFAULT_TIMEOUT)
                self._client_instance = transport.Client(
                    api_key=self._resolve_api_key(), base_url=self._base_url, timeout=timeout
                )
            return self._client_instance

    # ── small state ───────────────────────────────────────────────────────

    def _media_type(self, spec: EndpointSpec | None = None) -> str:
        value = self._profile.get("media_type")
        if value:
            return str(value)
        if spec is not None:
            return {"image": "image", "video": "video", "text": "text", "audio": "audio"}.get(
                spec.kind, "image"
            )
        return "image"

    def _note_retryable(self) -> int:
        with self._counter_lock:
            self._consecutive_retryable += 1
            return self._consecutive_retryable

    def _reset_breaker(self) -> None:
        with self._counter_lock:
            self._consecutive_retryable = 0

    # ── progress ──────────────────────────────────────────────────────────

    def _emit(
        self,
        message: str,
        level: str = "info",
        current: int = 0,
        total: int = 0,
        saved_path: Path | None = None,
        api_payload: dict | None = None,
    ) -> None:
        if self._on_progress:
            self._on_progress(
                ProgressEvent(
                    message=message,
                    level=level,
                    current=current,
                    total=total,
                    saved_path=saved_path,
                    api_payload=api_payload,
                )
            )


def _addresses(inputs: dict) -> list[tuple[dict | list, str | int]]:
    """Where the request input names a file."""
    found = [(entry, "url") for entry in inputs.get("media", []) if "url" in entry]
    found += [(part, "image") for turn in inputs.get("messages", []) for part in turn["content"] if "image" in part]
    found += [(inputs, key) for key in ("audio_url", "base_image_url", "mask_image_url", "background_image_url", "image_url", "mask_url", "foreground_url", "style_ref_url",
                                  "img_url", "first_frame_url", "last_frame_url", "first_clip_url", "last_clip_url", "video_url", "mask_video_url") if key in inputs]
    pictures = inputs.get("ref_images_url", [])
    found += [(pictures, i) for i in range(len(pictures))]
    return found


def _positive_float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _non_negative_float(value: Any, default: float) -> float:
    """Like :func:`_positive_float`, but 0 is a real value (poll immediately)."""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else default
