"""Model Studio's one task shape: submit, poll, collect.

    POST .../video-synthesis   -> {"output": {"task_id", "task_status"}}
    GET  /api/v1/tasks/<id>    -> {"output": {"task_status", "video_url", "code", "message"}}

Kept apart from ``engine.py`` so the batch loop stays about control flow. The
caller passes its retrying request function, its emit hook and its timing.

Terminal is tested as "the status is not one a job can still leave on its own",
not by listing the ones we expect: a provider that invents a new end state
cannot make the poll run forever.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from .transport import ProviderError, error_message

RequestFn = Callable[..., dict]
EmitFn = Callable[[str], None]

#: Statuses a task can still leave on its own.
LIVE_STATUSES = frozenset({"PENDING", "RUNNING"})


def submit(
    request: RequestFn,
    path: str,
    body: dict,
    *,
    headers: dict[str, str] | None = None,
    emit: EmitFn = lambda _msg: None,
    prefix: str = "",
) -> dict:
    """Submit one task and return its ``output``."""
    data = request("POST", path, body, headers=headers)
    record = data.get("output") or {}
    if not record.get("task_id"):
        raise ProviderError(200, error_message(data) or "Alibaba accepted the request but returned no task_id")
    emit(f"{prefix} 🧾 Task {record['task_id']} accepted ({record.get('task_status') or 'PENDING'})")
    return record


def await_job(
    request: RequestFn,
    job: dict,
    *,
    status_path: str,
    poll_interval: float,
    timeout: float,
    emit: EmitFn = lambda _msg: None,
    prefix: str = "",
) -> dict:
    """Poll until the task is finished; return its ``output``."""
    job_id = str(job["task_id"])
    started = time.monotonic()
    last_status = str(job.get("task_status") or "")
    path = status_path.format(id=job_id)
    while True:
        if timeout and time.monotonic() - started > timeout:
            raise ProviderError(
                0,
                f"Task {job_id} did not finish within {timeout:.0f}s — it keeps "
                f"running at Alibaba; collect it later with GET /{path}",
            )
        if poll_interval:
            time.sleep(poll_interval)
        record = request("GET", path).get("output") or {}
        status = str(record.get("task_status") or "")
        if status != last_status:
            last_status = status
            emit(f"{prefix} ⏳ Task {status}")
        if status in LIVE_STATUSES:
            continue
        if status != "SUCCEEDED":
            detail = ": ".join(str(record[key]) for key in ("code", "message") if record.get(key))
            raise ProviderError(200, f"Task {job_id} ended as {status or 'UNKNOWN'}" + (f" — {detail}" if detail else ""))
        emit(f"{prefix} ✅ Task finished")
        return record


def output_urls(record: dict) -> list[str]:
    """The pictures of a picture answer; else the video, then Kling's watermarked copy and the
    last-frame picture when ``watermark`` and ``return_last_frame`` asked for them."""
    if isinstance(record.get("results"), dict):  # Wan speech to video
        record = record["results"]
    if record.get("choices"):
        # Wan 2.6 answers with one choice per picture.
        return [part["image"] for choice in record["choices"]
                for part in (choice.get("message") or {}).get("content") or [] if part.get("image")]
    if record.get("render_urls"):
        # The poster model's bg_urls are the backgrounds without words; only the posters are kept.
        return list(record["render_urls"])
    if record.get("results"):
        # Wan 2.5 and earlier: one result per picture; a failed one carries no url.
        return [result["url"] for result in record["results"] if result.get("url")]
    if record.get("image_url"):
        return [record["image_url"]]
    if record.get("output_image_url"):
        return [record["output_image_url"]]
    if record.get("output_video_url"):
        return [record["output_video_url"]]
    if not record.get("video_url"):
        return []
    return [str(record[key]) for key in ("video_url", "watermark_video_url", "last_frame_url") if record.get(key)]
