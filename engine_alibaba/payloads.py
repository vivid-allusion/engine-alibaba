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
  refuses loudly rather than being dropped. The Wan 2.7 models name and order
  their media their own way.
"""

from __future__ import annotations

import base64
import mimetypes
import re
from pathlib import Path
from typing import Any

from .catalog import NON_PAYLOAD_KEYS, PROMPT_KEY, EndpointSpec
from .datatypes import EngineError, InputFile

_TRUE = {"true", "yes", "1", "on"}
_FALSE = {"false", "no", "0", "off"}

#: The picture models of Wan 2.5 and earlier, which speak Alibaba's older task protocol.
OLD_WAN_IMAGES = ("wan2.5-t2i", "wan2.5-i2i", "wan2.2-t2i", "wan2.1-t2i", "wanx2.1-t2i", "wanx2.0-t2i")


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
    if spec.model in ("pixverse/pixverse-v6-t2v", "pixverse/pixverse-v6-r2v", "pixverse/pixverse-c1-r2v", "pixverse/pixverse-c1-t2v"):
        ratio = parameters.pop("ratio", "16:9")
        tier = parameters.pop("resolution", "720P")
        parameters["size"] = _PIXVERSE_SIZES[tier][_PIXVERSE_RATIOS.index(ratio)]
    elif spec.model in ("wan2.6-t2v", "wan2.6-r2v", "wan2.6-r2v-flash"):
        ratio = parameters.pop("ratio", "16:9")
        parameters["size"] = _WAN26_SIZES[parameters.pop("resolution", "1080P")][_WAN26_RATIOS.index(ratio)]
    elif spec.model == "wan2.5-t2v-preview":
        parameters["duration"] = _to_int(parameters.get("duration", 5))
    elif spec.model in ("pixverse/pixverse-v7-t2v", "pixverse/pixverse-v6-max-t2v"):
        parameters["aspect_ratio"] = parameters.pop("ratio", "16:9")
    elif spec.model in ("pixverse/pixverse-v7-r2v", "pixverse/pixverse-v6-r2v-omni"):
        parameters["aspect_ratio"] = parameters.pop("ratio", "16:9")
        parameters["duration"] = _to_int(parameters.get("duration", 5))
        if spec.model == "pixverse/pixverse-v6-r2v-omni" and (item.references or {}).get("reference_video"):
            parameters["duration"] = 0  # Alibaba takes only 0 here: the video lasts as long as the longest clip
    elif spec.model in ("pixverse/pixverse-v5.6-t2v", "pixverse/pixverse-v5.6-it2v", "pixverse/pixverse-v5.6-kf2v", "pixverse/pixverse-v5.6-r2v"):
        tier = parameters.get("resolution", "720P")
        if spec.model in ("pixverse/pixverse-v5.6-t2v", "pixverse/pixverse-v5.6-r2v"):
            ratio = parameters.pop("ratio", "16:9")
            parameters.pop("resolution", None)
            parameters["size"] = (_PIXVERSE_V56_R2V_SIZES if spec.model.endswith("r2v") else _PIXVERSE_V56_SIZES)[tier][_PIXVERSE_RATIOS.index(ratio)]
        parameters["duration"] = _to_int(parameters.get("duration", 5))
        if tier == "1080P" and parameters["duration"] == 10:
            raise EngineError(f"{spec.model} makes 1080P videos of 5 or 8 seconds, not 10: {item.path.name}")
    elif spec.model == "wan2.7-videoedit" and parameters.get("ratio") == "same":
        del parameters["ratio"]

    if spec.model == "pixverse/pixverse-lipsync" and (item.references or {}).get("reference_audio"):
        prompt = ""  # a sound beats the words: they are not sent, so their length does not matter
    # Alibaba cuts a longer prompt without saying so.
    if spec.max_prompt and len(prompt) > spec.max_prompt:
        raise EngineError(f"{spec.model} takes at most {spec.max_prompt} characters; {item.path.name} has {len(prompt)}")

    if spec.category == "AUD":
        if not parameters.get("voice"):
            raise EngineError(f"{spec.model} needs a voice: set the voice setting to a voice ID")
        if spec.model == "qwen3-tts-flash" and len(prompt) > 600:
            raise EngineError(f"{spec.model} takes at most 600 characters; {item.path.name} has {len(prompt)}")
        if "sample_rate" in parameters:
            parameters["sample_rate"] = _to_int(parameters["sample_rate"])
        return {"input": {"text": prompt, **parameters}}, warnings
    if spec.model.startswith(("wan2.7-image", "wan2.6-image", "wan2.6-t2i", "qwen-image", "z-image")):
        return _wan_image_body(spec, parameters, prompt, item), warnings
    if spec.model.startswith(OLD_WAN_IMAGES):
        return _old_wan_image_body(spec, parameters, prompt, item), warnings
    if spec.model == "wanx-sketch-to-image-lite":
        return _sketch_body(spec, parameters, prompt, item), warnings
    if spec.model == "wanx2.1-imageedit":
        return _imageedit_body(spec, parameters, prompt, item), warnings
    if spec.model == "wanx-x-painting":
        return _painting_body(spec, parameters, prompt, item), warnings
    if spec.model in ("wanx-virtualmodel", "virtualmodel-v2"):
        return _virtualmodel_body(spec, parameters, prompt, item), warnings
    if spec.model in ("wan2.1-vace-plus", "wanx2.1-vace-plus"):
        return _vace_body(spec, parameters, prompt, item), warnings
    if spec.model in ("wan2.1-vace-plus-video-edit", "wanx2.1-vace-plus-video-edit"):
        return _vace_edit_body(spec, parameters, prompt, item), warnings
    if spec.model in ("wan2.1-vace-plus-video-outpainting", "wanx2.1-vace-plus-video-outpainting"):
        return _vace_outpaint_body(spec, parameters, prompt, item), warnings
    if spec.model in ("wan2.1-vace-plus-video-extension", "wanx2.1-vace-plus-video-extension"):
        return _vace_extend_body(spec, parameters, prompt, item), warnings
    if spec.model.startswith("qwen-mt-image"):
        return _translate_body(spec, parameters, item), warnings
    if spec.model == "image-erase-completion":
        return _erase_body(spec, parameters, item), warnings
    if spec.model == "wanx-style-repaint-v1":
        return _repaint_body(spec, parameters, item), warnings
    if spec.model == "wanx-poster-generation-v1":
        return _poster_body(spec, parameters, prompt, item), warnings
    if spec.model.startswith("vidu/") and spec.model.endswith("_reference2image"):
        return _vidu_image_body(spec, parameters, prompt, item), warnings
    if spec.model == "kling/kling-v4-long-image-generation":
        return _kling_long_body(spec, parameters, prompt, item), warnings
    if spec.model in ("kling/kling-v3-video-generation", "kling/kling-v3-omni-video-generation"):
        return _kling_video_body(spec, parameters, prompt, item), warnings
    if spec.model in ("kling/kling-v4-image-generation", "kling/kling-v3-image-generation",
                      "kling/kling-v3-omni-image-generation"):
        if spec.model == "kling/kling-v3-image-generation" and len(item.reference_urls) > 1:
            raise EngineError(f"{spec.model} takes at most 1 picture; {item.path.name} has {len(item.reference_urls)}")
        content = [{"text": prompt}, *({"image": ref} for ref in item.reference_urls)]
        return {"input": {"messages": [{"role": "user", "content": content}]}, "parameters": parameters}, warnings

    if spec.model == "video-style-transform":
        return _style_body(spec, parameters, item), warnings
    if spec.model == "pixverse/pixverse-lipsync":
        return _lipsync_body(spec, parameters, prompt, item), warnings
    if spec.model == "pixverse/pixverse-motioncontrol":
        return _motioncontrol_body(spec, parameters, item), warnings
    if spec.model == "pixverse/pixverse-upscale":
        return _upscale_body(spec, parameters, item), warnings
    if spec.model == "wan2.2-s2v":
        return _s2v_body(spec, parameters, item), warnings
    if spec.model.startswith("wan2.2-animate-"):
        return _animate_body(spec, parameters, item), warnings
    if spec.model == "videoretalk":
        return _videoretalk_body(spec, parameters, item), warnings
    if re.match(r"wanx?2\.[12]-(t2v|i2v|kf2v)-", spec.model):
        return _wan21_video_body(spec, parameters, prompt, item), warnings
    if spec.model in ("wan2.5-i2v-preview", "wan2.6-i2v", "wan2.6-i2v-flash"):
        return _wan25_i2v_body(spec, parameters, prompt, item), warnings

    media = _media(spec.model, item)
    task = parameters.get("reference_task_type")
    if task == "extend" and {entry["type"] for entry in media} != {"reference_video"}:
        raise EngineError(
            f"extend takes a video only: give {item.path.name} a reference_video and no other media"
        )
    if task in ("edit", "extend"):
        parameters["ratio"] = "adaptive"
    if task == "edit":
        parameters["duration"] = -1
    if spec.model.endswith("_reference2video"):
        # Alibaba requires a duration from these models.
        parameters.setdefault("duration", 5)

    inputs: dict[str, Any] = {}
    if prompt and not spec.prompt_never:
        inputs[PROMPT_KEY] = prompt
    if spec.model.startswith("wan2.6-r2v"):
        inputs["reference_urls"] = [entry["url"] for entry in media]
        media = []
    if media and spec.model in ("wan2.5-t2v-preview", "wan2.6-t2v", "wan2.7-t2v"):
        inputs["audio_url"] = media.pop()["url"]
    if media:
        inputs["media"] = media
    if not inputs:
        raise EngineError(f"{spec.model} needs a prompt or media, and {item.path.name} has neither")
    if "negative_prompt" in parameters:
        inputs["negative_prompt"] = parameters.pop("negative_prompt")
    return {"input": inputs, "parameters": parameters}, warnings


def _wan_image_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    """The pictures go before the words, as Alibaba reads them; a local file travels inside the request."""
    pictures = item.reference_urls
    if spec.model.startswith(("z-image", "wan2.6-t2i")) and pictures:
        raise EngineError(f"{spec.model} takes words only, no pictures; {item.path.name} has {len(pictures)}")
    if spec.model == "wan2.6-image" and not pictures:
        raise EngineError(f"{spec.model} edits pictures and {item.path.name} has none; words alone go to wan2.6-t2i")
    most = spec.max_images
    if len(pictures) > most:
        raise EngineError(f"{spec.model} takes at most {most} pictures; {item.path.name} has {len(pictures)}")
    if spec.model.startswith("qwen-image"):
        if parameters.get("size") == "auto":
            del parameters["size"]
    elif spec.model.startswith("wan2.6"):
        # Alibaba draws four, and bills four, when n is left out.
        parameters.setdefault("n", 1)
    elif spec.model.startswith("wan2.7"):
        parameters.setdefault("size", "2K")
        if pictures and parameters["size"] == "4K":
            raise EngineError(f"4K is for words only: {item.path.name} has pictures, so pick 1K or 2K")
    content = [{"image": _inline(ref)} for ref in pictures]
    content.append({"text": prompt})
    return {"input": {"messages": [{"role": "user", "content": content}]}, "parameters": parameters}


def _inline(ref: str) -> str:
    if ref.startswith(("http://", "https://", "oss://", "data:")):
        return ref
    mime = mimetypes.guess_type(ref)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(Path(ref).read_bytes()).decode()}"


def _old_wan_image_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    pictures = item.reference_urls
    edits = spec.model.startswith("wan2.5-i2i")
    if not edits and pictures:
        raise EngineError(f"{spec.model} takes words only, no pictures; {item.path.name} has {len(pictures)}")
    if edits and not 1 <= len(pictures) <= spec.max_images:
        raise EngineError(f"{spec.model} takes 1 to {spec.max_images} pictures; {item.path.name} has {len(pictures)}")
    if parameters.get("size") == "auto":
        del parameters["size"]
    # Alibaba draws four, and bills four, when n is left out.
    parameters.setdefault("n", 1)
    inputs: dict[str, Any] = {"prompt": prompt}
    if "negative_prompt" in parameters:
        inputs["negative_prompt"] = parameters.pop("negative_prompt")
    if edits:
        inputs["images"] = [_inline(ref) for ref in pictures]
    return {"input": inputs, "parameters": parameters}


def _sketch_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    pictures = item.reference_urls
    if len(pictures) != 1:
        raise EngineError(f"{spec.model} takes exactly 1 picture, the sketch; {item.path.name} has {len(pictures)}")
    # Alibaba draws four, and bills four, when n is left out.
    parameters.setdefault("n", 1)
    return {"input": {"prompt": prompt, "sketch_image_url": _inline(pictures[0])}, "parameters": parameters}


_IMAGEEDIT_ONLY = {"strength": ("stylization_all", "description_edit"), "top_scale": ("expand",), "bottom_scale": ("expand",),
                   "left_scale": ("expand",), "right_scale": ("expand",), "upscale_factor": ("super_resolution",),
                   "is_sketch": ("doodle",)}


def _imageedit_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    pictures = item.reference_urls
    function = parameters.pop("function", "description_edit")
    masked = function == "description_edit_with_mask"
    if len(pictures) != 1 + masked:
        raise EngineError(f"{spec.model} {function} takes {'2 pictures, the one to edit and the mask' if masked else 'exactly 1 picture, the one to edit'}; "
                          f"{item.path.name} has {len(pictures)}")
    for key, functions in _IMAGEEDIT_ONLY.items():
        if function not in functions:
            parameters.pop(key, None)
    # Alibaba draws four, and bills four, when n is left out.
    parameters.setdefault("n", 1)
    inputs = {"prompt": prompt, "function": function, "base_image_url": pictures[0]}
    if masked:
        inputs["mask_image_url"] = pictures[1]
    return {"input": inputs, "parameters": parameters}


def _painting_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    pictures = item.reference_urls
    if len(pictures) != 2:
        raise EngineError(f"{spec.model} takes exactly 2 pictures, the one to paint into and the mask; {item.path.name} has {len(pictures)}")
    parameters.setdefault("n", 1)
    return {"input": {"prompt": prompt, "base_image_url": pictures[0], "mask_image_url": pictures[1]}, "parameters": parameters}


def _vace_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    pictures = list(item.reference_urls)
    if parameters.pop("function", "image_reference") == "video_repainting":
        clips = (item.references or {}).get("reference_video", [])
        if len(clips) != 1:
            raise EngineError(f"{spec.model} video_repainting takes 1 reference_video; {item.path.name} has {len(clips)}")
        if len(pictures) > 1:
            raise EngineError(f"{spec.model} video_repainting takes at most 1 picture; {item.path.name} has {len(pictures)}")
        for key in ("size", "last_picture_background"):
            parameters.pop(key, None)
        inputs = {"prompt": prompt, "function": "video_repainting", "video_url": clips[0]}
        if pictures:
            inputs["ref_images_url"] = pictures
        return {"input": inputs, "parameters": parameters}
    parameters.pop("control_condition", None)
    parameters.pop("strength", None)
    if not 1 <= len(pictures) <= spec.max_images:
        raise EngineError(f"{spec.model} takes 1 to {spec.max_images} pictures; {item.path.name} has {len(pictures)}")
    roles = ["obj"] * len(pictures)
    if parameters.pop("last_picture_background", False):
        roles[-1] = "bg"
    parameters["obj_or_bg"] = roles
    return {"input": {"prompt": prompt, "function": "image_reference", "ref_images_url": pictures}, "parameters": parameters}


def _vace_edit_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    slots = item.references or {}
    clips, masks, mask_clips, pictures = (slots.get(k, []) for k in ("reference_video", "mask_image", "mask_video", "reference_image"))
    if len(clips) != 1:
        raise EngineError(f"{spec.model} takes 1 reference_video; {item.path.name} has {len(clips)}")
    if len(masks) + len(mask_clips) != 1:
        raise EngineError(f"{spec.model} takes one mask, a mask_image or a mask_video; {item.path.name} has {len(masks)} and {len(mask_clips)}")
    if len(pictures) > 1:
        raise EngineError(f"{spec.model} takes at most 1 reference_image; {item.path.name} has {len(pictures)}")
    inputs = {"prompt": prompt, "function": "video_edit", "video_url": clips[0]}
    frame = parameters.pop("mask_frame_id", 1)
    if masks:
        inputs.update(mask_image_url=masks[0], mask_frame_id=frame)
    else:
        inputs["mask_video_url"] = mask_clips[0]
    if pictures:
        inputs["ref_images_url"] = pictures
    if parameters.get("control_condition") == "none":
        del parameters["control_condition"]
    return {"input": inputs, "parameters": parameters}


def _vace_outpaint_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    clips = (item.references or {}).get("reference_video", [])
    if len(clips) != 1:
        raise EngineError(f"{spec.model} takes 1 reference_video; {item.path.name} has {len(clips)}")
    scales = {k: float(parameters[k]) for k in ("top_scale", "bottom_scale", "left_scale", "right_scale") if k in parameters}
    for key, value in scales.items():
        low, high = spec.params[key]["min"], spec.params[key]["max"]
        if not low <= value <= high:
            raise EngineError(f"{spec.model} takes {key} from {low} to {high}; {item.path.name} has {value}")
    if all(scales.get(k, 1.0) == 1.0 for k in ("top_scale", "bottom_scale", "left_scale", "right_scale")):
        raise EngineError(f"{spec.model} would widen nothing: all four scales are 1.0 in {item.path.name}")
    parameters.update(scales)
    return {"input": {"prompt": prompt, "function": "video_outpainting", "video_url": clips[0]}, "parameters": parameters}


def _vace_extend_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    slots = item.references or {}
    inputs = {"prompt": prompt, "function": "video_extension"}
    for slot, key in (("first_frame", "first_frame_url"), ("last_frame", "last_frame_url"), ("first_clip", "first_clip_url"),
                      ("last_clip", "last_clip_url"), ("reference_video", "video_url")):
        if len(slots.get(slot, [])) > 1:
            raise EngineError(f"{spec.model} takes 1 {slot}; {item.path.name} has {len(slots[slot])}")
        if slots.get(slot):
            inputs[key] = slots[slot][0]
    if not set(inputs) & {"first_frame_url", "last_frame_url", "first_clip_url", "last_clip_url"}:
        raise EngineError(f"{spec.model} needs a first or last frame or clip; {item.path.name} has none")
    if "video_url" not in inputs:
        parameters.pop("control_condition", None)
    return {"input": inputs, "parameters": parameters}


def _translate_body(spec: EndpointSpec, parameters: dict, item: InputFile) -> dict:
    pictures = item.reference_urls
    if len(pictures) != 1:
        raise EngineError(f"{spec.model} takes exactly 1 picture; {item.path.name} has {len(pictures)}")
    source = parameters.get("source_lang", "auto")
    target = parameters.get("target_lang", "en")
    if source == target:
        raise EngineError(f"{spec.model} cannot translate {source} into {target}: pick two different languages")
    if spec.model == "qwen-mt-image" and "zh" not in (source, target) and "en" not in (source, target):
        raise EngineError(f"{spec.model} needs Chinese (zh) or English (en) on one side, not {source} to {target}")
    ext: dict[str, Any] = {}
    if parameters.get("domain_hint"):
        ext["domainHint"] = parameters["domain_hint"]
    ext["config"] = {"imageSegment": parameters.get("image_segment", False)}
    return {"input": {"image_url": pictures[0], "source_lang": source, "target_lang": target, "ext": ext}}


def _erase_body(spec: EndpointSpec, parameters: dict, item: InputFile) -> dict:
    pictures = item.reference_urls
    if not 2 <= len(pictures) <= 3:
        raise EngineError(f"{spec.model} takes 2 or 3 pictures: the picture, the erase mask and optionally a keep mask; "
                          f"{item.path.name} has {len(pictures)}")
    inputs = dict(zip(("image_url", "mask_url", "foreground_url"), pictures))
    return {"input": inputs, "parameters": parameters}


def _repaint_body(spec: EndpointSpec, parameters: dict, item: InputFile) -> dict:
    pictures = item.reference_urls
    style = _to_int(parameters.get("style_index", 3))
    if len(pictures) != 1 + (style == -1):
        needs = "2 pictures, the portrait and the style picture" if style == -1 else "exactly 1 picture, the portrait"
        raise EngineError(f"{spec.model} style {style} takes {needs}; {item.path.name} has {len(pictures)}")
    inputs = {"style_index": style, **dict(zip(("image_url", "style_ref_url"), pictures))}
    return {"input": inputs, "parameters": {}}


def _virtualmodel_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    pictures = item.reference_urls
    if not 2 <= len(pictures) <= 3:
        raise EngineError(f"{spec.model} takes 2 or 3 pictures: the photo, its mask and optionally a background; "
                          f"{item.path.name} has {len(pictures)}")
    face = parameters.pop("face_prompt", "")
    if not face or len(face) > spec.max_prompt:
        raise EngineError(f"{spec.model} needs a face_prompt of at most {spec.max_prompt} characters; it has {len(face)}")
    inputs = {"prompt": prompt, "face_prompt": face,
              **dict(zip(("base_image_url", "mask_image_url", "background_image_url"), pictures))}
    for key in ("predefined_face_id", "bgstyle_scale", "realPerson", "style", "seed", "aspect_ratio"):
        if key in parameters:
            inputs[key] = parameters.pop(key)
    if inputs.get("style") == "none":
        inputs["style"] = ""
    if inputs.get("aspect_ratio") == "unchanged":
        del inputs["aspect_ratio"]
    return {"input": inputs, "parameters": parameters}


def _poster_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    if item.reference_urls:
        raise EngineError(f"{spec.model} takes words only, no pictures; {item.path.name} has {len(item.reference_urls)}")
    inputs: dict[str, Any] = {"generate_mode": "generate"}  # sr and hrf need a code from an earlier answer
    for key in ("title", "sub_title", "body_text"):
        text = parameters.pop(key, "")
        most = spec.params[key]["max_length"]
        if len(text) > most:
            raise EngineError(f"{spec.model} {key} takes at most {most} characters; it has {len(text)}")
        if text:
            inputs[key] = text
    if "title" not in inputs:
        raise EngineError(f"{spec.model} needs a title: set the title setting")
    chinese = any("\u4e00" <= c <= "\u9fff" for c in prompt)
    if (len(prompt) if chinese else len(prompt.split())) > 50:
        raise EngineError(f"{spec.model} takes at most 50 {'characters' if chinese else 'words'}; {item.path.name} has more")
    inputs["prompt_text_zh" if chinese else "prompt_text_en"] = prompt
    return {"input": {**inputs, **parameters}, "parameters": {}}


def _vidu_image_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    pictures = item.reference_urls
    newer = "i2.5" in spec.model
    most = 16 if newer else 14
    if len(pictures) > most:
        raise EngineError(f"{spec.model} takes at most {most} pictures; {item.path.name} has {len(pictures)}")
    if not newer:
        # The task fails without n, and 1 is the only value the others take.
        parameters["n"] = 1
    content = [{"text": prompt}, *({"image": ref} for ref in pictures)]
    return {"input": {"messages": [{"role": "user", "content": content}]}, "parameters": parameters}


def _kling_long_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    pictures = item.reference_urls
    if parameters.setdefault("skill", "webpage") == "ecommerce":
        if not 1 <= len(pictures) <= 3:
            raise EngineError(f"{spec.model} takes 1 to 3 pictures for a shop page; {item.path.name} has {len(pictures)}")
        images = [{"image": ref} for ref in pictures]
    else:
        if len(pictures) > 2:
            raise EngineError(f"{spec.model} takes at most 2 pictures for a web page; {item.path.name} has {len(pictures)}")
        images = [{"image": ref, "image_type": kind} for ref, kind in zip(pictures, ("style", "subject"))]
        parameters.pop("length", None)
    content = [{"text": prompt}, *images]
    return {"input": {"messages": [{"role": "user", "content": content}]}, "parameters": parameters}


def _kling_video_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    slots = {slot: urls for slot, urls in (item.references or {}).items() if urls}
    for slot in slots:
        if slot not in spec.slots:
            raise EngineError(f"{spec.model} takes no {slot}: {item.path.name}")
    frames, pictures, clips = item.reference_urls, slots.get("reference_image", []), slots.get("reference_video", [])
    if len(frames) > 2:
        raise EngineError(f"{spec.model} takes at most 2 plain pictures, the first and last frame; {item.path.name} has {len(frames)}")
    if frames and pictures:
        raise EngineError(f"{spec.model} takes frames or reference pictures, not both: {item.path.name}")
    most = 4 if clips else 7
    if len(pictures) > most:
        raise EngineError(f"{spec.model} takes at most {most} reference_image{' with a video' if clips else ''}; {item.path.name} has {len(pictures)}")
    if clips:
        if len(clips) > 1:
            raise EngineError(f"{spec.model} takes 1 reference_video; {item.path.name} has {len(clips)}")
        if len(frames) > 1:
            raise EngineError(f"{spec.model} takes a first frame but no last frame with a reference_video: {item.path.name}")
        if parameters.get("audio"):
            raise EngineError(f"{spec.model} makes no sound with a reference_video: turn audio off for {item.path.name}")
        if not 3 <= parameters.get("duration", 5) <= 10:
            raise EngineError(f"{spec.model} makes 3 to 10 seconds with a reference_video, not {parameters['duration']}: {item.path.name}")
    # Alibaba requires a ratio for words and for references.
    parameters.setdefault("aspect_ratio", "16:9")
    inputs: dict[str, Any] = {"prompt": prompt}
    if "negative_prompt" in parameters:
        inputs["negative_prompt"] = parameters.pop("negative_prompt")
        if len(inputs["negative_prompt"]) > 2500:
            raise EngineError(f"{spec.model} negative_prompt takes at most 2500 characters; it has {len(inputs['negative_prompt'])}")
    if parameters.pop("multi_shot", False):
        inputs.update(multi_shot=True, shot_type="intelligence")
    media = [{"type": kind, "url": url} for kind, url in zip(("first_frame", "last_frame"), frames)]
    media += [{"type": "refer", "url": url} for url in pictures] + [{"type": "feature", "url": url} for url in clips]
    if media:
        inputs["media"] = media
    return {"input": inputs, "parameters": parameters}


# What each HappyHorse model and Wan 2.7's video edit take, as {media type: (fewest, most)}, and the type a plain picture is.
_HAPPYHORSE = {
    "t2v": ({}, "reference_image"),
    "i2v": ({"first_frame": (1, 1)}, "first_frame"),
    "r2v": ({"reference_image": (1, 9)}, "reference_image"),
    "edit": ({"video": (1, 1), "reference_image": (0, 5)}, "reference_image"),
    "videoedit": ({"video": (1, 1), "reference_image": (0, 4)}, "reference_image"),
}


def _happyhorse_media(model: str, item: InputFile) -> list[dict]:
    limits, plain = _HAPPYHORSE[model.rsplit("-", 1)[1]]
    media = [{"type": plain, "url": url} for url in item.reference_urls]
    for slot, urls in (item.references or {}).items():
        media += [{"type": "video" if slot == "reference_video" else slot, "url": url} for url in urls]
    kinds = [entry["type"] for entry in media]
    for kind in sorted(set(kinds) - set(limits)):
        raise EngineError(f"{model} takes no {kind}: {item.path.name}")
    for kind, (fewest, most) in limits.items():
        if not fewest <= kinds.count(kind) <= most:
            wanted = f"{fewest}" if fewest == most else f"{fewest} to {most}"
            raise EngineError(f"{model} takes {wanted} {kind}; {item.path.name} has {kinds.count(kind)}")
    return sorted(media, key=lambda entry: list(limits).index(entry["type"]))


# Alibaba's PixVerse size table, per resolution, in the order of _PIXVERSE_RATIOS.
_PIXVERSE_RATIOS = ["16:9", "4:3", "1:1", "3:4", "9:16", "3:2", "2:3", "21:9"]
_PIXVERSE_SIZES = {
    "360P": ["640*360", "640*480", "640*640", "480*640", "360*640", "640*432", "432*640", "640*288"],
    "540P": ["1024*576", "1024*768", "1024*1024", "768*1024", "576*1024", "1024*688", "688*1024", "1024*448"],
    "720P": ["1280*720", "1108*832", "960*960", "832*1108", "720*1280", "1200*800", "800*1200", "1280*560"],
    "1080P": ["1920*1080", "1664*1248", "1440*1440", "1248*1664", "1080*1920", "1776*1184", "1184*1776", "1920*832"],
}
_PIXVERSE_V56_SIZES = {
    **_PIXVERSE_SIZES,
    "720P": ["1280*720", "1280*960", "1280*1280", "960*1280", "720*1280"],
    "1080P": ["1920*1080", "1920*1440", "1808*1808", "1440*1920", "1080*1920"],
}
_PIXVERSE_V56_R2V_SIZES = {
    **_PIXVERSE_V56_SIZES,
    "720P": ["1280*720", "1108*830", "960*960", "830*1108", "720*1280"],
    "1080P": ["1920*1080", "1662*1246", "1440*1440", "1246*1662", "1080*1920"],
}


_WAN26_RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:4"]
_WAN26_SIZES = {
    "720P": ["1280*720", "720*1280", "960*960", "1088*832", "832*1088"],
    "1080P": ["1920*1080", "1080*1920", "1440*1440", "1632*1248", "1248*1632"],
}


_R2V = ("wan2.6-r2v", "wan2.6-r2v-flash", "wan2.7-r2v")


def _pixverse_media(model: str, item: InputFile) -> list[dict]:
    kind = model.rsplit("-", 1)[1]
    if model in ("pixverse/pixverse-v7-r2v", "pixverse/pixverse-v6-r2v-omni"):
        omni = kind == "omni"
        slots = ("reference_video", "reference_image") if omni else ("reference_image", "reference_video", "reference_audio")
        references = item.references or {}
        media = [{"type": slot.removeprefix("reference_") + "_url", "url": url}
                 for slot in slots for url in references.get(slot, [])]
        if not media:
            raise EngineError(f"{model} needs at least one reference; {item.path.name} has none")
        for slot, most in (("reference_image", 10 if omni else 30), ("reference_video", 2 if omni else 5)):
            if len(references.get(slot, [])) > most:
                raise EngineError(f"{model} takes at most {most} {slot}; {item.path.name} has {len(references[slot])}")
        return media
    if kind == "r2v":
        urls = (item.references or {}).get("reference_image", [])
        types = ["image_url"] * len(urls)
        low = 2 if model.endswith("v5.6-r2v") else 1
        wanted, ok = f"{low} to 7", low <= len(urls) <= 7
    else:
        urls = item.reference_urls
        types = {"t2v": [], "it2v": ["image_url"], "kf2v": ["first_frame", "last_frame"]}[kind]
        wanted, ok = str(len(types)), len(urls) == len(types)
    if not ok:
        raise EngineError(f"{model} takes {wanted} pictures; {item.path.name} has {len(urls)}")
    return [{"type": t, "url": u} for t, u in zip(types, urls)]


def _lipsync_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    references = item.references or {}
    clips, sounds = references.get("reference_video", []), references.get("reference_audio", [])
    if len(clips) != 1:
        raise EngineError(f"{spec.model} takes 1 reference_video; {item.path.name} has {len(clips)}")
    if len(sounds) > 1:
        raise EngineError(f"{spec.model} takes at most 1 reference_audio; {item.path.name} has {len(sounds)}")
    if not sounds and not prompt:
        raise EngineError(f"{spec.model} needs a reference_audio or words, and {item.path.name} has neither")
    voice = parameters.pop("voice", "auto")
    media = [{"type": "video_url", "url": clips[0]}]
    if sounds:
        media.append({"type": "audio_url", "url": sounds[0]})
    else:
        media += [{"type": "lip_sync_tts_speaker_id", "id": voice}, {"type": "lip_sync_tts_content", "content": prompt}]
    return {"input": {"media": media}, "parameters": parameters}


def _motioncontrol_body(spec: EndpointSpec, parameters: dict, item: InputFile) -> dict:
    media = []
    for slot, kind in (("reference_image", "image_url"), ("reference_video", "video_url")):
        urls = (item.references or {}).get(slot, [])
        if len(urls) != 1:
            raise EngineError(f"{spec.model} takes 1 {slot}; {item.path.name} has {len(urls)}")
        media.append({"type": kind, "url": urls[0]})
    return {"input": {"media": media}, "parameters": parameters}


def _upscale_body(spec: EndpointSpec, parameters: dict, item: InputFile) -> dict:
    clips = (item.references or {}).get("reference_video", [])
    if len(clips) != 1:
        raise EngineError(f"{spec.model} takes 1 reference_video; {item.path.name} has {len(clips)}")
    return {"input": {"media": [{"type": "video_url", "url": clips[0]}]}, "parameters": parameters}


def _style_body(spec: EndpointSpec, parameters: dict, item: InputFile) -> dict:
    clips = (item.references or {}).get("reference_video", [])
    if len(clips) != 1:
        raise EngineError(f"{spec.model} takes 1 reference_video; {item.path.name} has {len(clips)}")
    for key in ("style", "video_fps", "min_len"):
        if key in parameters:
            parameters[key] = int(parameters[key])
    return {"input": {"video_url": clips[0]}, "parameters": parameters}


def _s2v_body(spec: EndpointSpec, parameters: dict, item: InputFile) -> dict:
    references = item.references or {}
    pictures = [*item.reference_urls, *references.get("reference_image", [])]
    sounds = references.get("reference_audio", [])
    if len(pictures) != 1 or len(sounds) != 1:
        raise EngineError(f"{spec.model} takes 1 picture and 1 sound; {item.path.name} has {len(pictures)} and {len(sounds)}")
    return {"input": {"image_url": pictures[0], "audio_url": sounds[0]}, "parameters": parameters}


def _animate_body(spec: EndpointSpec, parameters: dict, item: InputFile) -> dict:
    references = item.references or {}
    pictures = [*item.reference_urls, *references.get("reference_image", [])]
    clips = references.get("reference_video", [])
    if len(pictures) != 1 or len(clips) != 1:
        raise EngineError(f"{spec.model} takes 1 picture and 1 clip; {item.path.name} has {len(pictures)} and {len(clips)}")
    inputs = {"image_url": pictures[0], "video_url": clips[0]}
    if "watermark" in parameters:
        inputs["watermark"] = parameters.pop("watermark")
    return {"input": inputs, "parameters": parameters}


def _videoretalk_body(spec: EndpointSpec, parameters: dict, item: InputFile) -> dict:
    references = item.references or {}
    pictures = [*item.reference_urls, *references.get("reference_image", [])]
    clips, sounds = references.get("reference_video", []), references.get("reference_audio", [])
    if len(clips) != 1 or len(sounds) != 1 or len(pictures) > 1:
        raise EngineError(f"{spec.model} takes 1 clip, 1 sound and at most 1 picture; {item.path.name} has {len(clips)}, {len(sounds)} and {len(pictures)}")
    inputs = {"video_url": clips[0], "audio_url": sounds[0]}
    if pictures:
        inputs["ref_image_url"] = pictures[0]
    else:
        parameters.pop("query_face_threshold", None)
    return {"input": inputs, "parameters": parameters}


def _wan21_video_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    fields = {"t2v": (), "i2v": ("img_url",), "kf2v": ("first_frame_url", "last_frame_url")}[spec.model.split("-")[1]]
    pictures = item.reference_urls
    if len(pictures) != len(fields):
        raise EngineError(f"{spec.model} takes {len(fields)} pictures; {item.path.name} has {len(pictures)}")
    inputs: dict[str, Any] = dict(zip(fields, pictures))
    if prompt:
        inputs[PROMPT_KEY] = prompt
    if "negative_prompt" in parameters:
        inputs["negative_prompt"] = parameters.pop("negative_prompt")
    if "duration" in parameters:
        parameters["duration"] = _to_int(parameters["duration"])
    return {"input": inputs, "parameters": parameters}


def _wan25_i2v_body(spec: EndpointSpec, parameters: dict, prompt: str, item: InputFile) -> dict:
    slots = dict(item.references or {})
    pictures = [*item.reference_urls, *slots.pop("first_frame", [])]
    sounds = slots.pop("reference_audio", [])
    kinds = [mimetypes.guess_type(url.split("?")[0])[0] or "" for url in pictures]
    if any(slots.values()) or any(kind.startswith("video/") for kind in kinds):
        raise EngineError(f"{spec.model} takes one picture and a sound only: remove the other media from {item.path.name}")
    if len(pictures) != 1:
        raise EngineError(f"{spec.model} takes 1 picture; {item.path.name} has {len(pictures)}")
    if len(sounds) > 1:
        raise EngineError(f"{spec.model} takes at most 1 reference_audio; {item.path.name} has {len(sounds)}")
    inputs: dict[str, Any] = {"img_url": pictures[0]}
    if prompt:
        inputs[PROMPT_KEY] = prompt
    if sounds:
        inputs["audio_url"] = sounds[0]
    if "negative_prompt" in parameters:
        inputs["negative_prompt"] = parameters.pop("negative_prompt")
    if "duration" in parameters:
        parameters["duration"] = _to_int(parameters["duration"])
    return {"input": inputs, "parameters": parameters}


def _vidu_media(model: str, item: InputFile) -> list[dict]:
    slots = dict(item.references or {})
    pictures = [*item.reference_urls, *slots.pop("reference_image", [])]
    if model.endswith("_text2video"):
        if pictures or any(slots.values()):
            raise EngineError(f"{model} takes words only, no pictures; remove the media from {item.path.name}")
        return []
    videos = slots.pop("reference_video", []) if model == "vidu/viduq2-pro_reference2video" else []
    kinds = [mimetypes.guess_type(url.split("?")[0])[0] or "" for url in pictures]
    if any(slots.values()) or any(kind.startswith("video/") for kind in kinds):
        raise EngineError(f"{model} takes pictures only: remove the other media from {item.path.name}")
    if model.endswith("_start-end2video"):
        if len(pictures) != 2:
            raise EngineError(f"{model} takes 2 pictures, the first and last frame; {item.path.name} has {len(pictures)}")
        return [{"type": "image", "url": url} for url in pictures]
    most = 1 if model.endswith("_img2video") else 15 if model == "vidu/viduq4-preview_reference2video" else 7
    if videos:
        most = 4
        if len(videos) > 2:
            raise EngineError(f"{model} takes 1 or 2 videos; {item.path.name} has {len(videos)}")
    if not 1 <= len(pictures) <= most:
        wanted = "1 picture" if most == 1 else f"1 to {most} pictures"
        raise EngineError(f"{model} takes {wanted}{' with videos' if videos else ''}; {item.path.name} has {len(pictures)}")
    return [{"type": "image", "url": url} for url in pictures] + [{"type": "video", "url": url} for url in videos]


def _media(model: str, item: InputFile) -> list[dict]:
    if model.startswith("vidu/"):
        return _vidu_media(model, item)
    if model.startswith("pixverse/"):
        return _pixverse_media(model, item)
    if model.startswith("happyhorse-") or model == "wan2.7-videoedit":
        return _happyhorse_media(model, item)
    if model in _R2V:
        media = [{"type": "reference_image", "url": url} for url in item.reference_urls]
    elif len(item.reference_urls) > 2:
        raise EngineError(
            f"{item.path.name} has {len(item.reference_urls)} plain pictures; they are the first and "
            f"last frame, so at most 2 — name the others reference_image"
        )
    else:
        media = [{"type": kind, "url": url} for kind, url in zip(("first_frame", "last_frame"), item.reference_urls)]
    for slot, urls in (item.references or {}).items():
        media += [{"type": slot, "url": url} for url in urls]

    if model.startswith("wan3.0-video"):
        kinds = [entry["type"] for entry in media]
        if {"first_frame", "last_frame"} & set(kinds) and set(kinds) - {"first_frame", "last_frame"}:
            raise EngineError(f"{model} takes frames or references, not both: {item.path.name}")
        for kind, most in (("reference_image", 10), ("reference_video", 5), ("reference_audio", 5)):
            if kinds.count(kind) > most:
                raise EngineError(f"{model} takes at most {most} {kind}; {item.path.name} has {kinds.count(kind)}")
    if model.startswith("happywan"):
        count = sum(entry["type"] == "reference_image" for entry in media)
        if count > 50:
            raise EngineError(f"{model} takes at most 50 reference_image; {item.path.name} has {count}")
    if model in ("wan2.5-t2v-preview", "wan2.6-t2v", "wan2.7-t2v") and [entry["type"] for entry in media] not in ([], ["reference_audio"]):
        raise EngineError(f"{model} takes at most one reference_audio and no other media: {item.path.name}")
    if model == "wan2.7-i2v-2026-04-25":
        renamed = {"reference_video": "first_clip", "reference_audio": "driving_audio"}
        media = [{**entry, "type": renamed.get(entry["type"], entry["type"])} for entry in media]
        kinds = [entry["type"] for entry in media]
        if not {"first_frame", "last_frame", "first_clip"} & set(kinds):
            raise EngineError(f"{model} needs a picture or a video, and {item.path.name} has neither")
        if kinds.count("first_clip") > 1:
            raise EngineError(f"{model} continues one video, and {item.path.name} has more")
    if model in _R2V:
        order = {"first_frame": 0, "reference_image": 1, "reference_video": 2}
        media.sort(key=lambda entry: order.get(entry["type"], len(order)))
        count = sum(entry["type"] in ("reference_image", "reference_video") for entry in media)
        if not 1 <= count <= 5:
            raise EngineError(f"{model} takes 1 to 5 reference pictures and videos; {item.path.name} has {count}")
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
