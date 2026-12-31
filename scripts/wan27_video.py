"""Alibaba's Wan 2.7 videos (text, picture and reference to video), read from the pages and written as files."""
import re
import sys
import tomllib

# model: label, description, endpoint, [general] lines after kind (prompt, then the media settings), duration note
MODELS = {
    "wan2.7-t2v": ("Wan 2.7 Text to Video", "Wan 2.7 video from words, with an optional sound, through Alibaba Cloud Model Studio.",
                   "wan2.7-t2v", "required", 'slots = ["reference_audio"]\nmedia_lists = ["reference_audio"]\n', "Seconds."),
    "wan2.7-i2v": ("Wan 2.7 Image to Video", "Wan 2.7 video from first and last frames or a clip to continue, through Alibaba Cloud Model Studio.",
                   "wan2.7-i2v-2026-04-25", "optional",
                   'image_url_param = "image_urls"\nslots = ["first_frame", "last_frame", "reference_video", "reference_audio"]\n'
                   'media_lists = ["image_urls", "reference_video", "reference_audio"]\n', "Seconds."),
    "wan2.7-r2v": ("Wan 2.7 Reference to Video", "Wan 2.7 video from reference pictures and videos, through Alibaba Cloud Model Studio.",
                   "wan2.7-r2v", "required",
                   'image_url_param = "image_urls"\nslots = ["first_frame", "reference_image", "reference_video"]\n'
                   'media_lists = ["image_urls", "reference_image", "reference_video"]\n', "Seconds. At most 10 with a reference video."),
}
REFERENCES = {"wan2.7-t2v": "text-to-video-api-reference", "wan2.7-i2v": "image-to-video-general-api-reference",
              "wan2.7-r2v": "wan-video-to-video-api-reference"}


def read_wan27_video(docs):
    import refresh_models as rm
    listing = rm.fetch(docs, "model-list-video-generation")
    pages = re.findall(r"\[(wan2\.7-[tir]2v)\]\(/help/en/model-studio/([\w\-]+)\)", listing)
    if not pages:
        sys.exit("The video list has no Wan 2.7 entry; nothing changed")
    read = {}
    for model, slug in pages:
        ref = rm.fetch(docs, REFERENCES[model])
        if model == "wan2.7-i2v":
            res = rm.find(r"(?s)<strong>resolution</strong>.*?Valid values:\s*\n((?:\s*- \d+P[^\n]*\n)+)", ref, "Wan 2.7 I2V's resolutions").group(1)
            res_default = rm.find(r"- (\d+P) \(default value\)", res, "Wan 2.7 I2V's default resolution").group(1)
            duration = rm.find(r"An integer between \\\[(\d+), (\d+)]\. The default value is (\d+)\.", ref, "Wan 2.7 I2V's duration").groups()
            most = rm.find(r"maximum length of ([\d,]+) characters", ref, "how long a Wan 2.7 I2V prompt may be").group(1)
            ratio = None
        else:
            res = rm.find(rf"{model}, [\w.\-]+: [Vv]alid values: ([\w, ]+)\.|{model}, [\w.\-]+: Available values: ([\w, ]+)\.", ref, f"{model}'s resolutions")
            res_default = rm.find(rf"{model}, [\w.\-]+: (?:[Aa]vailable|[Vv]alid) values: [\w, ]+\. (?:The d|D)efault value is `(\w+)`", ref, f"{model}'s default resolution").group(1)
            res = res.group(1) or res.group(2)
            ratios = rm.find(r"(?s)<strong>ratio</strong>(.*?)<strong>duration</strong>", ref, f"{model}'s ratios").group(1)
            ratio = (rm.find(r"- `([\w:]+)` \(default\)", ratios, f"{model}'s default ratio").group(1), re.findall(r"- `([\w:]+)`", ratios))
            if model == "wan2.7-t2v":
                duration = rm.find(r"wan2\.7-t2v, [\w.\-]+: An integer between \\\[(\d+), (\d+)]\. Default value is (\d+)\.", ref, "Wan 2.7 T2V's duration").groups()
                most = rm.find(r"wan2\.7-t2v, [\w.\-]+: no more than ([\d,]+) characters", ref, "how long a Wan 2.7 T2V prompt may be").group(1)
            else:
                low, high = rm.find(r"do not contain videos: the value is an integer within \\\[(\d+), (\d+)]", ref, "Wan 2.7 R2V's duration").groups()
                default = rm.find(r"wan2\.7-r2v, [\w.\-]+: the default value is (\d+)\.", ref, "Wan 2.7 R2V's default duration").group(1)
                duration = (low, high, default)
                most = rm.find(r"wan2\.7-r2v, [\w.\-]+: up to ([\d,]+) characters", ref, "how long a Wan 2.7 R2V prompt may be").group(1)
        res = re.findall(r"\d+P", res)
        read[model] = (rm.regions_of(docs, model, slug), res_default, res, ratio, *duration, most.replace(",", ""))
    return read


def render_wan27_video(read):
    """The files to write, by path; a model gone from the list loses its file."""
    import refresh_models as rm
    made = {}
    for model, (label, description, endpoint, prompt, media, note) in MODELS.items():
        old = rm.ENGINE / "endpoints" / "VID-Models" / f"{model}.toml"
        if read is None or model not in read:
            if read is not None:
                old.unlink(missing_ok=True)
            continue
        regions, res_default, res, ratio, low, high, default, most = read[model]
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        parts = [rm.header(model, kept.get("label") or label, kept.get("description") or description, endpoint)
                 .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
                 .replace('prompt = "required"', f'prompt = "{prompt}"')
                 + media + f'duration_param_name = "duration"\nmax_prompt = {most}\n',
                 rm.select("resolution", "Resolution", res_default, [(v, v) for v in res], "Output resolution.")]
        if ratio:
            parts.append(rm.select("ratio", "Aspect ratio", ratio[0], [(v, v) for v in ratio[1]]))
        parts += [f'[params.duration]\nlabel = "Duration"\ntype = "integer"\ndefault = {default}\nmin = {low}\nmax = {high}\nnote = "{note}"\n',
                  rm.boolean("prompt_extend", "Prompt rewriting", "true", "Let Alibaba rewrite the prompt before generating."),
                  rm.boolean("watermark", "Watermark", "false", "Add a watermark."), rm.SEED,
                  '[params.negative_prompt]\nlabel = "Negative prompt"\ntype = "text"\nnote = "What the video should not show."\n']
        made[old] = "\n".join(parts + rm.address_params(regions))
    return made
