"""Rewrite the Qwen-Image, Wan, Z-Image, Kling, Vidu, sketch, poster, picture-edit, picture-translation, picture-erase, portrait-style-repaint, inpainting, virtual-model, PixVerse v6 video, PixVerse v7, v6 Max and v5.6 text-to-video, PixVerse v5.6 and C1 first-and-last-frame video, PixVerse v7 and v5.6 image-to-video, PixVerse v7 and v6 Omni reference-to-video, PixVerse lip sync, PixVerse video upscale, Vidu image-to-video, Vidu reference-to-video, Wan 2.1 and 2.2 video, Wan 2.6 text-to-video, Wan 2.6 reference-to-video, Wan 2.5 text-to-video, Wan 2.5 image-to-video, Wan 2.2 speech-to-video, Wan 2.2 Animate Move and Mix, VideoRetalk, Wan 3.0 video, HappyWan video, HappyHorse video and CosyVoice v3.5 and v3 speech TOMLs from Alibaba's lists and model pages.

    refresh_models.py                 read the live pages
    refresh_models.py --docs FOLDER   read saved copies (page name + ".md"; the China site's in FOLDER/zh/), no network

Nothing is written unless every page was read and the lists name a Qwen-Image, a Wan 2.7/2.6, a Kling and a Vidu model, and the video lists a HappyWan, a HappyHorse, a PixVerse v6 and a Vidu image-to-video model.
"""
import argparse
import json
import re
import sys
import tomllib
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); from wan27_video import read_wan27_video, render_wan27_video  # -I leaves the script's folder off the path
from refresh_other_tts import run as refresh_other_tts

BASE = "https://www.alibabacloud.com/help/en/model-studio/"
BASE_ZH = "https://help.aliyun.com/zh/model-studio/"  # the only list with the Kling pictures and most Vidu ones
ENGINE = Path(__file__).resolve().parent.parent / "engine_alibaba"
OUT = ENGINE / "endpoints" / "IMG-Models"
REGIONS = {  # code: label, in the order the settings offer them
    "ap-southeast-1": "Singapore", "cn-beijing": "China (Beijing)", "us-east-1": "US (Virginia)",
    "ap-northeast-1": "Japan (Tokyo)", "eu-central-1": "Germany (Frankfurt)", "cn-hongkong": "China (Hong Kong)",
}
TITLES = {  # a page's Tab title: region code
    "Singapore": "ap-southeast-1", "China (Beijing)": "cn-beijing", "US (Virginia)": "us-east-1",
    "North China 2 (Beijing)": "cn-beijing",
    "华北2（北京）": "cn-beijing", "United States (Virginia)": "us-east-1", "Japan (Tokyo)": "ap-northeast-1",
    "Germany (Frankfurt)": "eu-central-1", "Hong Kong (China)": "cn-hongkong", "China (Hong Kong)": "cn-hongkong",
}
SIZES = [("auto", "Auto"), ("2048*2048", "2048×2048 (1:1)"), ("2688*1536", "2688×1536 (16:9)"),
         ("1536*2688", "1536×2688 (9:16)"), ("2368*1728", "2368×1728 (4:3)"), ("1728*2368", "1728×2368 (3:4)")]
REFERENCE = "qwen-image-generation-and-editing-api-reference"
# Qwen-Image 2.0 is not in the reference: its own pages say up to three pictures and a negative prompt.
OLD_MOST = 3
WAN = {  # model: label of a new file
    "wan2.7-image-pro": "Wan 2.7 Image Pro", "wan2.7-image": "Wan 2.7 Image",
    "wan2.6-image": "Wan 2.6 Image", "wan2.6-t2i": "Wan 2.6 Text to Image",
}
T2I_SIZES = [("1280*1280", "1280×1280 (1:1)"), ("1104*1472", "1104×1472 (3:4)"), ("1472*1104", "1472×1104 (4:3)"),
             ("960*1696", "960×1696 (9:16)"), ("1696*960", "1696×960 (16:9)")]
OLD_WAN = {  # model, wan2.5 and earlier: label of a new file
    "wan2.5-t2i-preview": "Wan 2.5 Text to Image Preview", "wan2.5-i2i-preview": "Wan 2.5 Image Edit Preview",
    "wan2.2-t2i-flash": "Wan 2.2 Text to Image Flash", "wan2.2-t2i-plus": "Wan 2.2 Text to Image Plus",
    "wan2.1-t2i-plus": "Wan 2.1 Text to Image Plus", "wan2.1-t2i-turbo": "Wan 2.1 Text to Image Turbo",
    "wanx2.1-t2i-plus": "Wanx 2.1 Text to Image Plus", "wanx2.1-t2i-turbo": "Wanx 2.1 Text to Image Turbo",
    "wanx2.0-t2i-turbo": "Wanx 2.0 Text to Image Turbo",
}
OLD_SIZES = [("1024*1024", "1024×1024 (1:1)"), ("1440*1440", "1440×1440 (1:1)"), ("960*1280", "960×1280 (3:4)"),
             ("1280*960", "1280×960 (4:3)"), ("720*1280", "720×1280 (9:16)"), ("1280*720", "1280×720 (16:9)")]
I2I_SIZES = [("auto", "Auto"), ("1280*1280", "1280×1280 (1:1)"), ("1024*1024", "1024×1024 (1:1)"),
             ("800*1200", "800×1200 (2:3)"), ("1200*800", "1200×800 (3:2)"), ("960*1280", "960×1280 (3:4)"),
             ("1280*960", "1280×960 (4:3)"), ("720*1280", "720×1280 (9:16)"), ("1280*720", "1280×720 (16:9)"),
             ("1344*576", "1344×576 (21:9)")]


HAPPYWAN = {"happywan": "HappyWan", "happywan-prime": "HappyWan Prime", "happywan-prime-us": "HappyWan Prime US"}  # model: label of a new file
HAPPYHORSE = {  # kind: reference page, label of a new file, what a new file makes video from, prompt, slots
    "t2v": ("text-to-video", "T2V", "video from words", "required", []),
    "i2v": ("image-to-video", "I2V", "video from a first frame", "optional", ["first_frame"]),
    "r2v": ("reference-to-video", "R2V", "video from reference pictures", "required", ["reference_image"]),
    "video-edit": ("video-edit", "Video Edit", "video edit: a clip changed by words", "required", ["reference_video", "reference_image"]),
}
KLING = {  # model: label of a new file
    "kling-v4-image-generation": "Kling v4 Image", "kling-v4-long-image-generation": "Kling v4 Long Image",
    "kling-v3-image-generation": "Kling v3 Image", "kling-v3-omni-image-generation": "Kling v3 Omni Image",
}
KLING_VIDEO = {  # model: label of a new file
    "kling-v3-video-generation": "Kling v3 Video", "kling-v3-omni-video-generation": "Kling v3 Omni Video",
}
VIDU = {  # model: label of a new file
    "vidu-image": "Vidu Image", "vidu-image-pro": "Vidu Image Pro", "vidu-image-lite": "Vidu Image Lite",
    "viduq2-fast": "Vidu Q2 Fast Image", "viduq2-pro": "Vidu Q2 Pro Image", "viduq3-fast": "Vidu Q3 Fast Image",
    "viduq3.1-fast": "Vidu Q3.1 Fast Image", "vidu-i2.5-fos": "Vidu i2.5 Fos Image", "vidu-i2.5-solis": "Vidu i2.5 Solis Image",
}
VIDU_I2V = {  # model: label of a new file
    "viduq4-preview": "Vidu Q4 Preview", "viduq3-pro-fast": "Vidu Q3 Pro Fast", "viduq3-pro": "Vidu Q3 Pro",
    "viduq3-turbo": "Vidu Q3 Turbo", "viduq2-pro": "Vidu Q2 Pro", "viduq2-turbo": "Vidu Q2 Turbo",
}
VIDU_T2V = {"viduq3-pro": "Vidu Q3 Pro", "viduq3-turbo": "Vidu Q3 Turbo", "viduq2": "Vidu Q2"}  # model: label of a new file
VIDU_R2V = {  # model: label of a new file
    "viduq4-preview": "Vidu Q4 Preview", "viduq3": "Vidu Q3", "viduq3-turbo": "Vidu Q3 Turbo",
    "viduq2": "Vidu Q2", "viduq2-pro": "Vidu Q2 Pro",
}
PIXVERSE = {  # kind: reference page, extra [general] lines
    "t2v": ("pixverse-text-to-video-api-reference", ""),
    "it2v": ("pixverse-image-to-video-api-reference", 'image_url_param = "image_urls"\nmedia_lists = ["image_urls"]\n'),
    "kf2v": ("pixverse-keyframe-to-video-api-reference", 'image_url_param = "image_urls"\nmedia_lists = ["image_urls"]\n'),
    "r2v": ("pixverse-reference-to-video-api-reference", 'slots = ["reference_image"]\nmedia_lists = ["reference_image"]\n'),
}
PIXVERSE_ZH = {  # text-, image-, keyframe- or reference-to-video model on the China list only: label of a new file, shortest duration (None: the page lists the durations), longest prompt, resolutions
    "pixverse-v7-t2v": ("PixVerse v7", 3, 20000, ("480P", "720P", "1080P", "2K")),
    "pixverse-v7-it2v": ("PixVerse v7", 3, 20000, ("480P", "720P", "1080P", "2K")),
    "pixverse-c1-it2v": ("PixVerse C1", 1, 5000, ("360P", "540P", "720P", "1080P")),
    "pixverse-v6-max-it2v": ("PixVerse v6 Max", 1, 5000, ("360P", "540P", "720P", "1080P")),
    "pixverse-v7-r2v": ("PixVerse v7", 3, 20000, ("480P", "720P", "1080P", "2K")),
    "pixverse-c1-r2v": ("PixVerse C1", 1, 5000, ("360P", "540P", "720P", "1080P")),
    "pixverse-c1-t2v": ("PixVerse C1", 1, 5000, ("360P", "540P", "720P", "1080P")),
    "pixverse-v6-r2v-omni": ("PixVerse v6 Omni", 1, 5000, ("360P", "540P", "720P", "1080P")),
    "pixverse-v6-max-t2v": ("PixVerse v6 Max", 1, 5000, ("360P", "540P", "720P", "1080P")),
    "pixverse-v5.6-t2v": ("PixVerse v5.6", None, 2048, ("360P", "540P", "720P", "1080P")),
    "pixverse-v5.6-it2v": ("PixVerse v5.6", None, 2048, ("360P", "540P", "720P", "1080P")),
    "pixverse-v5.6-kf2v": ("PixVerse v5.6", None, 2048, ("360P", "540P", "720P", "1080P")),
    "pixverse-v5.6-r2v": ("PixVerse v5.6", None, 2048, ("360P", "540P", "720P", "1080P")),
    "pixverse-c1-kf2v": ("PixVerse C1", 1, 5000, ("360P", "540P", "720P", "1080P")),
}
WAN3 = {"wan3.0-video": "Wan 3.0 Video", "wan3.0-video-prime": "Wan 3.0 Video Prime"}  # model: label of a new file
WAN21 = {  # model: label of a new file
    f"{family}-{kind}": f"{family.capitalize().replace('2.1', ' 2.1')} {label}"
    for family in ("wan2.1", "wanx2.1")
    for kind, label in (("t2v-plus", "Text to Video Plus"), ("t2v-turbo", "Text to Video Turbo"), ("i2v-plus", "Image to Video Plus"),
                        ("i2v-turbo", "Image to Video Turbo"), ("kf2v-plus", "Keyframe to Video Plus"))
} | {"wan2.2-t2v-plus": "Wan 2.2 Text to Video Plus", "wan2.2-kf2v-flash": "Wan 2.2 Keyframe to Video Flash"}
WAN22_I2V = {"wan2.2-i2v-flash": "Wan 2.2 Image to Video Flash", "wan2.2-i2v-plus": "Wan 2.2 Image to Video Plus"}
WAN25_T2V = {"wan2.5-t2v-preview": "Wan 2.5 Text to Video Preview"}
COSYVOICE = ("cosyvoice-v3.5-plus", "cosyvoice-v3.5-flash", "cosyvoice-v3-plus", "cosyvoice-v3-flash")
ANIMATE = {"wan2.2-animate-move": "Wan 2.2 Animate Move", "wan2.2-animate-mix": "Wan 2.2 Animate Mix"}
WAN26_RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:4"]
VIRTUALMODEL = {"wanx-virtualmodel": "Wan Virtual Model", "virtualmodel-v2": "Virtual Model V2"}  # model: label of a new file
REPAINT_LABELS = {  # style_index: the reference's Chinese name in English
    -1: "My own style picture", 0: "Retro comic", 1: "3D fairy tale", 2: "Anime", 3: "Fresh and light", 4: "Future tech",
    5: "Classical Chinese painting", 6: "Battle-hardened general", 7: "Colorful cartoon", 8: "Elegant Chinese style",
    9: "Welcoming the New Year", 14: "Chinese fine-brush painting", 15: "New Year greetings", 30: "Fairy-tale world",
    31: "Clay world", 32: "Pixel world", 33: "Adventure world", 34: "Japanese anime world", 35: "3D world",
    36: "Anime world", 37: "Hand-drawn world", 38: "Crayon world", 39: "Fridge magnet world", 40: "Pin badge world",
}
LONG_LABELS = {"webpage": "Web page", "ecommerce": "Shop page", "short": "Short", "medium": "Medium", "long": "Long"}


def fetch(docs, page, zh=False):
    if docs:
        return (Path(docs) / ("zh" if zh else "") / f"{page}.md").read_text(encoding="utf-8")
    with urllib.request.urlopen(f"{BASE_ZH if zh else BASE}{page}.md", timeout=60) as r:
        return r.read().decode("utf-8")


def find(pattern, text, what):
    m = re.search(pattern, text)
    if not m:
        sys.exit(f"The reference no longer says {what}")
    return m


def regions_of(docs, model, slug, every=False, zh=False):
    blocks = re.findall(r"<Tabs>(.*?)</Tabs>", fetch(docs, slug, zh), re.S)
    # The older Wan pages leave a region out of one block and name it in another.
    titles = re.findall(r'<Tab title="([^"]+)">', "".join(blocks if every else blocks[:1]))
    if not titles or any(t not in TITLES for t in titles):
        sys.exit(f"{model}: cannot read its regions from the page: {titles}")
    return {TITLES[t] for t in titles}


def read_wan(docs, listing):
    pages = re.findall(r"\[(wan2\.(?:7-image(?:-pro)?|6-image|6-t2i))\]\(/help/en/model-studio/([\w\-]+)\)", listing)
    if not pages:
        sys.exit("The picture list has no Wan 2.7 or 2.6 entry; nothing changed")
    most = {
        "2.7": find(r"You can pass in 0 to (\d+) images", fetch(docs, "wan-image-generation-and-editing-api-reference"),
                    "how many pictures Wan 2.7 takes").group(1),
        "2.6": find(r"\(image editing\), you <strong>must</strong> input <strong>1\\~(\d+)</strong>",
                    fetch(docs, "wan-image-generation-api-reference"), "how many pictures Wan 2.6 takes").group(1),
    }
    return {model: regions_of(docs, model, slug) for model, slug in pages}, most


def read_old(docs, listing):
    pages = [(model, slug) for model, slug in re.findall(r"\[(wanx?2\.[\w.\-]+)\]\(/help/en/model-studio/([\w\-]+)\)", listing)
             if model in OLD_WAN]
    most = None
    if any(model == "wan2.5-i2i-preview" for model, _ in pages):
        most = find(r"cannot exceed (\d+)", fetch(docs, "wan2-5-image-edit-api-reference"),
                    "how many pictures Wan 2.5 takes").group(1)
    return {model: regions_of(docs, model, slug, every=True) for model, slug in pages}, most


def read_zimage(docs, listing):
    page = re.search(r"\[z-image-turbo\]\(/help/en/model-studio/([\w\-]+)\)", listing)
    if not page:
        return None
    ref = fetch(docs, "z-image-api-reference")
    default = find(r"Default: `(\d+\*\d+)`", ref, "Z-Image's default size").group(1)
    lists = "".join(re.findall(r'<Accordion title="Recommended resolutions[^>]*>(.*?)</Accordion>', ref, re.S))
    sizes = [(f"{w}*{h}", f"{w}×{h} ({ratio})") for ratio, w, h in re.findall(r"- (\d+:\d+): (\d+)\\?\*(\d+)", lists)]
    if not sizes:
        sys.exit("The reference no longer says Z-Image's sizes")
    most = find(r"Max (\d+) characters", ref, "how long a Z-Image prompt may be").group(1)
    return regions_of(docs, "z-image-turbo", page.group(1)), default, sizes, most


def read_kling(docs):
    listing = fetch(docs, "model-list-image-generation", zh=True)
    models = [m for m in re.findall(r"\[kling/([\w.\-]+)\]\(", listing) if m in KLING]
    if not models:
        sys.exit("The China picture list has no Kling entry; nothing changed")
    ref = fetch(docs, "kling-image-generation-api-reference", zh=True)
    long = fetch(docs, "kling-long-image-generation-api-reference", zh=True)

    def field(name):
        return find(r"(?s)<strong>" + name.replace("_", r"\\_") + r"</strong> `.*?`[^\n]*\n(.*?)(?=<strong>[\w\\]+</strong> `|\Z)",
                    ref, f"what {name} is").group(1)

    def bullet(name, model):
        return find(rf"(?ms)^ {{10}}- ([^\n]*kling/{model}.*?)(?=^ {{10}}- |\Z)", field(name), f"{name} of {model}").group(1)

    def choice(name, model):
        head, tail = bullet(name, model).split("默认值", 1)
        return re.findall(r"`([^`]+)`", head), find(r"`([^`]+)`", tail, f"{name} default of {model}").group(1)

    def part(name):
        return find(rf"(?s)<code>{name}</code>(.*?)(?=rkb-api-field-head|\Z)", long, f"what {name} is").group(1)

    def listed(name):
        text = part(name)
        return re.findall(r"- `(\w+)`", text), find(r"- `(\w+)`[^\n]*默认值", text, f"{name} default").group(1)

    kling = {}
    for model in models:
        regions = regions_of(docs, model, model, zh=True)
        if "long" in model:
            skills = re.findall(r"- `(\w+)`", part("skill"))
            kling[model] = regions, [v for v in LONG_LABELS if v in skills], listed("length"), listed("resolution")
            continue
        series = None
        if model in field("result_type"):
            text = bullet("series_amount", model)
            series = (int(find(r"2～(\d+)", text, "series_amount").group(1)), find(r"默认值为 ?(\d+)", text, "series default").group(1),
                      "`auto`" in text)
        kling[model] = (regions, choice("aspect_ratio", model), choice("resolution", model),
                        int(find(r"1～(\d+)", bullet("n", model), "n").group(1)), series)
    return kling


def read_kling_video(docs):
    pages = dict(re.findall(r"\[kling/([\w.\-]+)\]\(/zh/model-studio/([\w\-]+)\)", fetch(docs, "model-list-video-generation", zh=True)))
    if not pages:
        sys.exit("The China video list has no Kling entry; nothing changed")
    ref = fetch(docs, "kling-video-generation-api-reference", zh=True)
    modes, mode = find(r"- \*\*3\.0 系列\*\*：(默认 `(\w+)`[^\n]*)", ref, "Kling 3.0's modes").groups()
    duration = find(r"- \*\*3\.0 系列\*\*：(\d+)～(\d+) 秒，默认 (\d+) 秒", ref, "Kling 3.0's duration").groups()
    return {model: (regions_of(docs, model, pages[model], zh=True), re.findall(r"`(\w+)`（(\w+)）", modes), mode, duration)
            for model in KLING_VIDEO if model in pages}


def read_vidu(docs, english):
    def named(listing):
        return dict(re.findall(r"\[vidu/([\w.\-]+?)\\?_reference2image\]\(/(?:help/en|zh)/model-studio/([\w\-]+)\)", listing))

    pages = {m: slug for m, slug in named(fetch(docs, "model-list-image-generation", zh=True)).items() if m in VIDU}
    if not pages:
        sys.exit("The China picture list has no Vidu entry; nothing changed")
    ref = fetch(docs, "vidu-image-generation-api-reference", zh=True)
    sizes = {name: re.findall(r"(\d+)\\\*(\d+)", table)
             for names, table in re.findall(r"(?ms)^### ([^\n]*?) <span[^\n]*\n(.*?)(?=^### |\Z)", ref)
             for name in names.split("、")}
    english = named(english)
    vidu = {}
    for model, slug in pages.items():
        if "i2.5" in model:
            most = find(r"vidu-i2\.5-solis\\_reference2image时，取值范围为1～(\d+)", ref, "how many pictures Vidu i2.5 makes").group(1)
            vidu[model] = regions_of(docs, model, slug, zh=True), most
            continue
        if model != "viduq3.1-fast" and not sizes.get(model):
            sys.exit(f"The reference no longer says {model}'s sizes")
        regions = regions_of(docs, model, slug, zh=True)
        if model in english:
            regions |= regions_of(docs, model, english[model])
        if model == "viduq3.1-fast":  # its resolution always wins over size
            offered = [re.findall(r"(?m)^\s*- `([\w:]+)`", find(rf"(?s)<strong>{key}</strong> `(.*?)<strong>[\w\\]+</strong> `", ref, f"{model}'s {key}").group(1))
                       for key in ("resolution", r"aspect\\_ratio")]
            if not all(offered):
                sys.exit(f"The reference no longer lists {model}'s resolutions and shapes")
            vidu[model] = regions, offered
        else:
            vidu[model] = regions, [(f"{w}*{h}",) * 2 for w, h in sizes[model]]
    return vidu


def read_vidu_i2v(docs):
    listing = fetch(docs, "model-list-video-generation", zh=True)
    pages = {m: slug for m, slug in re.findall(r"\[vidu/([\w.\-]+?)\\?_img2video\]\(/zh/model-studio/([\w\-]+)\)", listing)
             if m in VIDU_I2V}
    if not pages:
        sys.exit("The China video list has no Vidu image-to-video entry; nothing changed")
    ref = fetch(docs, "vidu-image-to-video-api-reference", zh=True).replace("\\", "")
    audio = find(r"<strong>audio</strong>[^\n]*\n\s*<strong>支持模型</strong>：([^\n]*)", ref, "which Vidu models make sound").group(1)
    vidu = {}
    for model, slug in pages.items():
        name = f"vidu/{model}_img2video"
        res = find(rf"- {name}：可选值：([^。\n]+)。默认值为`(\w+)`", ref, f"{model}'s resolutions")
        duration = find(rf"- {name}：取值为\[(\d+), (\d+)]之间的整数，默认值为(\d+)", ref, f"{model}'s duration")
        vidu[model] = (regions_of(docs, model, slug, zh=True), res.group(1).split("、"), res.group(2), duration.groups(),
                       name in re.findall(r"[\w./\-]+", audio))
    return vidu


def read_vidu_r2v(docs):
    listing = fetch(docs, "model-list-video-generation", zh=True)
    pages = {m: slug for m, slug in re.findall(r"\[vidu/([\w.\-]+?)\\?_reference2video\]\(/zh/model-studio/([\w\-]+)\)", listing)
             if m in VIDU_R2V}
    if not pages:
        sys.exit("The China video list has no Vidu reference-to-video entry; nothing changed")
    ref = fetch(docs, "vidu-reference-to-video-api-reference", zh=True).replace("\\", "").replace("`", "")
    audio = find(r"<strong>audio</strong>[^\n]*\s*<strong>支持模型</strong>：([^\n]*)", ref, "which Vidu models make sound").group(1)
    sizes, tier = {}, None
    for row in re.findall(r"<tr>(.*?)</tr>", find(r"(?s)<table[^\n]*?分辨率档位.*?</table>", ref, "the size table").group(0), re.S):
        cells = re.findall(r"<p>([\w:*]+)</p>", row)
        if len(cells) == 3:
            tier = cells[0]
        if len(cells) >= 2 and "*" in cells[-1]:
            sizes.setdefault(tier, []).append((cells[-1], cells[-2]))
    vidu = {}
    for model, slug in pages.items():
        name = f"vidu/{model}_reference2video"
        res = find(rf"- {name}：可选([^。\n]+)。默认值为(\w+)。", ref, f"{model}'s resolutions")
        duration = find(rf"- {name}：取值为\[(\d+), (\d+)]之间的整数。默认值为(\d+)", ref, f"{model}'s duration")
        tiers = res.group(1).split("、")
        if any(t not in sizes for t in tiers):
            sys.exit(f"The reference no longer says {model}'s sizes")
        vidu[model] = (regions_of(docs, model, slug, zh=True), tiers, res.group(2), [(t, *sz) for t in tiers for sz in sizes[t]],
                       duration.groups(), name in re.findall(r"[\w./\-]+", audio))
    return vidu


def read_sketch(docs):
    if not re.search(r"\[wanx-sketch-to-image-lite\]\(", fetch(docs, "model-list-image-generation", zh=True)):
        return None
    ref = fetch(docs, "wanx-sketch-to-image-api-reference", zh=True)
    styles = re.findall(r"(?m)^\s*- \\(<[a-z0-9 ]+>)：", ref)
    if not styles:
        sys.exit("The reference no longer says the sketch styles")
    return regions_of(docs, "wanx-sketch-to-image-lite", "wanx-sketch-to-image-lite", zh=True), styles


def read_poster(docs):
    if not re.search(r"\[wanx-poster-generation-v1\]\(", fetch(docs, "model-list-image-generation", zh=True)):
        return None
    ref = fetch(docs, "creative-poster-generation", zh=True)
    accordion = find(r'(?s)<Accordion title="海报风格枚举值及图示"[^>]*>(.*?)</Accordion>', ref, "the poster styles").group(1)
    styles = re.findall(r"(?m)^\s*- (\S+)\s*$", accordion)
    if not styles:
        sys.exit("The reference no longer says the poster styles")
    most = {key: int(find(rf"(?s)<strong>{key.replace('_', chr(92) * 2 + '_')}</strong>.*?最多(\d+)个字符", ref, f"the {key} limit").group(1))
            for key in ("title", "sub_title", "body_text")}
    low, high = find(r"(?s)generate\\_num</strong>.*?\\\[(\d+),(\d+)]", ref, "the generate_num range").groups()
    return regions_of(docs, "wanx-poster-generation-v1", "wanx-poster-generation-v1", zh=True), styles, most, int(low), int(high)


def read_imageedit(docs):
    if not re.search(r"\[wanx2\.1-imageedit\]\(", fetch(docs, "model-list-image-generation")):
        return None
    ref = fetch(docs, "wanx-image-edit-api-reference")
    section = find(r"(?s)Currently supported functions:(.*?)<strong>base", ref, "the functions").group(1)
    functions = [f.replace("\\", "") for f in re.findall(r"(?m)^\s*- ([a-z\\_]+): .*?techniques\]", section)]
    if not functions:
        sys.exit("The reference no longer lists the functions")
    return regions_of(docs, "wanx2.1-imageedit", "wanx2-1-imageedit"), functions


def read_vace(docs):
    pages = re.findall(r"\[(wanx?2\.1-vace-plus)\]\(/help/en/model-studio/([\w\-]+)\)", fetch(docs, "model-list-video-generation"))
    if not pages:
        return {}
    tab = find(r'(?s)<Tab title="Multi-image reference">(.*?)</Tab>', fetch(docs, "wanx-vace-api-reference"), "the multi-image reference").group(1)
    most = find(r"You can provide <strong>1 to (\d+)</strong> reference images", tab, "how many pictures the multi-image reference takes").group(1)
    longest = find(r"maximum length is (\d+) characters", tab, "how long a multi-image reference prompt may be").group(1)
    default = find(r"- `(\d+\*\d+)` \(Default\)", tab, "the multi-image reference's default size").group(1)
    sizes = re.findall(r"- `(\d+)\*(\d+)`[^\n]*?aspect ratio is (\d+:\d+)", tab)
    reference = fetch(docs, "wanx-vace-api-reference")
    edit = find(r'(?s)<Tab title="Local editing">(.*?)</Tab>', reference, "the local editing").group(1)
    find(r"Local editing is set to `video_edit`", edit, "the function video_edit")
    modes = find(r"(?s)expand\\_mode</strong>(.*?)<strong>size", edit, "the expand modes").group(1)
    edit_sizes = re.findall(r"- `(\d+)\*(\d+)`[^\n]*?aspect ratio is (\d+:\d+)", edit)
    edit = (find(r"maximum length is (\d+) characters", edit, "how long a local editing prompt may be").group(1),
            find(r"- `(\d+\*\d+)` \(Default\)", edit, "the local editing default size").group(1), edit_sizes,
            re.findall(r"- `(\w+)`", modes), find(r"- `(\w+)` \(Default\)", modes, "the default expand mode").group(1),
            find(r"The default value is ([\d.]+), which is recommended", edit, "the default expand ratio").group(1))
    outpaint = find(r'(?s)<Tab title="Video outpainting">(.*?)</Tab>', reference, "the video outpainting").group(1)
    find(r"The value for video outpainting is `video_outpainting`", outpaint, "the function video_outpainting")
    outpaint = (find(r"maximum length is (\d+) characters", outpaint, "how long a video outpainting prompt may be").group(1),
                *find(r"(?s)top\\_scale</strong>.*?range \\\[([\d.]+), ([\d.]+)\]", outpaint, "the video outpainting scale range").groups())
    extend = find(r'(?s)<Tab title="Video extension">(.*?)</Tab>', reference, "the video extension").group(1)
    find(r"Video extension is set to `video_extension`", extend, "the function video_extension")
    extend = (find(r"maximum length is (\d+) characters", extend, "how long a video extension prompt may be").group(1),
              re.findall(r"- `(\w+)`: ", find(r"(?s)control\\_condition</strong>(.*?)<strong>duration", extend, "the video extension control conditions").group(1)))
    if not extend[1]:
        sys.exit("The video extension no longer lists its control conditions; nothing changed")
    repaint = find(r'(?s)<Tab title="Video repainting">(.*?)</Tab>', reference, "the video repainting").group(1)
    find(r"Video repainting is set to `video_repainting`", repaint, "the function video_repainting")
    conditions = re.findall(r"- `(\w+)`: ", find(r"(?s)control\\_condition</strong>(.*?)<strong>strength", repaint, "the control conditions").group(1))
    if not conditions:
        sys.exit("The video repainting no longer lists its control conditions; nothing changed")
    return {model: (regions_of(docs, model, slug), most, longest, default, sizes, conditions, edit, outpaint, extend) for model, slug in pages}


def read_translate(docs):
    listing = fetch(docs, "model-list-image-generation")
    ref = fetch(docs, "qwen-mt-image-api")
    two, one = find(r"(?s)### Languages supported by qwen-mt-image-2\.0\n(.*?)### Languages supported by qwen-mt-image\n(.*)", ref, "2.0's languages").groups()
    codes = [r.split("|")[3].strip() for r in re.findall(r"(?m)^\| .*", two)[2:]]
    if not codes:
        sys.exit("The reference no longer lists qwen-mt-image-2.0's languages")
    rows = [[c.strip() for c in r.strip("|").split("|")] for r in re.findall(r"(?m)^\| .*", one.split("## ", 1)[0])[2:]]
    found = {}
    for model, slug, source, target in (("qwen-mt-image", "qwen-mt-image", [r[2] for r in rows if r[3] == "Supported"],
                                         [r[2] for r in rows if r[4] == "Supported"]),
                                        ("qwen-mt-image-2.0", "qwen-mt-image-2-0", codes, codes)):
        if re.search(rf"\[{re.escape(model)}\]\(", listing):
            found[model] = regions_of(docs, model, slug), source, target
    return found


def read_erase(docs):
    if not re.search(r"\[image-erase-completion\]\(", fetch(docs, "model-list-image-generation")):
        return None
    ref = fetch(docs, "image-erase-completion-api-reference").replace("\\", "")
    if not all(f"<strong>{key}</strong>" in ref for key in ("image_url", "mask_url")):
        sys.exit("The reference no longer names image_url and mask_url")
    switches = [k for k in ("fast_mode", "dilate_flag", "add_watermark") if f"<strong>{k}</strong>" in ref]
    return regions_of(docs, "image-erase-completion", "image-erase-completion"), switches


def read_pixverse(docs):
    pixverse = {}
    for zh in (False, True):
        listing = fetch(docs, "model-list-video-generation", zh=zh)
        for kind, (page, _) in PIXVERSE.items():
            model = f"pixverse-v6-{kind}"
            if not re.search(rf"\[pixverse/{model}\]\(", listing):
                continue
            ref = fetch(docs, page, zh=zh)
            top = int(find(rf"pixverse/{model}[:：][^\n]*?\\\[1, (\d+)]", ref, f"{model}'s duration").group(1))
            regions, most = pixverse.get(kind, (set(), 0))
            pixverse[kind] = regions | regions_of(docs, model, model, zh=zh), max(most, top)
    if not pixverse:
        sys.exit("The video lists have no PixVerse v6 entry; nothing changed")
    return pixverse


def read_pixverse_zh(docs, model):
    if not re.search(rf"\[pixverse/{model}\]\(", fetch(docs, "model-list-video-generation", zh=True)):
        return ()
    ref = fetch(docs, PIXVERSE[model.removesuffix("-omni").rsplit("-", 1)[1]][0], zh=True)
    low = PIXVERSE_ZH[model][1]
    if low is None:  # 1080P takes fewer, which payloads.py refuses
        top = find(rf"pixverse/{model}：\s*- 当 (?:size|resolution) 为 360P / 540P / 720P 对应的所有分辨率时：取值为([\d、]+)。\s*- 当(?:size|resolution)为1080P对应的所有分辨率时：取值为5、8。",
                   ref, f"{model}'s durations").group(1).split("、")
    else:
        top = int(find(rf"pixverse/{model}：(?:\s*- 有视频参考时：[^\n]*\s*- 仅图片参考时：)?取值范围为\\\[{low}, (\d+)]", ref, f"{model}'s duration").group(1))
    return regions_of(docs, model, model.replace(".", "-"), zh=True), top


def read_lipsync(docs):
    if not re.search(r"\[pixverse/pixverse-lipsync\]\(", fetch(docs, "model-list-video-generation", zh=True)):
        return ()
    ref = fetch(docs, "pixverse-lipsync-api-reference", zh=True)
    table = find(r'(?s)<Accordion title="音色取值表"[^>]*>(.*?)</Accordion>', ref, "the lip-sync voices").group(1)
    voices = re.findall(r"<tr><td><p>(\w+)</p></td>", table)
    if not voices:
        sys.exit("The reference no longer lists the lip-sync voices")
    most = find(r"不超过 (\d+) 字（UTF-8 编码）", ref, "how long the lip-sync words may be").group(1)
    return regions_of(docs, "pixverse/pixverse-lipsync", "pixverse-lipsync", zh=True), voices, most


def read_motioncontrol(docs):
    if not re.search(r"\[pixverse/pixverse-motioncontrol\]\(", fetch(docs, "model-list-video-generation", zh=True)):
        return ()
    ref = fetch(docs, "pixverse-motioncontrol-api-reference", zh=True)
    tiers = find(r"<strong>resolution</strong>[\s\S]*?取值范围：((?:`\w+`、?)+)", ref, "the motion-control resolutions").group(1)
    return regions_of(docs, "pixverse/pixverse-motioncontrol", "pixverse-motioncontrol", zh=True), re.findall(r"\w+", tiers)


def read_upscale(docs):
    if not re.search(r"\[pixverse/pixverse-upscale\]\(", fetch(docs, "model-list-video-generation", zh=True)):
        return ()
    ref = fetch(docs, "pixverse-upscale-api-reference", zh=True)
    if not all(f"<strong>{key}</strong>" in ref for key in ("watermark", "seed")):
        sys.exit("The reference no longer names watermark and seed")
    return (regions_of(docs, "pixverse/pixverse-upscale", "pixverse-upscale", zh=True),)


def read_wan3(docs):
    pages = re.findall(r"\[(wan3\.0-video(?:-prime)?)\]\(/help/en/model-studio/([\w\-]+)\)", fetch(docs, "model-list-video-generation"))
    if not pages:
        return {}
    ref = fetch(docs, "wan3-video-generation-api-reference")
    res = find(r"Default value: `(\w+)`\. Valid values:\s*\n((?:\s*- `\w+`\s*\n)+)", ref, "Wan 3.0's resolutions")
    ratios = find(r"(?s)<strong>ratio</strong>(.*?)<strong>duration</strong>", ref, "Wan 3.0's ratios").group(1)
    ratio = find(r"- `([\w:]+)` \(Default value\)", ratios, "Wan 3.0's default ratio").group(1)
    duration = find(r"Default value: (\d+)\.\s*- Without video input: an integer in the range \\\[\d+, (\d+)]", ref, "Wan 3.0's duration")
    most = find(r"a maximum of ([\d,]+) characters", ref, "how long a Wan 3.0 prompt may be").group(1).replace(",", "")
    settings = (res.group(1), re.findall(r"`(\w+)`", res.group(2)), ratio, re.findall(r"- `([\w:]+)`", ratios), *duration.groups(), most)
    return {model: (regions_of(docs, model, slug), *settings) for model, slug in pages}


def read_wan25_i2v(docs):
    page = re.search(r"\[wan2\.5-i2v-preview\]\(/help/en/model-studio/([\w\-]+)\)", fetch(docs, "model-list-video-generation"))
    if not page:
        return ()
    ref = fetch(docs, "legacy-image-to-video-api-reference")
    res = find(r"- wan2\.5-i2v-preview: Valid values: (\d+P[^.\n]*)\. Default value: `(\d+P)`", ref, "Wan 2.5's resolutions")
    duration = find(r"- wan2\.5-i2v-preview: Valid values: (\d+, [^.\n]*)\. Default value: (\d+)", ref, "Wan 2.5's durations")
    most = find(r"wan2\.5 series models: no more than (\d+) characters", ref, "how long a Wan 2.5 prompt may be").group(1)
    return (regions_of(docs, "wan2.5-i2v-preview", page.group(1)), res.group(1).split(", "), res.group(2),
            duration.group(1).split(", "), duration.group(2), most)


def read_wan22_s2v(docs):
    page = re.search(r"\[wan2\.2-s2v\]\(/help/en/model-studio/([\w\-]+)\)", fetch(docs, "model-list-video-generation"))
    if not page:
        return ()
    res = find(r"Valid values: (\d+P and \d+P)\. Default value: (\d+P)", fetch(docs, "wan-s2v-api"), "the speech-to-video resolutions")
    detect = re.search(r"\[wan2\.2-s2v-detect\]\(/help/en/model-studio/[\w\-]+\)", fetch(docs, "model-list-video-generation")) is not None
    if detect:
        find(r"api/v1/services/aigc/image2video/face-detect", fetch(docs, "wan-s2v-detect-api"), "the picture check's face-detect address")
    return regions_of(docs, "wan2.2-s2v", page.group(1)), res.group(1).split(" and "), res.group(2), detect


def read_animate(docs):
    pages = re.findall(r"\[(wan2\.2-animate-(?:move|mix))\]\(/help/en/model-studio/([\w\-]+)\)", fetch(docs, "model-list-video-generation"))
    animate = {}
    for model, slug in pages:
        ref = fetch(docs, f"wan-animate-{model.rsplit('-', 1)[1]}-api")
        modes = re.findall(r"- `(wan-[\w]+)`:", find(r"(?s)<strong>mode</strong>(.*?)</Accordion>", ref, f"{model}'s modes").group(1))
        if not modes:
            sys.exit(f"The reference no longer says {model}'s modes")
        animate[model] = regions_of(docs, model, slug), modes
    return animate


def read_videoretalk(docs):
    page = re.search(r"\[videoretalk\]\(/help/en/model-studio/([\w\-]+)\)", fetch(docs, "model-list-video-generation"))
    if not page:
        return ()
    ref = fetch(docs, "videoretalk-api")
    find(r"api/v1/services/aigc/image2video/video-synthesis", ref, "VideoRetalk's address")
    low, high = find(r"Range: (\d+)-(\d+)", ref, "the face threshold's range").groups()
    return regions_of(docs, "videoretalk", page.group(1)), low, high


def read_wan21(docs, these=WAN21):
    pages = {m: slug for m, slug in re.findall(r"\[(wanx?2\.[125]-[\w\-]+)\]\(/help/en/model-studio/([\w\-]+)\)",
                                                fetch(docs, "model-list-video-generation")) if m in these}
    wan21 = {}
    for model, slug in pages.items():
        kind = model.split("-")[1]
        page = {"t2v": "legacy-wan-text-to-video", "i2v": "legacy-image-to-video",
                "kf2v": "legacy-image-to-video-by-first-and-last-frame"}[kind]
        ref = fetch(docs, f"{page}-api-reference", zh=model.startswith("wanx"))
        sizes, res, durations, default = [], [], None, None
        if kind == "t2v":
            default, tiers = find(rf"<strong>{model}</strong> ?[:：][^\n]*?`(\d+\*\d+)`[^\n]*?(?:all resolutions corresponding to|可选分辨率：)([^\n]*)",
                                  ref, f"{model}'s resolutions").groups()
            lists = dict(re.findall(r"(?m)^\s*(\d+P)(?: tier:|档位：)[^\n]*\n((?:\s*- `\d+\*\d+`[^\n]*\n)+)", ref))
            found = [re.findall(r"`(\d+)\*(\d+)`\s*[:：]\s*(\d+:\d+)", lists.get(tier, "")) for tier in re.findall(r"\d+P", tiers)]
            if not found or not all(found):
                sys.exit(f"The reference no longer says {model}'s sizes")
            sizes = sum(found, [])
            if model in WAN25_T2V:
                offered, days = find(rf"- {model}: Available values are (\d[^.\n]*)\. The default value is (\d+)", ref, f"{model}'s duration").groups()
                durations = re.findall(r"\d+", offered), days
        else:
            tiers, default = find(rf"- {model}[:：] ?(?:Valid values?: |可选值：)(\d+P[^.。\n]*)[.。] ?(?:Default value: |默认值为)`(\d+P)`",
                                  ref, f"{model}'s resolutions").groups()
            res = re.findall(r"\d+P", tiers)
            if model.endswith("i2v-turbo"):
                offered, days = find(rf"- {model}[:：] ?(?:Valid values: |可选值为)(\d,?[^.。\n]*)[.。] ?(?:Default value: |默认值为)(\d+)",
                                     ref, f"{model}'s duration").groups()
                durations = re.findall(r"\d+", offered), days
        wan21[model] = regions_of(docs, model, slug), sizes, res, durations, default
    return wan21


def read_wan26(docs):
    slug = dict(re.findall(r"\[(wan2\.6-(?:t2v|r2v(?:-flash)?))\]\(/help/en/model-studio/([\w\-]+)\)", fetch(docs, "model-list-video-generation")))
    wan26 = {}
    if "wan2.6-t2v" in slug:
        guide = fetch(docs, "text-to-video-guide")
        least, most = find(r"wan2\.6-t2v(?:(?!wan2\.)[\s\S]){0,800}?Video duration: \\\[(\d+)s, (\d+)s]", guide, "wan2.6-t2v's duration").groups()
        tiers = find(r"wan2\.6-t2v(?:(?!wan2\.)[\s\S]){0,800}?Resolution options: ([\w, ]+)", guide, "wan2.6-t2v's resolutions").group(1)
        wan26["wan2.6-t2v"] = regions_of(docs, "wan2.6-t2v", slug["wan2.6-t2v"]), re.findall(r"\d+P", tiers), least, most
    for model in ("wan2.6-r2v", "wan2.6-r2v-flash"):
        if model in slug:  # no page gives the length: 2 to 10 seconds is fixed here
            tiers = dict.fromkeys(re.findall(r"Video Generation \((\d+P)", fetch(docs, slug[model])))
            if not tiers:
                sys.exit(f"The page for {model} has no price table; nothing changed")
            wan26[model] = regions_of(docs, model, slug[model]), list(tiers), "2", "10"
    return wan26


def read_happywan(docs):
    pages = re.findall(r"\[(happywan(?:-prime(?:-us)?)?)\]\(/help/en/model-studio/([\w\-]+)\)", fetch(docs, "model-list-video-generation"))
    if not pages:
        sys.exit("The video list has no HappyWan entry; nothing changed")
    high = find(r"use an integer within \\\[2, (\d+)]", fetch(docs, "happywan-video-generation-api-reference"), "HappyWan's duration").group(1)
    return {model: (regions_of(docs, model, slug), high) for model, slug in pages}


def read_happyhorse(docs):
    pages = re.findall(rf"\[(happyhorse-[\d.]+-({'|'.join(HAPPYHORSE)}))\]\(/help/en/model-studio/([\w\-]+)\)",
                       fetch(docs, "model-list-video-generation"))
    if not pages:
        sys.exit("The video list has no HappyHorse entry; nothing changed")
    found = {}
    for model, kind, slug in pages:
        high = None
        if kind != "video-edit":
            ref = fetch(docs, f"happyhorse-{HAPPYHORSE[kind][0]}-api-reference")
            high = find(r"(?:\\\[3, |`3~)(\d+)", ref, f"{model}'s duration").group(1)
        found[model] = kind, regions_of(docs, model, slug), high
    return found


def read_wan27_edit(docs):
    slug = re.search(r"\[wan2\.7-videoedit]\(/help/en/model-studio/([\w\-]+)\)", fetch(docs, "model-list-video-generation"))
    if not slug:
        return ()
    ref = fetch(docs, "wan-video-editing-api-reference")
    tiers, tier = find(r"- wan2\.7-videoedit: valid values: ([\dP, ]+)\. The default value is `(\d+P)`", ref, "Wan 2.7 video edit's resolutions").groups()
    least, high = find(r"Value range: Integers between \\\[(\d+), (\d+)]", ref, "Wan 2.7 video edit's duration").groups()
    most = find(r"- wan2\.7-videoedit: The length must not exceed (\d+) characters", ref, "how long a Wan 2.7 video edit prompt may be").group(1)
    return regions_of(docs, "wan2.7-videoedit", slug.group(1)), re.findall(r"\d+P", tiers), tier, least, high, most


def read_wan26_i2v(docs):
    slug = dict(re.findall(r"\[(wan2\.6-i2v(?:-flash)?)\]\(/help/en/model-studio/([\w\-]+)\)", fetch(docs, "model-list-video-generation")))
    found = {}
    for model, page in slug.items():
        ref = fetch(docs, "legacy-image-to-video-api-reference")
        tiers, tier = find(rf"- {re.escape(model)}: Valid values: ([\dP, ]+)\. Default value: `(\d+P)`", ref, f"{model}'s resolutions").groups()
        length = find(rf"- {re.escape(model)}: The value is an integer in \\\[(\d+), (\d+)]\. Default value: (\d+)", ref, f"{model}'s duration").groups()
        most = find(r"wan2\.6 and wan2\.5 series models: no more than (\d+) characters", ref, "how long a Wan 2.6 prompt may be").group(1)
        found[model] = regions_of(docs, model, page), re.findall(r"\d+P", tiers), tier, *length, most
    return found


def read_cosyvoice(docs):
    models = re.findall(r"\[(cosyvoice-v3[\w.\-]*)\]\(", fetch(docs, "model-list-speech-synthesis"))
    if not models:
        return {}
    guide = fetch(docs, "non-realtime-tts-user-guide")
    guide = guide[guide.index("## Supported models"):]
    tabs = re.findall(r'<Tab title="([^"]+)">(.*?)</Tab>', guide, re.S)
    api = fetch(docs, "cosyvoice-tts-http-api")
    aigc = re.findall(r"cosyvoice-[\w.\-]*\w", find(r"(?s)enable\\_aigc\\_tag.*?Supported only by ([^\n]*)\.\n", api, "who takes the AIGC tag").group(1))
    ranges = {key: find(rf"(?s)<code>{key.replace('_', chr(92) * 2 + '_')}</code>.*?Range: \\\[([\d.]+), ([\d.]+)\]", api,
                        f"the range of {key}").groups() for key in ("bit_rate", "volume", "rate", "pitch", "seed")}
    voices = fetch(docs, "cosyvoice-voice-list")
    found = {}
    for model in models:
        regions = {TITLES[t] for t, body in tabs if re.search(rf"\*\*CosyVoice\*\*:.*{re.escape(model)}(,|$)", body, re.M)}
        if not regions:
            sys.exit(f"{model}: the user guide offers it in no region")
        section = re.search(rf"(?s)\n## {re.escape(model)} .*?(?=\n## |\Z)", voices)
        voice = section and re.search(r"voice parameter</strong>: <code>(\w+)</code>", section.group(0))
        found[model] = regions, voice and voice.group(1), model in aigc, ranges
    return found


def read_style(docs):
    page = re.search(r"\[video-style-transform\]\(/help/en/model-studio/([\w\-]+)\)", fetch(docs, "model-list-video-generation"))
    if not page:
        return ()
    ref = fetch(docs, "video-style-transform-api-reference")
    find(r"api/v1/services/aigc/video-generation/video-synthesis", ref, "the video style transform's address")
    styles = re.findall(r"(?m)^ *- (\d+): ([^\n,]+)", find(r"(?s)<strong>style</strong>(.*?)<strong>video", ref, "the styles").group(1))
    if not styles:
        sys.exit("The video style transform reference no longer lists its styles; nothing changed")
    return regions_of(docs, "video-style-transform", page.group(1)), styles


def read_vidu_startend(docs):
    listing = fetch(docs, "model-list-video-generation", zh=True)
    pages = dict(re.findall(r"\[vidu/([\w.\-]+?)\\?_start-end2video\]\(/zh/model-studio/([\w\-]+)\)", listing))
    if not pages:
        sys.exit("The China video list has no Vidu start-end entry; nothing changed")
    ref = fetch(docs, "vidu-keyframe-to-video-api-reference", zh=True).replace("\\", "").replace("`", "")
    res = find(r"生成视频的分辨率。可选值：\s*((?:- \w+[^\n]*\s*)+)", ref, "the start-end resolutions").group(1)
    res_default = find(r"(\w+)：默认值", res, "the default start-end resolution").group(1)
    audio = find(r"<strong>audio</strong>[^\n]*\s*<strong>支持模型</strong>：([^\n]*)", ref, "which Vidu models make sound").group(1)
    durations = re.findall(r"- (vidu/[^\n：]+)：取值为\[(\d+), (\d+)]之间的整数。默认值为(\d+)", ref)
    vidu = {}
    for model, slug in pages.items():
        name = f"vidu/{model}_start-end2video"
        duration = next((found for names, *found in durations if name in names.split("、")), None)
        if not duration:
            sys.exit(f"The reference no longer says {model}'s duration")
        vidu[model] = (regions_of(docs, model, slug, zh=True), re.findall(r"- (\w+)", res), res_default, duration,
                       name in re.findall(r"[\w./\-]+", audio))
    return vidu


def read_repaint(docs):
    if not re.search(r"\[wanx-style-repaint-v1\]\(", fetch(docs, "model-list-image-generation", zh=True)):
        return ()
    ref = fetch(docs, "portrait-style-redraw-api-reference", zh=True)
    section = find(r"(?s)<strong>style\\_index</strong>(.*?)<strong>style\\_ref\\_url</strong>", ref, "what style_index is").group(1)
    styles = [int(n) for n in re.findall(r"(?m)^ *- (-?\d+)：", section)]
    if not styles:
        sys.exit("The reference no longer lists the portrait styles; nothing changed")
    return regions_of(docs, "wanx-style-repaint-v1", "wanx-style-repaint-v1", zh=True), styles


def read_painting(docs):
    if not re.search(r"\[wanx-x-painting\]\(", fetch(docs, "model-list-image-generation", zh=True)):
        return ()
    ref = fetch(docs, "vary-region-api-reference", zh=True)
    styles = re.findall(r"(?m)^ *- \\(<[a-z0-9 ]+>)：", ref)
    if not styles:
        sys.exit("The reference no longer lists the inpainting styles; nothing changed")
    most = find(r"长度不超过(\d+)个字符", ref, "how long an inpainting prompt may be").group(1)
    return regions_of(docs, "wanx-x-painting", "wanx-x-painting", zh=True), styles, most


def read_virtualmodel(docs):
    listing = fetch(docs, "model-list-image-generation", zh=True)
    models = [m for m in VIRTUALMODEL if re.search(rf"\[{m}\]\(", listing)]
    if not models:
        return {}
    ref = fetch(docs, "virtual-model-api-details", zh=True)
    section = find(r"(?s)predefined\\_face\\_id</strong>(.*?)<strong>face\\_image", ref, "what predefined_face_id is").group(1)
    faces = re.findall(r"(?m)^ *- (\w+)$", section)
    if not faces:
        sys.exit("The reference no longer lists the preset faces; nothing changed")
    bg = find(r"(?s)bgstyle\\_scale</strong>.*?默认([\d.]+)。", ref, "the default bgstyle_scale").group(1)
    ratios = re.findall(r"- (\d+:\d+)", find(r"(?s)aspect\\_ratio</strong>(.*?)</Accordion>", ref, "the aspect ratios").group(1))
    if not ratios:
        sys.exit("The reference no longer lists the aspect ratios; nothing changed")
    found = {}
    for model in models:
        version = "V2" if model.endswith("v2") else "V1"
        sizes = find(rf"{version}版本可选值：(\d+)和(\d+)", ref, f"{model}'s short sides").groups()
        found[model] = regions_of(docs, model, model, zh=True), sizes, faces, bg, ratios
    return found


def read_vidu_t2v(docs):
    listing = fetch(docs, "model-list-video-generation", zh=True)
    pages = {m: slug for m, slug in re.findall(r"\[vidu/([\w.\-]+?)\\?_text2video\]\(/zh/model-studio/([\w\-]+)\)", listing)
             if m in VIDU_T2V}
    if not pages:
        sys.exit("The China video list has no Vidu text-to-video entry; nothing changed")
    ref = fetch(docs, "vidu-text-to-video-api-reference", zh=True).replace("\\", "").replace("`", "")
    res = find(r"分辨率档位。可选值：\s*((?:- \w+[^\n]*\s*)+)", ref, "the text-to-video resolutions").group(1)
    res_default = find(r"(\w+)：默认值", res, "the default text-to-video resolution").group(1)
    audio = find(r"<strong>audio</strong>[^\n]*\s*<strong>支持模型</strong>：([^\n]*)", ref, "which Vidu models make sound").group(1)
    durations = re.findall(r"- (vidu/[^\n：]+)：取值为\[(\d+), (\d+)]之间的整数，默认值为(\d+)", ref)
    sizes, tier = [], None
    for row in re.findall(r"<tr>(.*?)</tr>", find(r"(?s)<table[^\n]*?分辨率档位.*?</table>", ref, "the size table").group(0), re.S):
        cells = re.findall(r"<p>([\w:*]+)</p>", row)
        if len(cells) == 3:
            tier = cells[0]
        if len(cells) >= 2 and "*" in cells[-1]:
            sizes.append((cells[-1], f"{cells[-1]} ({tier}, {cells[-2]})"))
    vidu = {}
    for model, slug in pages.items():
        name = f"vidu/{model}_text2video"
        duration = next((found for names, *found in durations if name in names.split("、")), None)
        if not duration:
            sys.exit(f"The reference no longer says {model}'s duration")
        vidu[model] = (regions_of(docs, model, slug, zh=True), re.findall(r"- (\w+)", res), res_default, sizes, duration,
                       name in re.findall(r"[\w./\-]+", audio))
    return vidu


def unsaved(read, docs):
    try:
        return read(docs)
    except FileNotFoundError:  # a saved folder without these pages leaves their files as they are
        return None


def read_all(docs):
    listing = fetch(docs, "model-list-image-generation")
    pages = re.findall(r"\[(qwen-image-[\w.\-]+)\]\(/help/en/model-studio/([\w\-]+)\)", listing)
    if not pages:
        sys.exit("The picture list has no Qwen-Image entry; nothing changed")
    ref = fetch(docs, REFERENCE)
    new = re.findall(r"\d\.\d", find(r"Qwen-Image ([\d., and]+) use the same endpoints", ref, "which models share it").group(1))
    a, b, big, c, small = find(
        r"Qwen-Image ([\d.]+) and the ([\d.]+) series accept 1 to (\d+) reference images\. The ([\d.]+) series accepts 1 to (\d+)\.",
        ref, "how many pictures each series takes").groups()
    rules = {
        "new": new, "most": {a: int(big), b: int(big), c: int(small)},
        "negative": find(r"`negative_prompt` \(([\d.]+) series only\)", ref, "who takes negative_prompt").group(1),
        "rgba": find(r"`force_rgba` \(([\d.]+) only\)", ref, "who takes force_rgba").group(1),
        "agent": find(r"Qwen-Image ([\d.]+) defaults to `agent`", ref, "who defaults to agent").group(1),
    }
    models = {model: regions_of(docs, model, slug) for model, slug in pages}
    return models, rules, *read_wan(docs, listing), *read_old(docs, listing), read_zimage(docs, listing), read_kling(docs), read_vidu(docs, listing), read_sketch(docs), read_poster(docs), read_imageedit(docs), read_translate(docs), read_erase(docs), unsaved(read_pixverse, docs), {m: unsaved(lambda d: read_pixverse_zh(d, m), docs) for m in PIXVERSE_ZH}, unsaved(read_vidu_i2v, docs), unsaved(read_vidu_r2v, docs), unsaved(read_wan3, docs), unsaved(read_lipsync, docs), unsaved(read_motioncontrol, docs), unsaved(read_upscale, docs), unsaved(read_wan21, docs), unsaved(read_wan26, docs), unsaved(lambda d: read_wan21(d, WAN22_I2V), docs), unsaved(lambda d: read_wan21(d, WAN25_T2V), docs), unsaved(read_wan25_i2v, docs), unsaved(read_wan22_s2v, docs), unsaved(read_animate, docs), unsaved(read_videoretalk, docs), unsaved(read_cosyvoice, docs)


def q(s):
    return json.dumps(s, ensure_ascii=False)


def boolean(key, name, default, note):
    return f'[params.{key}]\nlabel = "{name}"\ntype = "boolean"\ndefault = {default}\nnote = {q(note)}\n'


def header(model, label, description, endpoint=None):
    return (f'id = {q(model)}\nlabel = {q(label)}\ncategory = "IMG"\nplatform = "alibaba"\nendpoint = {q(endpoint or model)}\n'
            f'description = {q(description)}\n\n'
            '[pricing]\nnote = "unset — take the price from the provider\'s own pricing page before shipping"\n\n'
            '[general]\nkind = "image"\nprompt = "required"\n')


def size_param(default, sizes, note):
    opts = "".join(f'  {{ value = "{v}", label = "{n}" }},\n' for v, n in sizes)
    return (f'[params.size]\nlabel = "Size"\ntype = "select"\ndefault = "{default}"\noptions = [\n{opts}]\n'
            f'note = {q(note)}\n')


SEED = '[params.seed]\nlabel = "Seed"\ntype = "integer"\nmin = 0\nmax = 2147483647\nnote = "Random when empty."\n'


def address_params(regions):
    offered = [r for r in REGIONS if r in regions]
    default = next(r for r in ("eu-central-1", "ap-southeast-1", "cn-beijing", "us-east-1") if r in offered)
    opts = "".join(f'  {{ value = "{r}", label = "{REGIONS[r]}" }},\n' for r in offered)
    return [f'[params.region]\nlabel = "Region"\ntype = "select"\ndefault = "{default}"\noptions = [\n{opts}]\n'
            'note = "The region your workspace and API key belong to."\n',
            '[params.workspace_id]\nlabel = "Workspace ID"\ntype = "text"\n'
            'note = "From the workspace settings in the Model Studio console; ALIBABA_WORKSPACE_ID when empty."\n']


def render_wan(model, regions, most, label, description):
    label = label or WAN[model]
    pictures = most[model[3:6]]
    words_only = model == "wan2.6-t2i"
    if not description:
        what = ("pictures from words" if words_only else f"edits from 1 to {pictures} pictures" if model == "wan2.6-image"
                else f"pictures from words and from up to {pictures} pictures")
        description = f"{label}: {what}, through Alibaba Cloud Model Studio."
    parts = [header(model, label, description) + ("" if words_only else f"max_images = {pictures}\n")]
    if words_only:
        parts.append(size_param("1280*1280", T2I_SIZES, "Output size."))
    elif model == "wan2.6-image":
        parts.append(size_param("1K", [("1K", "1K"), ("2K", "2K")], "Output size, in the last picture's shape."))
    else:
        pro = model.endswith("-pro")
        parts.append(size_param("2K", [(s, s) for s in ("1K", "2K", "4K")[:3 if pro else 2]],
                                "Output size. 4K takes words only, no pictures." if pro else "Output size."))
    parts.append('[params.n]\nlabel = "Pictures"\ntype = "integer"\ndefault = 1\nmin = 1\nmax = 4\n')
    if model.startswith("wan2.6"):
        parts.append('[params.negative_prompt]\nlabel = "Negative prompt"\ntype = "text"\nnote = "What the picture should not show."\n')
        parts.append(boolean("prompt_extend", "Prompt extend", "true", "Let Alibaba rewrite the words before drawing."))
    else:
        parts.append(boolean("thinking_mode", "Thinking mode", "true", "Let the model reason before drawing."))
    parts.append(boolean("watermark", "Watermark", "false", "Add a watermark."))
    parts.append(SEED)
    return "\n".join(parts + address_params(regions))


def render_old(model, regions, most, label, description):
    label = label or OLD_WAN[model]
    edits = model == "wan2.5-i2i-preview"
    if not description:
        what = f"edits from 1 to {most} pictures" if edits else "pictures from words"
        description = f"{label}: {what}, through Alibaba Cloud Model Studio."
    parts = [header(model, label, description) + (f"max_images = {most}\n" if edits else "")]
    if edits:
        parts.append(size_param("auto", I2I_SIZES, "Auto: the last picture's shape."))
    elif model.startswith("wan2.5"):
        parts.append(size_param("1280*1280", T2I_SIZES, "Output size."))
    else:
        parts.append(size_param("1024*1024", OLD_SIZES, "Output size."))
    parts.append('[params.n]\nlabel = "Pictures"\ntype = "integer"\ndefault = 1\nmin = 1\nmax = 4\n')
    parts.append('[params.negative_prompt]\nlabel = "Negative prompt"\ntype = "text"\nnote = "What the picture should not show."\n')
    parts.append(boolean("prompt_extend", "Prompt extend", "true", "Let Alibaba rewrite the words before drawing."))
    parts.append(boolean("watermark", "Watermark", "false", "Add a watermark."))
    parts.append(SEED)
    return "\n".join(parts + address_params(regions))


def render_zimage(regions, default, sizes, most, label, description):
    label = label or "Z-Image Turbo"
    description = description or f"{label}: pictures from words, through Alibaba Cloud Model Studio."
    parts = [header("z-image-turbo", label, description) + f"max_prompt = {most}\n"]
    parts.append(size_param(default, sizes, "Output size."))
    parts.append(boolean("prompt_extend", "Prompt extend", "false",
                         "Let Alibaba rewrite the words before drawing. A picture then costs twice as much."))
    parts.append(SEED)
    return "\n".join(parts + address_params(regions))


def select(key, name, default, options, note=None):
    opts = "".join(f'  {{ value = "{v}", label = "{n}" }},\n' for v, n in options)
    return (f'[params.{key}]\nlabel = "{name}"\ntype = "select"\ndefault = "{default}"\noptions = [\n{opts}]\n'
            + (f"note = {q(note)}\n" if note else ""))


def render_kling(model, spec, label, description):
    label = label or KLING[model]
    description = description or f"{label}, through Alibaba Cloud Model Studio (Beijing only)."
    regions = spec[0]
    region = select("region", "Region", "cn-beijing", [(r, REGIONS[r]) for r in REGIONS if r in regions],
                    "Kling long pictures run in Beijing only." if "long" in model else "Kling pictures run in Beijing only.")
    workspace = address_params(regions)[1]
    if "long" in model:
        _, skills, (lengths, length), (res, res_default) = spec
        parts = [header(model, label, description, "kling/" + model),
                 select("skill", "Page", skills[0], [(v, LONG_LABELS[v]) for v in skills],
                        "A web page takes up to two pictures: the first sets the style, the second is the subject. "
                        "A shop page needs one to three pictures of the product."),
                 select("length", "Length", length, [(v, LONG_LABELS[v]) for v in lengths],
                        "Shop page only: about 2-5, 6-10 or 11-18 sections."),
                 select("resolution", "Resolution", res_default, [(v, v.upper()) for v in res])]
        return "\n".join(parts + [region, workspace])
    _, (ratios, ratio), (res, res_default), most, series = spec
    parts = [header(model, label, description, "kling/" + model),
             f'[params.n]\nlabel = "Pictures"\ntype = "integer"\ndefault = 1\nmin = 1\nmax = {most}\n'
             + ('note = "Single pictures only; a series takes Series amount."\n' if series else ""),
             select("aspect_ratio", "Aspect ratio", ratio, [(v, "Auto" if v == "auto" else v) for v in ratios]),
             select("resolution", "Resolution", res_default, [(v, v.upper()) for v in res])]
    if series:
        top, default, auto = series
        parts.append(select("result_type", "Result", "single", [("single", "Single pictures"), ("series", "Series")]))
        if auto:
            parts.append(select("series_amount", "Series amount", default,
                                [(str(i), str(i)) for i in range(2, top + 1)] + [("auto", "Auto (2-9)")], "Series only."))
        else:
            parts.append(f'[params.series_amount]\nlabel = "Series amount"\ntype = "integer"\ndefault = {default}\n'
                         f'min = 2\nmax = {top}\nnote = "Series only."\n')
    return "\n".join(parts + [region, workspace])


def render_kling_video(model, regions, modes, mode, duration, label, description):
    omni = "omni" in model
    label = label or KLING_VIDEO[model]
    source = "words, a first and last frame, reference pictures or a reference video" if omni else "words or from a first and last frame"
    description = description or f"{label}: video from {source}, through Alibaba Cloud Model Studio (Beijing only)."
    low, high, default = duration
    slots = '"reference_image", "reference_video"'
    parts = [header(model, label, description, f"kling/{model}")
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             + 'image_url_param = "image_urls"\n'
             + (f'slots = [{slots}]\nmedia_lists = ["image_urls", {slots}]\n' if omni else 'media_lists = ["image_urls"]\n')
             + 'duration_param_name = "duration"\nmax_prompt = 2500\n',
             select("mode", "Mode", mode, [(v, f"{v} ({size})") for v, size in modes]),
             select("aspect_ratio", "Aspect ratio", "16:9", [(v, v) for v in ("16:9", "9:16", "1:1")], "A first frame sets the shape itself."),
             f'[params.duration]\nlabel = "Duration"\ntype = "integer"\ndefault = {default}\nmin = {low}\nmax = {high}\n'
             f'note = "Seconds.{" At most 10 with a reference video." if omni else ""}"\n',
             boolean("audio", "Audio", "false", "Generate sound with the video." + (" Not with a reference video." if omni else "")),
             boolean("watermark", "Watermark", "false", "Also save a copy with a watermark."),
             boolean("multi_shot", "Multi-shot", "false", "Several shots, planned by the model."),
             '[params.negative_prompt]\nlabel = "Negative prompt"\ntype = "text"\nmax_length = 2500\nnote = "What the video should not show."\n']
    return "\n".join(parts + address_params(regions))


def render_vidu(model, regions, sizes, label, description):
    label = label or VIDU[model]
    description = description or f"{label}: pictures from words and from up to {16 if 'i2.5' in model else 14} pictures, through Alibaba Cloud Model Studio."
    parts = [header(f"{model}-reference2image", label, description, f"vidu/{model}_reference2image")]
    watermark = boolean("watermark", "Watermark", "false", "Add a watermark.")
    if "i2.5" in model:  # sizes is the most pictures here; mask is left out: the wizard has no slot for an edit area
        shapes = ("1024*1024", "1280*720", "720*1280", "1536*1024", "1024*1536", "2048*2048", "2560*1440", "1440*2560", "3840*2160", "2160*3840")
        parts += [size_param("auto", [("auto", "Auto"), *((v, v) for v in shapes)], "Output size, width*height. Auto lets the model decide."),
                  f'[params.n]\nlabel = "Pictures"\ntype = "integer"\ndefault = 1\nmin = 1\nmax = {sizes}\n',
                  select("quality", "Quality", "auto", [(v, v) for v in ("auto", "Lite", "Std", "Pro", "Prime", "Ultra")]),
                  select("background", "Background", "auto", [(v, v) for v in ("auto", "opaque", "transparent")],
                         "Transparent needs png or webp."),
                  select("output_format", "Format", "png", [(v, v) for v in ("png", "jpeg", "webp")]),
                  SEED.replace("when empty.", "when empty or 0."), watermark]
    elif model == "viduq3.1-fast":  # no seed: it does nothing for this model
        resolutions, ratios = sizes
        parts += [select("resolution", "Resolution", "1K", [(v, v) for v in resolutions]),
                  select("aspect_ratio", "Aspect ratio", "auto", [(v, "Auto" if v == "auto" else v) for v in ratios]),
                  watermark]
    else:
        parts += [size_param("1024*1024", sizes, "Output size, width*height."), watermark,
                  SEED.replace("when empty.", "when empty or 0.")]
    return "\n".join(parts + address_params(regions))


def render_sketch(regions, styles, label, description):
    label = label or "Wan Sketch to Image Lite"
    description = description or f"{label}: a picture drawn from a sketch and words, through Alibaba Cloud Model Studio."
    parts = [header("wanx-sketch-to-image-lite", label, description) + "max_images = 1\n",
             select("style", "Style", "<auto>", [(v, v[1:-1]) for v in styles]),
             select("size", "Size", "768*768", [("768*768", "768×768 (1:1)")]),
             '[params.n]\nlabel = "Pictures"\ntype = "integer"\ndefault = 1\nmin = 1\nmax = 4\n',
             '[params.sketch_weight]\nlabel = "Sketch weight"\ntype = "integer"\ndefault = 10\nmin = 0\nmax = 10\n'
             'note = "How closely the picture follows the sketch: 10 is closest."\n',
             boolean("sketch_extraction", "Extract sketch", "false", "Turn on when the picture is a photo, not line art: its edges become the sketch.")]
    return "\n".join(parts + address_params(regions))


def render_poster(regions, styles, most, low, high, label, description):
    label = label or "Wan Poster Generation"
    description = description or f"{label}: a poster with its title and words laid out, through Alibaba Cloud Model Studio. Alibaba offers it as a free trial only."
    words = [f'[params.{key}]\nlabel = "{name}"\ntype = "text"\nmax_length = {most[key]}\n'
             for key, name in (("title", "Title"), ("sub_title", "Subtitle"), ("body_text", "Body text"))]
    parts = [header("wanx-poster-generation-v1", label, description) + "max_images = 0\n", *words,
             select("wh_ratios", "Layout", "横版", [("横版", "Landscape (横版)"), ("竖版", "Portrait (竖版)")]),
             select("lora_name", "Style", "", [("", "None"), *((v, v) for v in styles)]),
             '[params.lora_weight]\nlabel = "Style weight"\ntype = "number"\ndefault = 0.8\nmin = 0\nmax = 1\n'
             'note = "Closer to 1 shows the style more. Needs a style."\n',
             '[params.ctrl_ratio]\nlabel = "Blank space weight"\ntype = "number"\ndefault = 0.7\nmin = 0\nmax = 1\n'
             'note = "Closer to 1 leaves more room for the words, but may harm the background."\n',
             '[params.ctrl_step]\nlabel = "Blank space steps"\ntype = "number"\ndefault = 0.7\nmin = 0.01\nmax = 1\n'
             'note = "Above 0, up to 1. Closer to 1 leaves more room for the words, but may harm the background."\n',
             boolean("creative_title_layout", "Creative title layout", "false", "Lay the title out creatively."),
             f'[params.generate_num]\nlabel = "Posters"\ntype = "integer"\ndefault = 1\nmin = {low}\nmax = {high}\n']
    return "\n".join(parts + address_params(regions))


def render_imageedit(regions, functions, label, description):
    label = label or "Wanx 2.1 Image Edit"
    description = description or f"{label}: edits a picture by words, with a mask, or by one of {len(functions)} functions, through Alibaba Cloud Model Studio."

    def number(key, name, typ, default, low, high, note):
        return (f'[params.{key}]\nlabel = "{name}"\ntype = "{typ}"\ndefault = {default}\nmin = {low}\nmax = {high}\n'
                f'note = {q(note)}\n')

    parts = [header("wanx2.1-imageedit", label, description) + "max_images = 2\n",
             select("function", "Function", "description_edit", [(f, f) for f in functions],
                    "The first picture is the one edited. description_edit_with_mask also takes a second, the mask."),
             '[params.n]\nlabel = "Pictures"\ntype = "integer"\ndefault = 1\nmin = 1\nmax = 4\n',
             SEED, boolean("watermark", "Watermark", "false", "Add a watermark."),
             number("strength", "Strength", "number", 0.5, 0, 1, "stylization_all and description_edit only."),
             *(number(f"{side}_scale", f"{side.capitalize()} scale", "number", 1.0, 1, 2, "expand only.")
               for side in ("top", "bottom", "left", "right")),
             number("upscale_factor", "Upscale factor", "integer", 1, 1, 4, "super_resolution only."),
             boolean("is_sketch", "Sketch", "false", "doodle only: the picture is a line drawing.")]
    return "\n".join(parts + address_params(regions))


def render_vace(model, regions, most, longest, default, sizes, conditions, label, description):
    label = label or f"{model.split('2.1')[0].capitalize()} 2.1 VACE Plus"
    description = description or f"{label}: video from words and 1 to {most} reference pictures, through Alibaba Cloud Model Studio."
    parts = [header(model, label, description)
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             + f'image_url_param = "image_urls"\nmedia_lists = ["image_urls"]\nslots = ["reference_video"]\nmax_images = {most}\nmax_prompt = {longest}\n',
             select("function", "Function", "image_reference", [(f, f) for f in ("image_reference", "video_repainting")],
                    "video_repainting films the reference_video anew, with at most 1 picture."),
             size_param(default, [(f"{w}*{h}", f"{w}×{h} ({ratio})") for w, h, ratio in sizes], "Output size."),
             boolean("last_picture_background", "Last picture is the background", "false", "Off: every picture is a subject."),
             select("control_condition", "Control condition", conditions[0], [(c, c) for c in conditions],
                    "video_repainting only: what to take from the clip."),
             '[params.strength]\nlabel = "Strength"\ntype = "number"\ndefault = 1.0\nmin = 0\nmax = 1\n'
             'note = "video_repainting only: how closely to follow the clip."\n',
             boolean("prompt_extend", "Prompt extend", "true", "Let Alibaba rewrite the words before filming."),
             boolean("watermark", "Watermark", "false", "Add a watermark."), SEED]
    return "\n".join(parts + address_params(regions))


def render_vace_edit(model, regions, longest, default, sizes, modes, mode, ratio, label, description):
    label = label or f"{model.split('2.1')[0].capitalize()} 2.1 VACE Plus Local Edit"
    description = description or f"{label}: a video changed inside a mask by words and optionally one picture, through Alibaba Cloud Model Studio."
    head = (header(model, label, description, f"{model}-video-edit").replace(f'id = "{model}"', f'id = "{model}-video-edit"')
            .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"'))
    parts = [head + 'slots = ["reference_video", "mask_image", "mask_video", "reference_image"]\nrequired_slots = ["reference_video"]\n'
             f'api_model = {q(model)}\nmax_prompt = {longest}\n',
             size_param(default, [(f"{w}*{h}", f"{w}×{h} ({ratio_})") for w, h, ratio_ in sizes], "Output size."),
             select("control_condition", "Control condition", "none", [(c, c) for c in ("none", "posebodyface", "depth")],
                    "What to take from the input video: nothing, face and body movements, or composition and motion."),
             select("mask_type", "Mask type", "tracking", [(t, t) for t in ("tracking", "fixed")],
                    "With a mask picture: tracking follows the moving subject, fixed stays put."),
             f'[params.expand_ratio]\nlabel = "Expand ratio"\ntype = "number"\ndefault = {ratio}\nmin = 0\nmax = 1\n'
             'note = "Tracking only: how far the mask grows outward."\n',
             select("expand_mode", "Expand mode", mode, [(m, m) for m in modes], "Tracking only: the shape of the mask area."),
             '[params.mask_frame_id]\nlabel = "Mask frame"\ntype = "integer"\ndefault = 1\nmin = 1\n'
             'note = "With a mask picture: the frame of the video it fits."\n',
             boolean("prompt_extend", "Prompt extend", "true", "Let Alibaba rewrite the words before filming."),
             boolean("watermark", "Watermark", "false", "Add a watermark."), SEED]
    return "\n".join(parts + address_params(regions))


def render_vace_outpaint(model, regions, longest, low, high, label, description):
    label = label or f"{model.split('2.1')[0].capitalize()} 2.1 VACE Plus Outpainting"
    description = description or f"{label}: a video's frame widened up, down, left and right and filled in by words, through Alibaba Cloud Model Studio."
    head = (header(model, label, description, f"{model}-video-outpainting").replace(f'id = "{model}"', f'id = "{model}-video-outpainting"')
            .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"'))
    parts = [head + 'slots = ["reference_video"]\nrequired_slots = ["reference_video"]\n'
             f'api_model = {q(model)}\nmax_prompt = {longest}\n']
    parts += [f'[params.{side}_scale]\nlabel = "{side.capitalize()} scale"\ntype = "number"\ndefault = {low}\nmin = {low}\nmax = {high}\n'
              f'note = "How far the frame is widened {side}ward; {low} widens nothing."\n' for side in ("top", "bottom", "left", "right")]
    parts += [boolean("prompt_extend", "Prompt extend", "true", "Let Alibaba rewrite the words before filming."),
              boolean("watermark", "Watermark", "false", "Add a watermark."), SEED]
    return "\n".join(parts + address_params(regions))


def render_vace_extend(model, regions, longest, conditions, label, description):
    label = label or f"{model.split('2.1')[0].capitalize()} 2.1 VACE Plus Video Extension"
    description = description or f"{label}: a video continued from or between frames and clips, by words, through Alibaba Cloud Model Studio."
    head = (header(model, label, description, f"{model}-video-extension").replace(f'id = "{model}"', f'id = "{model}-video-extension"')
            .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"'))
    parts = [head + 'slots = ["first_frame", "last_frame", "first_clip", "last_clip", "reference_video"]\n'
             f'api_model = {q(model)}\nmax_prompt = {longest}\n',
             select("control_condition", "Control condition", "posebodyface", [(c, c) for c in conditions],
                    "With a reference_video only: what to take from its motion."),
             boolean("prompt_extend", "Prompt extend", "true", "Let Alibaba rewrite the words before filming."),
             boolean("watermark", "Watermark", "false", "Add a watermark."), SEED]
    return "\n".join(parts + address_params(regions))


def render_translate(model, regions, source, target, label, description):
    label = label or ("Qwen-MT Image 2.0" if model.endswith("2.0") else "Qwen-MT Image")
    description = description or f"{label}: translates the words in one picture into another language, through Alibaba Cloud Model Studio."
    parts = [header(model, label, description).replace('prompt = "required"', 'prompt = "none"') + "max_images = 1\n",
             select("source_lang", "Source language", "auto", [(c, c) for c in ["auto", *source]]),
             select("target_lang", "Target language", "en", [(c, c) for c in target]),
             '[params.domain_hint]\nlabel = "Domain hint"\ntype = "text"\nnote = "Optional: say what the picture is, in English, to steer the translation."\n',
             boolean("image_segment", "Skip subjects", "false", "Leave the subjects (people, objects) in the picture alone and translate only the words around them.")]
    return "\n".join(parts + address_params(regions))


def render_erase(regions, switches, label, description):
    label = label or "Image Erase Completion"
    description = description or f"{label}: erases what a mask marks in a picture and fills the gap, through Alibaba Cloud Model Studio."
    notes = {"fast_mode": ("Fast mode", "false", "About four times quicker, with less detail."),
             "dilate_flag": ("Dilate the mask", "true", "On when a program made the erase mask, off when you painted it by hand."),
             "add_watermark": ("Watermark", "false", "Add a watermark.")}
    parts = [header("image-erase-completion", label, description).replace('prompt = "required"', 'prompt = "none"') + "max_images = 3\n",
             *(boolean(k, notes[k][0], notes[k][1], notes[k][2]) for k in switches)]
    return "\n".join(parts + address_params(regions))


def render_pixverse(kind, regions, top, label, description):
    ratios = ["16:9", "4:3", "1:1", "3:4", "9:16", "3:2", "2:3", "21:9"]
    parts = [header(f"pixverse-v6-{kind}", label, description, f"pixverse/pixverse-v6-{kind}")
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             + PIXVERSE[kind][1] + 'duration_param_name = "duration"\n',
             select("resolution", "Resolution", "720P", [(v, v) for v in ("360P", "540P", "720P", "1080P")], "Output resolution.")]
    if kind in ("t2v", "r2v"):
        parts.append(select("ratio", "Aspect ratio", "16:9", [(v, v) for v in ratios]))
    if kind in ("t2v", "it2v"):
        parts.append(select("shot_type", "Shots", "single", [("single", "single"), ("multi", "multi")], "One continuous shot or several."))
    parts += [f'[params.duration]\nlabel = "Duration"\ntype = "integer"\ndefault = 5\nmin = 1\nmax = {top}\nnote = "Seconds."\n',
              boolean("audio", "Audio", "false", "Generate sound with the video."),
              boolean("watermark", "Watermark", "false", "Add a watermark."), SEED]
    return "\n".join(parts + address_params(regions))


def render_pixverse_zh(model, regions, top, label, description):
    name, low, longest, tiers = PIXVERSE_ZH[model]
    ratios = ["16:9", "4:3", "1:1", "3:4", "9:16", "3:2", "2:3", "21:9"]
    kind = model.removesuffix("-omni").rsplit("-", 1)[1]
    lines = PIXVERSE[kind][1]
    if model == "pixverse-v7-r2v":
        ratios = ["auto", *ratios]
        duration = select("duration", "Duration", "5", [("auto", "auto"), *((n, n) for n in range(low, top + 1))], "Seconds.")
        slots = '["reference_image", "reference_video", "reference_audio"]'
        lines = f"slots = {slots}\nmedia_lists = {slots}\n"
    elif low is None:
        ratios = ratios[:5]
        duration = select("duration", "Duration", "5", [(v, v) for v in top], "Seconds.")
    else:
        duration = f'[params.duration]\nlabel = "Duration"\ntype = "integer"\ndefault = 5\nmin = {low}\nmax = {top}\nnote = "Seconds."\n'
    if model == "pixverse-v6-r2v-omni":
        ratios = ["auto", *ratios]
        slots = '["reference_image", "reference_video"]'
        lines = f"slots = {slots}\nmedia_lists = {slots}\n"
    what, source = {"t2v": ("Text to Video", "words"), "it2v": ("Image to Video", "one picture"),
                    "kf2v": ("Keyframe to Video", "a first and a last frame"),
                    "r2v": ("Reference to Video", {"pixverse-v7-r2v": "reference pictures, videos and sounds",
                                                    "pixverse-v6-r2v-omni": "reference pictures and videos"}.get(model, "reference pictures"))}[kind]
    parts = [header(model, label or f"{name} {what}",
                    description or f"{name} video from {source} through Alibaba Cloud Model Studio (Beijing only).", f"pixverse/{model}")
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             + lines + f'duration_param_name = "duration"\nmax_prompt = {longest}\n',
             select("resolution", "Resolution", "720P", [(v, v) for v in tiers], "Output resolution."),
             # A picture sets the shape itself.
             *([select("ratio", "Aspect ratio", "16:9", [(v, v) for v in ratios])] if kind not in ("it2v", "kf2v") else []),
             duration,
             boolean("audio", "Audio", "false", "Generate sound with the video."),
             boolean("watermark", "Watermark", "false", "Add a watermark."), SEED]
    return "\n".join(parts + address_params(regions))


def render_lipsync(regions, voices, most, label, description):
    label = label or "PixVerse Lip Sync"
    description = description or "PixVerse lip sync: the mouth in a clip follows a sound or spoken words, through Alibaba Cloud Model Studio (Beijing only)."
    parts = [header("pixverse-lipsync", label, description, "pixverse/pixverse-lipsync")
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             .replace('prompt = "required"', 'prompt = "optional"')
             + f'slots = ["reference_video", "reference_audio"]\nmax_prompt = {most}\n',
             select("voice", "Voice", "auto", [(v, v) for v in voices], "Speaks the words; not used when a sound is given."),
             boolean("watermark", "Watermark", "false", "Add a watermark.")]
    return "\n".join(parts + address_params(regions))


def render_motioncontrol(regions, tiers, label, description):
    label = label or "PixVerse Motion Control"
    description = description or "PixVerse motion control: the person in a picture makes the moves of a clip, through Alibaba Cloud Model Studio (Beijing only)."
    parts = [header("pixverse-motioncontrol", label, description, "pixverse/pixverse-motioncontrol")
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             .replace('prompt = "required"', 'prompt = "none"')
             + 'slots = ["reference_image", "reference_video"]\n',
             select("resolution", "Resolution", "720P", [(v, v) for v in tiers], "Output resolution."),
             boolean("watermark", "Watermark", "false", "Add a watermark.")]
    return "\n".join(parts + address_params(regions))


def render_upscale(regions, label, description):
    label = label or "PixVerse Video Upscale"
    description = description or "PixVerse video upscale: a clip made into a 4K video, through Alibaba Cloud Model Studio (Beijing only)."
    parts = [header("pixverse-upscale", label, description, "pixverse/pixverse-upscale")
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             .replace('prompt = "required"', 'prompt = "none"')
             + 'slots = ["reference_video"]\n',
             SEED, boolean("watermark", "Watermark", "false", "Add a watermark.")]
    address = address_params(regions)
    address[0] = re.sub(r'default = "[\w-]+"', 'default = "cn-beijing"', address[0])
    return "\n".join(parts + address)


def render_vidu_i2v(model, regions, res, res_default, duration, audio, label, description):
    label = label or f"{VIDU_I2V[model]} Image to Video"
    description = description or f"{VIDU_I2V[model]} video from one picture through Alibaba Cloud Model Studio (Beijing only)."
    low, high, default = duration
    parts = [header(f"{model}-img2video", label, description, f"vidu/{model}_img2video")
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             .replace('prompt = "required"', 'prompt = "optional"')
             + 'image_url_param = "image_urls"\nmedia_lists = ["image_urls"]\nduration_param_name = "duration"\n',
             select("resolution", "Resolution", res_default, [(v, v) for v in res], "Output resolution."),
             f'[params.duration]\nlabel = "Duration"\ntype = "integer"\ndefault = {default}\nmin = {low}\nmax = {high}\nnote = "Seconds."\n']
    if audio:
        parts.append(boolean("audio", "Audio", "false", "Generate sound with the video."))
    parts += [boolean("watermark", "Watermark", "false", "Add a watermark."), SEED]
    return "\n".join(parts + address_params(regions))


def render_vidu_r2v(model, regions, tiers, res_default, sizes, duration, audio, label, description):
    label = label or f"{VIDU_R2V[model]} Reference to Video"
    description = description or f"{VIDU_R2V[model]} video from reference pictures through Alibaba Cloud Model Studio (Beijing only)."
    low, high, default = duration
    slots = '["reference_image", "reference_video"]' if model == "viduq2-pro" else '["reference_image"]'
    options = {}
    for tier, size, ratio in sizes:
        options.setdefault(size, f"{size} ({tier}, {ratio})")  # 2K repeats two of the 1080P sizes
    parts = [header(f"{model}-reference2video", label, description, f"vidu/{model}_reference2video")
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             + f'slots = {slots}\nmedia_lists = {slots}\nduration_param_name = "duration"\n',
             select("resolution", "Resolution", res_default, [(v, v) for v in tiers], "Output resolution."),
             '[params.size]\nlabel = "Size"\ntype = "select"\noptions = [\n'
             + "".join(f'  {{ value = "{v}", label = "{n}" }},\n' for v, n in options.items())
             + ']\nnote = "Output size, width*height, of the chosen resolution; Alibaba picks it from the resolution when empty."\n',
             f'[params.duration]\nlabel = "Duration"\ntype = "integer"\ndefault = {default}\nmin = {low}\nmax = {high}\nnote = "Seconds."\n']
    if audio:
        parts.append(boolean("audio", "Audio", "false", "Generate sound with the video."))
    parts += [boolean("watermark", "Watermark", "false", "Add a watermark."), SEED]
    return "\n".join(parts + address_params(regions))


def render_vidu_startend(model, regions, res, res_default, duration, audio, label, description):
    label = label or f"{VIDU_I2V[model]} Start and End Frame to Video"
    description = description or (f"{VIDU_I2V[model]} video between a first and a last frame through Alibaba Cloud Model Studio "
                                  "(Beijing only).")
    low, high, default = duration
    parts = [header(f"{model}-start-end2video", label, description, f"vidu/{model}_start-end2video")
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             + 'image_url_param = "image_urls"\nmedia_lists = ["image_urls"]\nduration_param_name = "duration"\n',
             select("resolution", "Resolution", res_default, [(v, v) for v in res], "Output resolution."),
             f'[params.duration]\nlabel = "Duration"\ntype = "integer"\ndefault = {default}\nmin = {low}\nmax = {high}\nnote = "Seconds."\n']
    if audio:
        parts.append(boolean("audio", "Audio", "false", "Generate sound with the video."))
    parts += [boolean("watermark", "Watermark", "false", "Add a watermark."), SEED]
    return "\n".join(parts + address_params(regions))


def render_vidu_t2v(model, regions, res, res_default, sizes, duration, audio, label, description):
    label = label or f"{VIDU_T2V[model]} Text to Video"
    description = description or f"{VIDU_T2V[model]} video from words through Alibaba Cloud Model Studio (Beijing only)."
    low, high, default = duration
    parts = [header(f"{model}-text2video", label, description, f"vidu/{model}_text2video")
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             + 'duration_param_name = "duration"\n',
             select("resolution", "Resolution", res_default, [(v, v) for v in res], "Output resolution."),
             '[params.size]\nlabel = "Size"\ntype = "select"\noptions = [\n'
             + "".join(f'  {{ value = "{v}", label = "{n}" }},\n' for v, n in sizes)
             + ']\nnote = "Output size, width*height, of the chosen resolution; Alibaba picks it from the resolution when empty."\n',
             f'[params.duration]\nlabel = "Duration"\ntype = "integer"\ndefault = {default}\nmin = {low}\nmax = {high}\nnote = "Seconds."\n']
    if audio:
        parts.append(boolean("audio", "Audio", "false", "Generate sound with the video."))
    parts += [boolean("watermark", "Watermark", "false", "Add a watermark."), SEED]
    return "\n".join(parts + address_params(regions))


def render_wan3(model, regions, res_default, res, ratio, ratios, default, high, most, label, description):
    label = label or WAN3[model]
    description = description or f"{label}: video from words, frames or reference pictures, videos and sounds, through Alibaba Cloud Model Studio."
    parts = [header(model, label, description)
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             .replace('prompt = "required"', 'prompt = "optional"')
             + 'image_url_param = "image_urls"\n'
             'slots = ["first_frame", "last_frame", "reference_image", "reference_video", "reference_audio"]\n'
             'media_lists = ["image_urls", "reference_image", "reference_video", "reference_audio"]\n'
             f'duration_param_name = "duration"\nmax_prompt = {most}\n',
             select("resolution", "Resolution", res_default, [(v, v) for v in res], "Output resolution."),
             select("ratio", "Aspect ratio", ratio, [(v, v) for v in ratios], "`adaptive` follows the input media and the prompt."),
             f'[params.duration]\nlabel = "Duration"\ntype = "integer"\ndefault = {default}\nmin = -1\nmax = {high}\n'
             f'note = "Seconds, 2 to {high}; -1 lets the model choose."\n',
             boolean("audio", "Audio", "true", "Whether the video has sound."),
             boolean("prompt_extend", "Prompt extend", "true", "Let Alibaba rewrite the words before filming."),
             boolean("watermark", "Watermark", "false", "Add a watermark."), SEED]
    return "\n".join(parts + address_params(regions))


def render_wan25_i2v(regions, res, res_default, durations, duration, most, label, description):
    label = label or "Wan 2.5 Image to Video Preview"
    description = description or f"{label}: video from one picture, with an optional sound, through Alibaba Cloud Model Studio."
    parts = [header("wan2.5-i2v-preview", label, description)
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             .replace('prompt = "required"', 'prompt = "optional"')
             + 'image_url_param = "image_urls"\nslots = ["first_frame", "reference_audio"]\n'
             'media_lists = ["image_urls", "reference_audio"]\n'
             f'duration_param_name = "duration"\nmax_prompt = {most}\n',
             select("resolution", "Resolution", res_default, [(v, v) for v in res], "Output resolution."),
             select("duration", "Duration", duration, [(v, v) for v in durations], "Seconds."),
             '[params.negative_prompt]\nlabel = "Negative prompt"\ntype = "text"\nnote = "What the video should not show."\n',
             boolean("prompt_extend", "Prompt extend", "true", "Let Alibaba rewrite the words before filming."),
             boolean("watermark", "Watermark", "false", "Add a watermark."), SEED]
    return "\n".join(parts + address_params(regions))


def render_wan22_s2v(regions, res, res_default, detect, label, description):
    label = label or "Wan 2.2 Speech to Video"
    description = description or f"{label}: a talking or singing video from one picture of a person and one sound, through Alibaba Cloud Model Studio (Beijing only)."
    parts = [header("wan2.2-s2v", label, description)
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             .replace('prompt = "required"', 'prompt = "none"')
             + 'slots = ["reference_image", "reference_audio"]\n',
             select("resolution", "Resolution", res_default, [(v, v) for v in res], "Output resolution.")]
    if detect:
        parts.append(boolean("check_picture", "Check picture", "true", "Let Alibaba check the picture first."))
    return "\n".join(parts + address_params(regions))


def render_animate(model, regions, modes, label, description):
    label = label or ANIMATE[model]
    description = description or (f"{label}: the person in one picture makes the moves of one clip, through Alibaba Cloud Model Studio."
                                   if model.endswith("move") else
                                   f"{label}: the person in one picture takes the place of the person in one clip, through Alibaba Cloud Model Studio.")
    parts = [header(model, label, description)
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             .replace('prompt = "required"', 'prompt = "none"')
             + 'slots = ["reference_image", "reference_video"]\n',
             select("mode", "Mode", "wan-std", [(m, m) for m in modes]),
             boolean("check_image", "Check picture", "true", "Let Alibaba check the picture first."),
             boolean("watermark", "Watermark", "false", "Add a watermark.")]
    return "\n".join(parts + address_params(regions))


def render_videoretalk(regions, low, high, label, description):
    label = label or "VideoRetalk"
    description = description or f"{label}: the mouth of the person in a clip follows a new sound, through Alibaba Cloud Model Studio."
    parts = [header("videoretalk", label, description)
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             .replace('prompt = "required"', 'prompt = "none"')
             + 'slots = ["reference_video", "reference_audio", "reference_image"]\n',
             boolean("video_extension", "Video extension", "false", "Loop the clip, played backward then forward, to match a longer sound."),
             f'[params.query_face_threshold]\nlabel = "Face match"\ntype = "integer"\ndefault = 170\nmin = {low}\nmax = {high}\n'
             'note = "How strictly the face picture must match; larger is stricter. Only with a face picture."\n']
    return "\n".join(parts + address_params(regions))


def render_wan21(model, regions, sizes, res, durations, default, label, description):
    label = label or (WAN21 | WAN22_I2V | WAN25_T2V)[model]
    kind = model.split("-")[1]
    sound = model in WAN25_T2V
    source = {"t2v": "words, with an optional sound" if sound else "words", "i2v": "one picture", "kf2v": "a first and a last frame"}[kind]
    description = description or f"{label}: video from {source}, through Alibaba Cloud Model Studio."
    lines = "" if kind == "t2v" else 'image_url_param = "image_urls"\nmedia_lists = ["image_urls"]\n'
    if sound:
        lines = 'slots = ["reference_audio"]\n'
    head = (header(model, label, description)
            .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"'))
    if kind != "t2v":
        head = head.replace('prompt = "required"', 'prompt = "optional"')
    parts = [head + lines + f'duration_param_name = "duration"\nmax_prompt = {1500 if sound else 800}\n']
    if kind == "t2v":
        parts.append(size_param(default, [(f"{w}*{h}", f"{w}×{h} ({ratio})") for w, h, ratio in sizes], "Output size."))
    else:
        parts.append(select("resolution", "Resolution", default, [(v, v) for v in res], "Output resolution."))
    if durations:
        offered, default = durations
        parts.append(select("duration", "Duration", default, [(v, v) for v in offered], "Seconds."))
    parts += ['[params.negative_prompt]\nlabel = "Negative prompt"\ntype = "text"\nnote = "What the video should not show."\n',
              boolean("prompt_extend", "Prompt extend", "true", "Let Alibaba rewrite the words before filming."),
              boolean("watermark", "Watermark", "false", "Add a watermark."), SEED]
    return "\n".join(parts + address_params(regions))


def render_wan26(model, regions, res, least, most, label, description):
    r2v = "r2v" in model
    label = label or ("Wan 2.6 Reference to Video" + (" Flash" if model.endswith("flash") else "") if r2v else "Wan 2.6 Text to Video")
    description = description or ("Wan 2.6 video from reference pictures and videos, through Alibaba Cloud Model Studio." if r2v
                                  else "Wan 2.6 video from words, with an optional sound, through Alibaba Cloud Model Studio.")
    head = (header(model, label, description)
            .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"'))
    slots = '["reference_image", "reference_video"]' if r2v else '["reference_audio"]'
    parts = [head + f'slots = {slots}\nmedia_lists = {slots}\nduration_param_name = "duration"\n',
             select("resolution", "Resolution", "1080P" if "1080P" in res else res[0], [(v, v) for v in res], "Output resolution."),
             select("ratio", "Aspect ratio", "16:9", [(v, v) for v in WAN26_RATIOS]),
             f'[params.duration]\nlabel = "Duration"\ntype = "integer"\ndefault = 5\nmin = {least}\nmax = {most}\nnote = "Seconds."\n',
             select("shot_type", "Shots", "single", [("single", "Single shot"), ("multi", "Several shots")],
                    None if r2v else "Several shots needs prompt rewriting on.")]
    if model.endswith("flash"):  # its page prices a silent video
        parts.append(boolean("audio", "Sound", "true", "Make the video with sound."))
    if not r2v:
        parts.append(boolean("prompt_extend", "Prompt rewriting", "true", "Let Alibaba rewrite the prompt before generating."))
    parts += [boolean("watermark", "Watermark", "false", "Add a watermark."), SEED]
    if not r2v:
        parts.append('[params.negative_prompt]\nlabel = "Negative prompt"\ntype = "text"\nnote = "What the video should not show."\n')
    return "\n".join(parts + address_params(regions))


def render_wan27_edit(regions, res, res_default, least, high, most, label, description):
    label = label or "Wan 2.7 Video Edit"
    description = description or f"{label}: a clip changed by words and reference pictures, through Alibaba Cloud Model Studio."
    parts = [header("wan2.7-videoedit", label, description)
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             .replace('prompt = "required"', 'prompt = "optional"')
             + f'slots = ["reference_video", "reference_image"]\nduration_param_name = "duration"\nmax_prompt = {most}\n',
             select("resolution", "Resolution", res_default, [(v, v) for v in res], "Output resolution."),
             select("ratio", "Aspect ratio", "same", [("same", "Same as the clip"), *((v, v) for v in WAN26_RATIOS)]),
             f'[params.duration]\nlabel = "Duration"\ntype = "integer"\ndefault = 0\nmin = 0\nmax = {high}\n'
             f'note = "Seconds. 0 keeps the clip\'s length; {least} to {high} cuts it."\n',
             select("audio_setting", "Audio", "auto", [("auto", "auto"), ("origin", "origin")],
                    "auto lets the model decide; origin keeps the clip's own sound."),
             boolean("prompt_extend", "Prompt rewriting", "true", "Let Alibaba rewrite the prompt before generating."),
             boolean("watermark", "Watermark", "false", "Add a watermark."), SEED,
             '[params.negative_prompt]\nlabel = "Negative prompt"\ntype = "text"\nnote = "What the video should not show."\n']
    return "\n".join(parts + address_params(regions))


def render_happywan(model, regions, high, label, description):
    label = label or HAPPYWAN[model]
    description = description or f"{label} through Alibaba Cloud Model Studio."
    prime = "prime" in model
    ratios = ["adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"] + (["UHD", "DCI"] if prime else [])
    parts = [header(model, label, description)
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             .replace('prompt = "required"', 'prompt = "optional"')
             + 'image_url_param = "image_urls"\nslots = ["first_frame", "last_frame", "reference_image", "reference_video", "reference_audio"]\n'
             'media_lists = ["image_urls", "reference_image", "reference_video", "reference_audio"]\nduration_param_name = "duration"\n',
             select("reference_task_type", "Task type", "auto", [(v, v) for v in ("auto", "reference", "edit", "extend")],
                    "Text and first or last frame tasks use `auto`. `edit` always sends ratio `adaptive` and duration -1. "
                    "`extend` takes videos only and always sends ratio `adaptive`."),
             select("resolution", "Resolution", "1080P", [(v, v) for v in ["480P", "720P", "1080P"] + (["4K"] if prime else [])], "Output resolution.")]
    if prime:
        parts.append(select("dynamic_range", "Dynamic range", "sdr", [("sdr", "sdr"), ("hdr", "hdr")], "`hdr` needs resolution `4K`."))
    parts += [select("ratio", "Aspect ratio", "adaptive", [(v, v) for v in ratios],
                     "`adaptive` follows the input media and the prompt." + (" `UHD` and `DCI` need resolution `4K`." if prime else "")),
              f'[params.duration]\nlabel = "Duration"\ntype = "integer"\ndefault = -1\nmin = -1\nmax = {high}\n'
              f'note = "Seconds, 2 to {high}; -1 lets the model choose."\n',
              boolean("audio", "Audio", "true", "Whether the video has sound."),
              boolean("return_last_frame", "Return last frame", "false", "Also save the last frame as a JPEG."),
              select("output_format", "Output format", "mp4", [("mp4", "mp4"), ("mov", "mov")], "Video file format."),
              boolean("watermark", "Watermark", "false", "Add a watermark.")]
    return "\n".join(parts + address_params(regions))


def render_happyhorse(model, kind, regions, high, label, description):
    _, name, what, prompt, slots = HAPPYHORSE[kind]
    version = model.split("-")[1]
    label = label or f"HappyHorse {version} {name}"
    description = description or f"HappyHorse {version} {what}, through Alibaba Cloud Model Studio."
    tiers = ["480P", "720P", "1080P"]
    if kind == "video-edit" or model == "happyhorse-1.0-r2v":
        tiers.remove("480P")
    parts = [header(model, label, description)
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             .replace('prompt = "required"', f'prompt = "{prompt}"')
             + (f"slots = {q(slots)}\n" if slots else "") + 'duration_param_name = "duration"\n',
             select("resolution", "Resolution", "1080P", [(v, v) for v in tiers], "Output resolution.")]
    if kind in ("t2v", "r2v"):
        ratios = ["16:9", "9:16", "1:1", "4:3", "3:4", "4:5", "5:4", "9:21", "21:9"]
        parts.append(select("ratio", "Aspect ratio", "16:9", [(v, v) for v in ratios]))
    if high:
        parts.append(f'[params.duration]\nlabel = "Duration"\ntype = "integer"\ndefault = 5\nmin = 3\nmax = {high}\nnote = "Seconds."\n')
    else:
        parts.append(select("audio_setting", "Audio", "auto", [("auto", "auto"), ("origin", "origin")],
                            "auto lets the model decide; origin keeps the clip's own sound."))
    parts += [boolean("watermark", "Watermark", "false", "Add a watermark."), SEED]
    return "\n".join(parts + address_params(regions))


def render_wan26_i2v(model, regions, res, res_default, least, high, default, most, label, description):
    label = label or "Wan 2.6 Image to Video" + (" Flash" if model.endswith("flash") else "")
    description = description or f"{label}: video from one picture, with an optional sound, through Alibaba Cloud Model Studio."
    parts = [header(model, label, description)
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             .replace('prompt = "required"', 'prompt = "optional"')
             + 'image_url_param = "image_urls"\nslots = ["first_frame", "reference_audio"]\n'
             'media_lists = ["image_urls", "reference_audio"]\n'
             f'duration_param_name = "duration"\nmax_prompt = {most}\n',
             select("resolution", "Resolution", res_default, [(v, v) for v in res], "Output resolution."),
             f'[params.duration]\nlabel = "Duration"\ntype = "integer"\ndefault = {default}\nmin = {least}\nmax = {high}\nnote = "Seconds."\n',
             select("shot_type", "Shots", "single", [("single", "Single shot"), ("multi", "Several shots")],
                    "Several shots needs prompt rewriting on.")]
    if model.endswith("flash"):
        parts.append(boolean("audio", "Sound", "true", "Make the video with sound."))
    parts += [boolean("prompt_extend", "Prompt rewriting", "true", "Let Alibaba rewrite the prompt before generating."),
              boolean("watermark", "Watermark", "false", "Add a watermark."), SEED,
              '[params.negative_prompt]\nlabel = "Negative prompt"\ntype = "text"\nnote = "What the video should not show."\n']
    return "\n".join(parts + address_params(regions))


def render_cosyvoice(model, regions, voice, aigc, ranges, label, description):
    label = label or "CosyVoice " + " ".join(w if w.startswith("v") else w.capitalize() for w in model.removeprefix("cosyvoice-").split("-"))
    description = description or f"{label}: speech from words, through Alibaba Cloud Model Studio."
    head = header(model, label, description).replace('"IMG"', '"AUD"').replace('"image"', '"audio"')
    if voice:
        voice = f'default = {q(voice)}\nnote = "A voice ID from the model\'s voice list."\n'
    else:
        voice = 'note = "A voice ID made by voice cloning or voice design for this model; it has no system voices."\n'
    number = lambda key, name, kind, note="": (f'[params.{key}]\nlabel = "{name}"\ntype = "{kind}"\n'
                                              f'min = {ranges[key][0]}\nmax = {ranges[key][1]}\n{note}')
    rates = ("8000", "12000", "16000", "22050", "24000", "44100", "48000")
    parts = [head,
             f'[params.voice]\nlabel = "Voice"\ntype = "text"\n{voice}',
             '[params.format]\nlabel = "Format"\ntype = "select"\ndefault = "mp3"\noptions = [\n  { value = "mp3", label = "MP3" },\n'
             '  { value = "pcm", label = "PCM" },\n  { value = "wav", label = "WAV" },\n  { value = "opus", label = "OPUS" },\n]\n',
             '[params.sample_rate]\nlabel = "Sample rate"\ntype = "select"\ndefault = "22050"\noptions = [\n'
             + "".join(f'  {{ value = "{r}", label = "{r} Hz" }},\n' for r in rates)
             + ']\nnote = "With opus: 8000, 12000, 16000, 24000 or 48000 only."\n',
             number("bit_rate", "Bit rate", "integer", 'note = "kbps; opus only."\n'),
             number("volume", "Volume", "integer"), number("rate", "Rate", "number"), number("pitch", "Pitch", "number"),
             boolean("enable_ssml", "SSML", "false", "Read the words as SSML."),
             number("seed", "Seed", "integer"),
             '[params.language_hints]\nlabel = "Language"\ntype = "text"\nlist = true\nnote = "One language code, such as en or zh."\n',
             '[params.instruction]\nlabel = "Instruction"\ntype = "text"\nnote = "Dialect, emotion or role, for voices that support it."\n',
             boolean("enable_markdown_filter", "Markdown filter", "false", "Turn Markdown into text fit to read aloud.")]
    if aigc:
        parts += [boolean("enable_aigc_tag", "AIGC tag", "false", "Embed an invisible AI-generated identifier in WAV, MP3 or Opus."),
                  '[params.aigc_propagator]\nlabel = "AIGC propagator"\ntype = "text"\nnote = "Only with the AIGC tag."\n',
                  '[params.aigc_propagate_id]\nlabel = "AIGC propagate ID"\ntype = "text"\nnote = "Only with the AIGC tag."\n']
    return "\n".join(parts + address_params(regions))


def render_repaint(regions, styles, label, description):
    label = label or "Wan Portrait Style Repaint"
    description = description or f"{label}: a portrait redrawn in a preset style or in the style of a second picture, through Alibaba Cloud Model Studio (Beijing only)."
    opts = "".join(f'  {{ value = {n}, label = "{REPAINT_LABELS.get(n, f"Style {n}")}" }},\n' for n in styles)
    parts = [header("wanx-style-repaint-v1", label, description).replace('prompt = "required"', 'prompt = "none"') + "max_images = 2\n",
             f'[params.style_index]\nlabel = "Style"\ntype = "select"\ndefault = 3\noptions = [\n{opts}]\n'
             'note = "The first picture is the portrait. My own style picture takes a second one."\n']
    return "\n".join(parts + address_params(regions))


def render_painting(regions, styles, most, label, description):
    label = label or "Wan Inpainting"
    description = description or f"{label}: paints what the words say into part of a picture. The first picture is the one to paint into, the second its mask (white is painted). Through Alibaba Cloud Model Studio. Alibaba offers it as a free trial only."
    parts = [header("wanx-x-painting", label, description) + f"max_images = 2\nmax_prompt = {most}\n",
             select("style", "Style", "<auto>", [(v, v[1:-1]) for v in styles]),
             select("size", "Size", "1024*1024", [("1024*1024", "1024×1024 (1:1)"), ("720*1280", "720×1280 (9:16)"), ("1280*720", "1280×720 (16:9)")]),
             '[params.n]\nlabel = "Pictures"\ntype = "integer"\ndefault = 1\nmin = 1\nmax = 4\n']
    return "\n".join(parts + address_params(regions))


def render_virtualmodel(model, regions, sizes, faces, bg, ratios, label, description):
    label = label or VIRTUALMODEL[model]
    description = description or (f"{label}: a product photo shown on a generated model in a new scene. The first picture is the photo, "
                                  "the second its mask (white is the product kept), an optional third a background to follow. "
                                  "Through Alibaba Cloud Model Studio. Alibaba offers it as a free trial only.")
    parts = [header(model, label, description) + "max_images = 3\nmax_prompt = 99\n",
             '[params.face_prompt]\nlabel = "Face"\ntype = "text"\ndefault = "good face, beautiful face, best quality."\n'
             'note = "What the model\'s face looks like, under 100 characters."\n',
             select("short_side_size", "Short side", sizes[0], [(v, v) for v in sizes]),
             '[params.n]\nlabel = "Pictures"\ntype = "integer"\ndefault = 1\nmin = 1\nmax = 4\n']
    if model == "wanx-virtualmodel":
        parts.append(select("predefined_face_id", "Preset face", "", [("", "None"), *((f, f) for f in faces)]))
    else:
        parts += [f'[params.bgstyle_scale]\nlabel = "Background weight"\ntype = "number"\ndefault = {bg}\nmin = 0.0\nmax = 1.0\n'
                  'note = "How closely to follow the background picture."\n',
                  boolean("realPerson", "Real person", "true", "Off when the photo shows a mannequin."),
                  select("style", "Style", "portrait", [("portrait", "Portrait"), ("none", "None")], "Portrait adds depth of field."),
                  '[params.seed]\nlabel = "Seed"\ntype = "integer"\nmin = 0\nmax = 4294967290\nnote = "Random when empty."\n',
                  select("aspect_ratio", "Aspect ratio", "unchanged", [("unchanged", "Unchanged"), *((r, r) for r in ratios)])]
    return "\n".join(parts + address_params(regions))


def render_style(regions, styles, label, description):
    label = label or "Video Style Transform"
    description = description or f"{label}: one clip redrawn in a preset style, through Alibaba Cloud Model Studio."
    parts = [header("video-style-transform", label, description)
             .replace('category = "IMG"', 'category = "VID"').replace('kind = "image"', 'kind = "video"')
             .replace('prompt = "required"', 'prompt = "none"')
             + 'slots = ["reference_video"]\n',
             select("style", "Style", "0", styles),
             '[params.video_fps]\nlabel = "Frame rate"\ntype = "integer"\ndefault = 15\nmin = 15\nmax = 25\n',
             boolean("animate_emotion", "Animate emotion", "true", "Sharpen the faces' expressions and lip sync."),
             select("min_len", "Short side", "720", [("720", "720"), ("540", "540")], "Pixels on the short side; 720 costs more."),
             boolean("use_SR", "Super resolution", "false", "Upscale the result; with 540 it comes out at 1080.")]
    return "\n".join(parts + address_params(regions))


def render(model, regions, rules, label, description):
    ver = model.removeprefix("qwen-image-").split("-")[0]
    new = ver in rules["new"]
    most = rules["most"][ver] if new else OLD_MOST
    if not label:
        label = "Qwen-Image " + " ".join(w.capitalize() if w.isalpha() else w for w in model.removeprefix("qwen-image-").split("-"))
    if not description:
        description = f"{label}: pictures from words and from up to {most} pictures, through Alibaba Cloud Model Studio."
    parts = [header(model, label, description) + f"max_images = {most}\n"]
    parts.append(size_param("auto", SIZES, "Auto: 2048×2048 for words, the last picture's shape for an edit."))
    parts.append('[params.n]\nlabel = "Pictures"\ntype = "integer"\ndefault = 1\nmin = 1\nmax = 6\n')
    if not new or ver == rules["negative"]:
        parts.append('[params.negative_prompt]\nlabel = "Negative prompt"\ntype = "text"\nnote = "What the picture should not show."\n')
    parts.append(boolean("prompt_extend", "Prompt extend", "true", "Let Alibaba rewrite the words before drawing."))
    if new:
        mode = "agent" if ver == rules["agent"] else "direct"
        parts.append('[params.prompt_extend_mode]\nlabel = "Prompt extend mode"\ntype = "select"\n'
                     f'default = "{mode}"\noptions = [\n  {{ value = "direct", label = "Direct" }},\n  {{ value = "agent", label = "Agent" }},\n]\n'
                     f'note = "How the words are rewritten. Agent edits only on Qwen-Image {rules["agent"]}; the others use it for words only."\n')
        parts.append(boolean("enable_thinking", "Thinking", "true", "Let the rewrite think first: better pictures, slower."))
    parts.append(boolean("watermark", "Watermark", "false", "Add a watermark."))
    if ver == rules["rgba"]:
        parts.append(boolean("force_rgba", "Transparent background", "false", "Output with an alpha channel. Not with consistent edit."))
        parts.append(boolean("consistent_edit", "Consistent edit", "false", "Keep what you did not ask to change, for edits. Not with transparent background."))
    parts.append(SEED)
    return "\n".join(parts + address_params(regions))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", help="folder of saved pages (name + .md); no network")
    models, rules, wan, most, old_wan, old_most, zimage, kling, vidu, sketch, poster, imageedit, translate, erase, pixverse, pixverse_zh, vidu_i2v, vidu_r2v, wan3, lipsync, motioncontrol, upscale, wan21, wan26, wan22_i2v, wan25_t2v, wan25_i2v, wan22_s2v, animate, videoretalk, cosyvoice = read_all(ap.parse_args().docs)
    made = {}
    kling_video = unsaved(read_kling_video, ap.parse_args().docs)
    style = unsaved(read_style, ap.parse_args().docs)
    vidu_startend = unsaved(read_vidu_startend, ap.parse_args().docs)
    vidu_t2v = unsaved(read_vidu_t2v, ap.parse_args().docs)
    wan27_edit = unsaved(read_wan27_edit, ap.parse_args().docs)
    happywan = unsaved(read_happywan, ap.parse_args().docs)
    happyhorse = unsaved(read_happyhorse, ap.parse_args().docs)
    made.update(render_wan27_video(unsaved(read_wan27_video, ap.parse_args().docs)))
    painting = unsaved(read_painting, ap.parse_args().docs)
    virtualmodel = unsaved(read_virtualmodel, ap.parse_args().docs)
    repaint = unsaved(read_repaint, ap.parse_args().docs)
    old = OUT / "wanx-style-repaint-v1.toml"
    if repaint:
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_repaint(*repaint, kept.get("label"), kept.get("description"))
    elif repaint is not None:
        old.unlink(missing_ok=True)
        (ENGINE / "profiles" / "standby" / "IMG" / "wanx-style-repaint-v1.yaml").unlink(missing_ok=True)
    old = ENGINE / "endpoints" / "VID-Models" / "video-style-transform.toml"
    if style:
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_style(*style, kept.get("label"), kept.get("description"))
    elif style is not None:
        old.unlink(missing_ok=True)
    for model, regions in models.items():
        old = OUT / f"{model}.toml"
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render(model, regions, rules, kept.get("label"), kept.get("description"))
    vace = unsaved(read_vace, ap.parse_args().docs)
    for model in ("wan2.1-vace-plus", "wanx2.1-vace-plus") if vace is not None else ():
        old = ENGINE / "endpoints" / "VID-Models" / f"{model}.toml"
        if model in vace:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_vace(model, *vace[model][:6], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
        old = old.with_name(f"{model}-video-edit.toml")
        if model in vace:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_vace_edit(model, vace[model][0], *vace[model][6], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
        old = old.with_name(f"{model}-video-outpainting.toml")
        if model in vace:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_vace_outpaint(model, vace[model][0], *vace[model][7], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
        old = old.with_name(f"{model}-video-extension.toml")
        if model in vace:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_vace_extend(model, vace[model][0], *vace[model][8], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
    for model, regions in wan.items():
        old = OUT / f"{model}.toml"
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_wan(model, regions, most, kept.get("label"), kept.get("description"))
    for model, regions in old_wan.items():
        old = OUT / f"{model}.toml"
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_old(model, regions, old_most, kept.get("label"), kept.get("description"))
    old = OUT / "z-image-turbo.toml"
    if zimage:
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_zimage(*zimage, kept.get("label"), kept.get("description"))
    else:
        old.unlink(missing_ok=True)
        (ENGINE / "profiles" / "standby" / "IMG" / "z-image-turbo.yaml").unlink(missing_ok=True)
    for model, spec in kling.items():
        old = OUT / f"{model}.toml"
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_kling(model, spec, kept.get("label"), kept.get("description"))
    for model in KLING_VIDEO if kling_video is not None else ():
        old = ENGINE / "endpoints" / "VID-Models" / f"{model}.toml"
        if model in kling_video:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_kling_video(model, *kling_video[model], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
    for model, spec in vidu.items():
        old = OUT / f"{model}-reference2image.toml"
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_vidu(model, *spec, kept.get("label"), kept.get("description"))
    old = OUT / "wanx-sketch-to-image-lite.toml"
    if sketch:
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_sketch(*sketch, kept.get("label"), kept.get("description"))
    else:
        old.unlink(missing_ok=True)
        (ENGINE / "profiles" / "standby" / "IMG" / "wanx-sketch-to-image-lite.yaml").unlink(missing_ok=True)
    old = OUT / "wanx-poster-generation-v1.toml"
    if poster:
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_poster(*poster, kept.get("label"), kept.get("description"))
    else:
        old.unlink(missing_ok=True)
        (ENGINE / "profiles" / "standby" / "IMG" / "wanx-poster-generation-v1.yaml").unlink(missing_ok=True)
    old = OUT / "wanx2.1-imageedit.toml"
    if imageedit:
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_imageedit(*imageedit, kept.get("label"), kept.get("description"))
    else:
        old.unlink(missing_ok=True)
        (ENGINE / "profiles" / "standby" / "IMG" / "wanx2.1-imageedit.yaml").unlink(missing_ok=True)
    for model in ("qwen-mt-image", "qwen-mt-image-2.0"):
        old = OUT / f"{model}.toml"
        if model in translate:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_translate(model, *translate[model], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
            (ENGINE / "profiles" / "standby" / "IMG" / f"{model}.yaml").unlink(missing_ok=True)
    old = OUT / "image-erase-completion.toml"
    if erase:
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_erase(*erase, kept.get("label"), kept.get("description"))
    else:
        old.unlink(missing_ok=True)
        (ENGINE / "profiles" / "standby" / "IMG" / "image-erase-completion.yaml").unlink(missing_ok=True)
    for kind in PIXVERSE if pixverse else ():
        old = ENGINE / "endpoints" / "VID-Models" / f"pixverse-v6-{kind}.toml"
        if kind in pixverse:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_pixverse(kind, *pixverse[kind], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
    for model, found in pixverse_zh.items():
        old = ENGINE / "endpoints" / "VID-Models" / f"{model}.toml"
        if found:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_pixverse_zh(model, *found, kept.get("label"), kept.get("description"))
        elif found is not None:
            old.unlink(missing_ok=True)
    old = ENGINE / "endpoints" / "VID-Models" / "pixverse-lipsync.toml"
    if lipsync:
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_lipsync(*lipsync, kept.get("label"), kept.get("description"))
    elif lipsync is not None:
        old.unlink(missing_ok=True)
    old = ENGINE / "endpoints" / "VID-Models" / "pixverse-motioncontrol.toml"
    if motioncontrol:
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_motioncontrol(*motioncontrol, kept.get("label"), kept.get("description"))
    elif motioncontrol is not None:
        old.unlink(missing_ok=True)
    old = ENGINE / "endpoints" / "VID-Models" / "pixverse-upscale.toml"
    if upscale:
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_upscale(*upscale, kept.get("label"), kept.get("description"))
    elif upscale is not None:
        old.unlink(missing_ok=True)
    for model in VIDU_I2V if vidu_i2v else ():
        old = ENGINE / "endpoints" / "VID-Models" / f"{model}-img2video.toml"
        if model in vidu_i2v:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_vidu_i2v(model, *vidu_i2v[model], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
    for model in VIDU_R2V if vidu_r2v else ():
        old = ENGINE / "endpoints" / "VID-Models" / f"{model}-reference2video.toml"
        if model in vidu_r2v:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_vidu_r2v(model, *vidu_r2v[model], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
    for model in ("viduq3-pro", "viduq3-turbo", "viduq2-pro", "viduq2-turbo") if vidu_startend else ():
        old = ENGINE / "endpoints" / "VID-Models" / f"{model}-start-end2video.toml"
        if model in vidu_startend:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_vidu_startend(model, *vidu_startend[model], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
    for model in VIDU_T2V if vidu_t2v else ():
        old = ENGINE / "endpoints" / "VID-Models" / f"{model}-text2video.toml"
        if model in vidu_t2v:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_vidu_t2v(model, *vidu_t2v[model], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
    for model in WAN3 if wan3 is not None else ():
        old = ENGINE / "endpoints" / "VID-Models" / f"{model}.toml"
        if model in wan3:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_wan3(model, *wan3[model], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
    old = ENGINE / "endpoints" / "VID-Models" / "wan2.5-i2v-preview.toml"
    if wan25_i2v:
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_wan25_i2v(*wan25_i2v, kept.get("label"), kept.get("description"))
    elif wan25_i2v is not None:
        old.unlink(missing_ok=True)
    old = ENGINE / "endpoints" / "VID-Models" / "wan2.2-s2v.toml"
    if wan22_s2v:
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_wan22_s2v(*wan22_s2v, kept.get("label"), kept.get("description"))
    elif wan22_s2v is not None:
        old.unlink(missing_ok=True)
    for model in ANIMATE if animate is not None else ():
        old = ENGINE / "endpoints" / "VID-Models" / f"{model}.toml"
        if model in animate:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_animate(model, *animate[model], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
    old = ENGINE / "endpoints" / "VID-Models" / "videoretalk.toml"
    if videoretalk:
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_videoretalk(*videoretalk, kept.get("label"), kept.get("description"))
    elif videoretalk is not None:
        old.unlink(missing_ok=True)
    for model in COSYVOICE if cosyvoice is not None else ():
        old = ENGINE / "endpoints" / "AUD-Models" / f"{model}.toml"
        if model in cosyvoice:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_cosyvoice(model, *cosyvoice[model], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
    for labels, read in ((WAN21, wan21), (WAN22_I2V, wan22_i2v), (WAN25_T2V, wan25_t2v)):
        for model in labels if read is not None else ():
            old = ENGINE / "endpoints" / "VID-Models" / f"{model}.toml"
            if model in read:
                kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
                made[old] = render_wan21(model, *read[model], kept.get("label"), kept.get("description"))
            else:
                old.unlink(missing_ok=True)
    for model in ("wan2.6-t2v", "wan2.6-r2v", "wan2.6-r2v-flash") if wan26 is not None else ():
        old = ENGINE / "endpoints" / "VID-Models" / f"{model}.toml"
        if model in wan26:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_wan26(model, *wan26[model], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
    wan26_i2v = unsaved(read_wan26_i2v, ap.parse_args().docs)
    for model in ("wan2.6-i2v", "wan2.6-i2v-flash") if wan26_i2v is not None else ():
        old = ENGINE / "endpoints" / "VID-Models" / f"{model}.toml"
        if model in wan26_i2v:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_wan26_i2v(model, *wan26_i2v[model], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
    old = ENGINE / "endpoints" / "VID-Models" / "wan2.7-videoedit.toml"
    if wan27_edit:
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_wan27_edit(*wan27_edit, kept.get("label"), kept.get("description"))
    elif wan27_edit is not None:
        old.unlink(missing_ok=True)
    for model in HAPPYWAN if happywan is not None else ():
        old = ENGINE / "endpoints" / "VID-Models" / f"{model}.toml"
        if model in happywan:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_happywan(model, *happywan[model], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
            (ENGINE / "profiles" / "standby" / "VID" / f"{model}.yaml").unlink(missing_ok=True)
    if happyhorse is not None:
        videos = ENGINE / "endpoints" / "VID-Models"
        for old in videos.glob("happyhorse-*.toml"):
            if old.stem not in happyhorse:
                old.unlink()
        for model, spec in happyhorse.items():
            old = videos / f"{model}.toml"
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_happyhorse(model, *spec, kept.get("label"), kept.get("description"))
    old = OUT / "wanx-x-painting.toml"
    if painting:
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_painting(*painting, kept.get("label"), kept.get("description"))
    elif painting is not None:
        old.unlink(missing_ok=True)
    for model in VIRTUALMODEL if virtualmodel is not None else ():
        old = OUT / f"{model}.toml"
        if model in virtualmodel:
            kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
            made[old] = render_virtualmodel(model, *virtualmodel[model], kept.get("label"), kept.get("description"))
        else:
            old.unlink(missing_ok=True)
    for stale in OUT.glob("qwen-image-*.toml"):
        if stale not in made:
            stale.unlink()
    for model in (WAN.keys() - wan.keys()) | (OLD_WAN.keys() - old_wan.keys()) | (KLING.keys() - kling.keys()) | {
            f"{m}-reference2image" for m in VIDU.keys() - vidu.keys()}:
        (OUT / f"{model}.toml").unlink(missing_ok=True)
        (ENGINE / "profiles" / "standby" / "IMG" / f"{model}.yaml").unlink(missing_ok=True)
    made.update(refresh_other_tts(ap.parse_args().docs, ENGINE, (fetch, find, regions_of, REGIONS)))
    for path, text in made.items():
        path.write_text(text, encoding="utf-8")


main()
