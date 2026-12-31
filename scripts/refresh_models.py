"""Rewrite the Qwen-Image and Wan 2.7/2.6 picture TOMLs from Alibaba's picture list and model pages.

    refresh_models.py                 read the live pages
    refresh_models.py --docs FOLDER   read saved copies (page name + ".md"), no network

Nothing is written unless every page was read and the list names a Qwen-Image and a Wan 2.7/2.6 model.
"""
import argparse
import json
import re
import sys
import tomllib
import urllib.request
from pathlib import Path

BASE = "https://www.alibabacloud.com/help/en/model-studio/"
ENGINE = Path(__file__).resolve().parent.parent / "engine_alibaba"
OUT = ENGINE / "endpoints" / "IMG-Models"
REGIONS = {  # code: label, in the order the settings offer them
    "ap-southeast-1": "Singapore", "cn-beijing": "China (Beijing)", "us-east-1": "US (Virginia)",
    "ap-northeast-1": "Japan (Tokyo)", "eu-central-1": "Germany (Frankfurt)", "cn-hongkong": "China (Hong Kong)",
}
TITLES = {  # a page's Tab title: region code
    "Singapore": "ap-southeast-1", "China (Beijing)": "cn-beijing", "US (Virginia)": "us-east-1",
    "United States (Virginia)": "us-east-1", "Japan (Tokyo)": "ap-northeast-1",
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


def fetch(docs, page):
    if docs:
        return (Path(docs) / f"{page}.md").read_text(encoding="utf-8")
    with urllib.request.urlopen(f"{BASE}{page}.md", timeout=60) as r:
        return r.read().decode("utf-8")


def find(pattern, text, what):
    m = re.search(pattern, text)
    if not m:
        sys.exit(f"The reference no longer says {what}")
    return m


def regions_of(docs, model, slug):
    tabs = re.search(r"<Tabs>(.*?)</Tabs>", fetch(docs, slug), re.S)
    titles = re.findall(r'<Tab title="([^"]+)">', tabs.group(1)) if tabs else []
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
    return models, rules, *read_wan(docs, listing)


def q(s):
    return json.dumps(s, ensure_ascii=False)


def boolean(key, name, default, note):
    return f'[params.{key}]\nlabel = "{name}"\ntype = "boolean"\ndefault = {default}\nnote = {q(note)}\n'


def header(model, label, description):
    return (f'id = {q(model)}\nlabel = {q(label)}\ncategory = "IMG"\nplatform = "alibaba"\nendpoint = {q(model)}\n'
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
    default = "eu-central-1" if "eu-central-1" in offered else "ap-southeast-1"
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
    models, rules, wan, most = read_all(ap.parse_args().docs)
    made = {}
    for model, regions in models.items():
        old = OUT / f"{model}.toml"
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render(model, regions, rules, kept.get("label"), kept.get("description"))
    for model, regions in wan.items():
        old = OUT / f"{model}.toml"
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render_wan(model, regions, most, kept.get("label"), kept.get("description"))
    for stale in OUT.glob("qwen-image-*.toml"):
        if stale not in made:
            stale.unlink()
    for model in WAN.keys() - wan.keys():
        (OUT / f"{model}.toml").unlink(missing_ok=True)
        (ENGINE / "profiles" / "standby" / "IMG" / f"{model}.yaml").unlink(missing_ok=True)
    for path, text in made.items():
        path.write_text(text, encoding="utf-8")


main()
