"""Rewrite the qwen-image-* TOMLs from Alibaba's picture list and Qwen-Image pages.

    refresh_models.py                 read the live pages
    refresh_models.py --docs FOLDER   read saved copies (page name + ".md"), no network

Nothing is written unless every page was read and the list names a Qwen-Image model.
"""
import argparse
import json
import re
import sys
import tomllib
import urllib.request
from pathlib import Path

BASE = "https://www.alibabacloud.com/help/en/model-studio/"
OUT = Path(__file__).resolve().parent.parent / "engine_alibaba" / "endpoints" / "IMG-Models"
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
    models = {}
    for model, slug in pages:
        tabs = re.search(r"<Tabs>(.*?)</Tabs>", fetch(docs, slug), re.S)
        titles = re.findall(r'<Tab title="([^"]+)">', tabs.group(1)) if tabs else []
        if not titles or any(t not in TITLES for t in titles):
            sys.exit(f"{model}: cannot read its regions from the page: {titles}")
        models[model] = {TITLES[t] for t in titles}
    return models, rules


def render(model, regions, rules, label, description):
    ver = model.removeprefix("qwen-image-").split("-")[0]
    new = ver in rules["new"]
    most = rules["most"][ver] if new else OLD_MOST
    if not label:
        label = "Qwen-Image " + " ".join(w.capitalize() if w.isalpha() else w for w in model.removeprefix("qwen-image-").split("-"))
    if not description:
        description = f"{label}: pictures from words and from up to {most} pictures, through Alibaba Cloud Model Studio."
    offered = [r for r in REGIONS if r in regions]
    default = "eu-central-1" if "eu-central-1" in offered else "ap-southeast-1"
    q = lambda s: json.dumps(s, ensure_ascii=False)

    def boolean(key, name, default_, note):
        return f'[params.{key}]\nlabel = "{name}"\ntype = "boolean"\ndefault = {default_}\nnote = {q(note)}\n'
    parts = [f'id = {q(model)}\nlabel = {q(label)}\ncategory = "IMG"\nplatform = "alibaba"\nendpoint = {q(model)}\n'
             f'description = {q(description)}\n\n'
             '[pricing]\nnote = "unset — take the price from the provider\'s own pricing page before shipping"\n\n'
             f'[general]\nkind = "image"\nprompt = "required"\nmax_images = {most}\n']
    sizes = "".join(f'  {{ value = "{v}", label = "{n}" }},\n' for v, n in SIZES)
    parts.append('[params.size]\nlabel = "Size"\ntype = "select"\ndefault = "auto"\noptions = [\n' + sizes + ']\n'
                 'note = "Auto: 2048×2048 for words, the last picture\'s shape for an edit."\n')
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
    parts.append('[params.seed]\nlabel = "Seed"\ntype = "integer"\nmin = 0\nmax = 2147483647\nnote = "Random when empty."\n')
    opts = "".join(f'  {{ value = "{r}", label = "{REGIONS[r]}" }},\n' for r in offered)
    parts.append(f'[params.region]\nlabel = "Region"\ntype = "select"\ndefault = "{default}"\noptions = [\n{opts}]\n'
                 'note = "The region your workspace and API key belong to."\n')
    parts.append('[params.workspace_id]\nlabel = "Workspace ID"\ntype = "text"\n'
                 'note = "From the workspace settings in the Model Studio console; ALIBABA_WORKSPACE_ID when empty."\n')
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", help="folder of saved pages (name + .md); no network")
    models, rules = read_all(ap.parse_args().docs)
    made = {}
    for model, regions in models.items():
        old = OUT / f"{model}.toml"
        kept = tomllib.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        made[old] = render(model, regions, rules, kept.get("label"), kept.get("description"))
    for stale in OUT.glob("qwen-image-*.toml"):
        if stale not in made:
            stale.unlink()
    for path, text in made.items():
        path.write_text(text, encoding="utf-8")


main()
