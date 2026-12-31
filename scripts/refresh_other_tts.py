"""The speech list's 'Other models' page: the TOMLs of qwen3-tts-flash and cosyvoice-v2, for refresh_models.py."""
import json
import re
import tomllib

# qwen3-tts-flash-realtime, the list's third model, is a WebSocket stream and is not offered.
LABELS = {"qwen3-tts-flash": "Qwen3-TTS Flash", "cosyvoice-v2": "CosyVoice v2"}


def q(s):
    return json.dumps(s, ensure_ascii=False)


def select(key, name, default, options):
    opts = "".join(f'  {{ value = {q(v)}, label = {q(n)} }},\n' for v, n in options)
    return f'[params.{key}]\nlabel = "{name}"\ntype = "select"\ndefault = {q(default)}\noptions = [\n{opts}]\n'


def qwen_params(model, fetch, find):
    voices = find(r"(?s)\n## Non-real-time Speech Synthesis(.*?)(?=\n## |\Z)", fetch("qwen-tts-voice-list"), "Qwen3-TTS's voices").group(1)
    voices = re.findall(r"voice parameter</strong>: ([^<]+)</p>", voices)
    values = find(r"(?s)<strong>language_type</strong>.*?Valid values:(.*?)</Accordion>",
                  fetch("qwen-tts-api").replace("\\", ""), "Qwen3-TTS's languages").group(1)
    languages = ["Auto", *re.findall(r"- `(\w+)`", values)]
    return [select("voice", "Voice", voices[0], [(v, v) for v in voices]),
            select("language_type", "Language", "Auto", [(v, v) for v in languages])]


def cosyvoice_params(model, fetch, find):
    api = fetch("cosyvoice-tts-http-api").replace("\\", "")

    def field(name, pattern):
        return find(rf"(?s)<code>{name}</code>.*?{pattern}", api, f"what {name} is").groups()

    def number(key, name, kind, note=""):
        low, high = field(key, r"Range: \[([\d.]+), ([\d.]+)\]")
        return f'[params.{key}]\nlabel = "{name}"\ntype = "{kind}"\nmin = {low}\nmax = {high}\n{note}'

    formats = re.findall(r"`(\w+)`", field("format", r"Valid values: ([^\n]*)")[0])
    rates = re.findall(r"\d+", field("sample_rate", r"Valid values: ([^\n]*)")[0])
    voice = find(rf"(?s)\n## {model} .*?voice parameter</strong>: <code>(\w+)</code>", fetch("cosyvoice-voice-list"),
                 f"{model}'s voices").group(1)
    parts = [f'[params.voice]\nlabel = "Voice"\ntype = "text"\ndefault = {q(voice)}\nnote = "A voice ID from the model\'s voice list."\n',
             select("format", "Format", "mp3", [(v, v.upper()) for v in formats]),
             select("sample_rate", "Sample rate", "22050", [(r, f"{r} Hz") for r in rates])
             + 'note = "With opus: 8000, 12000, 16000, 24000 or 48000 only."\n',
             number("bit_rate", "Bit rate", "integer", 'note = "kbps; opus only."\n'),
             number("volume", "Volume", "integer"), number("rate", "Rate", "number"), number("pitch", "Pitch", "number"),
             '[params.enable_ssml]\nlabel = "SSML"\ntype = "boolean"\ndefault = false\nnote = "Read the words as SSML."\n',
             number("seed", "Seed", "integer"),
             '[params.language_hints]\nlabel = "Language"\ntype = "text"\nlist = true\nnote = "One language code, such as en or zh."\n']
    if model in field("enable_aigc_tag", r"Supported only by ([^\n]*)")[0]:
        parts += ['[params.enable_aigc_tag]\nlabel = "AIGC tag"\ntype = "boolean"\ndefault = false\n'
                  'note = "Embed an invisible AI-generated identifier in WAV, MP3 or Opus."\n',
                  '[params.aigc_propagator]\nlabel = "AIGC propagator"\ntype = "text"\nnote = "Only with the AIGC tag."\n',
                  '[params.aigc_propagate_id]\nlabel = "AIGC propagate ID"\ntype = "text"\nnote = "Only with the AIGC tag."\n']
    return parts


def run(docs, engine_dir, helpers):
    """The files to write, by path; a model gone from the list loses its file here."""
    fetch, find, regions_of, REGIONS = helpers
    page = lambda name: fetch(docs, name)
    made, gone = {}, []
    try:
        listed = dict(re.findall(r"\[([\w.\-]+)\]\(/help/en/model-studio/([\w\-]+)\)",
                                 page("model-list-speech-synthesis-other-models")))
        for model, label in LABELS.items():
            path = engine_dir / "endpoints" / "AUD-Models" / f"{model}.toml"
            if model not in listed:
                gone.append(path)
                continue
            kept = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            label = kept.get("label") or label
            description = kept.get("description") or f"{label}: speech from words, through Alibaba Cloud Model Studio."
            offered = regions_of(docs, model, listed[model])
            regions = [r for r in REGIONS if r in offered]
            default = next((r for r in ("eu-central-1", "ap-southeast-1") if r in regions), regions[0])
            params = qwen_params if model.startswith("qwen") else cosyvoice_params
            made[path] = "\n".join([
                f'id = {q(model)}\nlabel = {q(label)}\ncategory = "AUD"\nplatform = "alibaba"\nendpoint = {q(model)}\n'
                f'description = {q(description)}\n\n'
                '[pricing]\nnote = "unset — take the price from the provider\'s own pricing page before shipping"\n\n'
                '[general]\nkind = "audio"\nprompt = "required"\n',
                *params(model, page, find),
                select("region", "Region", default, [(r, REGIONS[r]) for r in regions])
                + 'note = "The region your workspace and API key belong to."\n',
                '[params.workspace_id]\nlabel = "Workspace ID"\ntype = "text"\n'
                'note = "From the workspace settings in the Model Studio console; ALIBABA_WORKSPACE_ID when empty."\n'])
    except FileNotFoundError:  # a saved folder without these pages leaves their files as they are
        return {}
    for path in gone:
        path.unlink(missing_ok=True)
    return made
