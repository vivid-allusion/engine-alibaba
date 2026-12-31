# engine-alibaba

> **Unofficial.** This is an independent, open-source client for Alibaba Cloud's documented API. Alibaba Cloud did not make it and does not endorse or sponsor it, and we are not affiliated with Alibaba Cloud. The engine is named after the service it connects to. Alibaba Cloud and the model names used here belong to their owners. You use Alibaba Cloud with your own account and your own key, under Alibaba Cloud's own terms.

Engine for **Alibaba Cloud Model Studio** (https://www.alibabacloud.com/help/en/model-studio/): video, picture and
speech models through one key, `ALIBABA_API_KEY`.

One TOML per model under `engine_alibaba/endpoints/`, 47 in all, written from each model's own page:

| Kind | Models |
|---|---|
| Video (20) | HappyWan, HappyWan Prime, Wan 2.7, HappyHorse 1.0 and 1.1, PixVerse v6, Vidu Q2 and Q3 |
| Pictures (17) | Wan 2.6 and 2.7, Qwen-Image 2.0 to 3.5, Z-Image Turbo, Kling v3 and v4, Vidu |
| Speech (10) | Qwen-Audio-TTS 3.0 and 3.1, Qwen3-TTS Flash, CosyVoice v2, v3 and v3.5 |

## The interface

```python
from engine_alibaba import Engine, InputFile

engine = Engine(profile, output_dir, api_key=None, on_progress=None)
results = engine.run([InputFile(path=..., prompt=...)])
```

`Engine.__init__` is pure. `run()` returns one result per saved file, or one error per input file.
`EngineError` is reserved for pre-flight (missing endpoint, bad concurrency, missing key or workspace id,
unknown region).

## Setup

```
export ALIBABA_API_KEY=...
pip install -r requirements.txt
```

The models answer only on your workspace's own address,
`https://{workspace_id}.{region}.maas.aliyuncs.com`. Set the profile's `workspace_id` and `region`
settings, or `ALIBABA_WORKSPACE_ID` and `ALIBABA_REGION`. The region is the one your key and workspace
belong to: a key works only in its own region. Not every region offers every model, and a model's own default
region is in its TOML. A profile `base_url` replaces the address.

## Media

Plain pictures are the first frame and, if there is a second, the last frame. The named slots are
`first_frame`, `last_frame`, `reference_image`, `reference_video` and `reference_audio`. A web address is
sent as it is; a local file is first uploaded to Model Studio's temporary storage.

Wan 2.7 differs: image to video sends `reference_video` as the clip to continue and `reference_audio` as the
driving sound; reference to video takes plain pictures as reference images.

## Tests

```
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

Two suites run: this engine's own tests, and the shared conformance suite (`engine-conformance`). The
checkout folder must be named `engine-alibaba`.
