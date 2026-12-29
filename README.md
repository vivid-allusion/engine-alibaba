# engine-alibaba

Engine for **Alibaba Cloud Model Studio** (https://www.alibabacloud.com/help/en/model-studio/), one key,
`ALIBABA_API_KEY`. So far it carries video models only: HappyWan and HappyWan Prime (from words, a first
and/or last frame, references, video editing and video extension) and Wan 2.7 (from words, from frames or a
clip, from references).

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
belong to (default `eu-central-1`). A profile `base_url` replaces the address.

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
