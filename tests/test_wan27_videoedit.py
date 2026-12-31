"""Wan 2.7 video edit against the stand-in Model Studio."""

from pathlib import Path

import pytest

from engine_alibaba import EngineError, InputFile
from engine_alibaba.catalog import load_catalog
from engine_alibaba.payloads import build_input
from tests.test_engine import FakeClient, run

CLIP = "https://a.invalid/v.mp4"
PICTURES = [f"https://a.invalid/{n}.png" for n in range(5)]


def test_the_clip_goes_first_and_the_clips_own_shape_is_not_sent(tmp_path, monkeypatch):
    client = FakeClient()
    slots = {"reference_image": PICTURES[:4], "reference_video": [CLIP]}
    for ratio in ("same", "9:16"):
        results = run(tmp_path, monkeypatch, client, endpoint="wan2.7-videoedit", slots=slots, ratio=ratio, negative_prompt="rain")
        assert [r.status for r in results] == ["ok"]
    same, tall = (payload for payload, _ in client.submits)
    assert same["input"] == {
        "prompt": "a lantern", "negative_prompt": "rain",
        "media": [{"type": "video", "url": CLIP}, *({"type": "reference_image", "url": url} for url in PICTURES[:4])],
    }
    assert same["parameters"] == {}
    assert tall["parameters"] == {"ratio": "9:16"}


@pytest.mark.parametrize("slots, prompt, words", [
    ({"reference_image": PICTURES[:1]}, "a lantern", "takes 1 video; shot.md has 0"),
    ({"reference_video": [CLIP], "reference_image": PICTURES}, "a lantern", "takes 0 to 4 reference_image; shot.md has 5"),
    ({"reference_video": [CLIP]}, "x" * 5001, "takes at most 5000 characters; shot.md has 5001"),
])
def test_wrong_media_or_a_long_prompt_is_refused(slots, prompt, words):
    item = InputFile(path=Path("shot.md"), prompt=prompt, references=slots)
    with pytest.raises(EngineError, match=words):
        build_input({}, load_catalog().get("wan2.7-videoedit"), {}, prompt, item)
