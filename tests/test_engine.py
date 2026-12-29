"""The engine against a stand-in Model Studio: no key, nothing spent."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine_alibaba import Engine, EngineError, InputFile, list_standby_profiles  # noqa: E402

MP4 = b"\x00\x00\x00\x18ftypmp42" + b"video"
MOV = b"\x00\x00\x00\x14ftypqt  " + b"video"
JPG = b"\xff\xd8\xff" + b"frame"


class FakeClient:
    def __init__(self, output=None, files=None):
        self.output = output or {"video_url": "https://result.invalid/v.mp4"}
        self.files = files or {"https://result.invalid/v.mp4": MP4}
        self.submits = []
        self.uploads = []

    def request_json(self, method, path, payload=None, *, headers=None, params=None):
        if method == "POST":
            self.submits.append((payload, headers))
            return {"output": {"task_id": "t1", "task_status": "PENDING"}}
        if path == "api/v1/uploads":
            return {"data": {"model": params["model"]}}
        return {"output": {"task_status": "SUCCEEDED", **self.output}}

    def upload(self, policy, path):
        self.uploads.append((policy["model"], path))
        return f"oss://dir/{Path(path).name}"

    def download(self, url):
        return self.files[url]


def run(tmp_path, monkeypatch, client, *, refs=(), slots=None, metadata=None, endpoint="happywan-prime", **params):
    monkeypatch.setattr(Engine, "_client", lambda self: client)
    profile = {"endpoint": endpoint, "poll_interval": 0,
               "parameters": {"workspace_id": "ws-1", **params}}
    item = InputFile(path=tmp_path / "shot.md", prompt="a lantern", reference_urls=list(refs),
                     references=slots or {}, metadata=metadata or {})
    return Engine(profile, tmp_path / "out", api_key="test-key").run([item])


def test_local_media_is_uploaded_for_the_model_and_sent_as_oss(tmp_path, monkeypatch):
    client = FakeClient()
    results = run(tmp_path, monkeypatch, client, refs=["still.png", "https://a.invalid/end.png"],
                  region="cn-beijing")
    assert [r.status for r in results] == ["ok"]
    body, headers = client.submits[0]
    assert client.uploads == [("happywan-prime", "still.png")]
    assert body["input"]["media"] == [
        {"type": "first_frame", "url": "oss://dir/still.png"},
        {"type": "last_frame", "url": "https://a.invalid/end.png"},
    ]
    assert body["parameters"] == {}
    assert headers == {"X-DashScope-Async": "enable", "X-DashScope-OssResourceResolve": "enable"}


def test_the_file_duration_is_sent_except_for_an_edit(tmp_path, monkeypatch):
    client = FakeClient()
    video = {"reference_video": ["https://a.invalid/v.mp4"]}
    run(tmp_path, monkeypatch, client, metadata={"duration": 8})
    run(tmp_path, monkeypatch, client, slots=video, metadata={"duration": 8}, reference_task_type="edit")
    assert client.submits[0][0]["parameters"]["duration"] == 8
    assert client.submits[1][0]["parameters"]["duration"] == -1


def test_a_third_plain_picture_is_refused_before_sending(tmp_path, monkeypatch):
    client = FakeClient()
    results = run(tmp_path, monkeypatch, client, refs=["https://a.invalid/1.png"] * 3)
    assert "at most 2" in results[0].error_msg
    assert client.submits == []


def test_mov_and_the_last_frame_are_saved_under_their_own_extensions(tmp_path, monkeypatch):
    client = FakeClient(
        output={"video_url": "https://result.invalid/v", "last_frame_url": "https://result.invalid/f"},
        files={"https://result.invalid/v": MOV, "https://result.invalid/f": JPG},
    )
    results = run(tmp_path, monkeypatch, client, output_format="mov", return_last_frame=True)
    assert [r.path.suffix for r in results] == [".mov", ".jpg"]


def test_no_workspace_id_stops_the_run(tmp_path, monkeypatch):
    monkeypatch.delenv("ALIBABA_WORKSPACE_ID", raising=False)
    engine = Engine({"endpoint": "happywan"}, tmp_path, api_key="test-key")
    with pytest.raises(EngineError, match="ALIBABA_WORKSPACE_ID"):
        engine.run([InputFile(path=tmp_path / "shot.md", prompt="a lantern")])


def test_each_model_has_a_standby_profile():
    assert [path.stem for path in list_standby_profiles("VID")] == ["happywan-prime", "happywan"]


@pytest.mark.parametrize("model, kw, media", [
    ("happyhorse-1.1-i2v", {"refs": ["https://a.invalid/1.png"]}, [{"type": "first_frame", "url": "https://a.invalid/1.png"}]),
    ("happyhorse-1.0-r2v", {"refs": ["https://a.invalid/1.png", "https://a.invalid/2.png"]},
     [{"type": "reference_image", "url": f"https://a.invalid/{n}.png"} for n in (1, 2)]),
    ("happyhorse-1.0-video-edit", {"slots": {"reference_image": ["https://a.invalid/1.png"], "reference_video": ["https://a.invalid/v.mp4"]}},
     [{"type": "video", "url": "https://a.invalid/v.mp4"}, {"type": "reference_image", "url": "https://a.invalid/1.png"}]),
])
def test_happyhorse_media_goes_in_the_pages_order(tmp_path, monkeypatch, model, kw, media):
    client = FakeClient()
    results = run(tmp_path, monkeypatch, client, endpoint=model, **kw)
    assert [r.status for r in results] == ["ok"]
    assert client.submits[0][0]["input"]["media"] == media


@pytest.mark.parametrize("model, kw, words", [
    ("happyhorse-1.1-t2v", {"refs": ["https://a.invalid/1.png"]}, "takes no reference_image"),
    ("happyhorse-1.1-i2v", {}, "takes 1 first_frame; shot.md has 0"),
    ("happyhorse-1.1-i2v", {"refs": ["https://a.invalid/1.png"] * 2}, "takes 1 first_frame; shot.md has 2"),
    ("happyhorse-1.1-r2v", {}, "takes 1 to 9 reference_image; shot.md has 0"),
    ("happyhorse-1.1-r2v", {"refs": ["https://a.invalid/1.png"] * 10}, "takes 1 to 9 reference_image; shot.md has 10"),
    ("happyhorse-1.0-video-edit", {"slots": {"reference_image": ["https://a.invalid/1.png"]}}, "takes 1 video; shot.md has 0"),
    ("happyhorse-1.0-video-edit",
     {"slots": {"reference_video": ["https://a.invalid/v.mp4"], "reference_image": ["https://a.invalid/1.png"] * 6}},
     "takes 0 to 5 reference_image; shot.md has 6"),
])
def test_happyhorse_wrong_media_counts_stop_before_sending(tmp_path, monkeypatch, model, kw, words):
    client = FakeClient()
    results = run(tmp_path, monkeypatch, client, endpoint=model, **kw)
    assert words in results[0].error_msg
    assert client.submits == []
