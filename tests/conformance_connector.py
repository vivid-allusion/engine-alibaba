"""The four answers the conformance suite needs from this engine: Model Studio's task envelopes, faked."""

from __future__ import annotations

from engine_conformance import Behaviours, Call, Connector, Provider


class AlibabaConnector(Connector):
    package = "engine_alibaba"

    #: Both models take media and a duration, and either words or media alone.
    entries = {
        "text_to_image": "VID-Models/happywan.toml",
        "image_to_video": "VID-Models/happywan.toml",
        "prompt_optional": "VID-Models/happywan-prime.toml",
    }

    provider_modules = ()

    #: Media travels as a list of {type, url} in input.media.
    flat_payload = False

    def entry(self, role):
        entry = super().entry(role)
        if entry:
            # These two pick the address; the rules read every other setting in the body.
            del entry.data["params"]["region"], entry.data["params"]["workspace_id"]
        return entry

    def install(self, monkeypatch, behaviours: Behaviours) -> Provider:
        provider = Provider()
        state = {"submit": list(behaviours.submit_errors), "polls": 0}

        class FakeClient:
            def request_json(self, method, path, payload=None, *, headers=None, params=None):
                if method == "POST":
                    # The suite reads prompt and settings at the top level.
                    flat = {**payload["parameters"], **payload["input"], "model": payload["model"]}
                    provider.calls.append(Call(kind="submit", payload=flat, path=path))
                    if behaviours.submit_error is not None:
                        raise behaviours.submit_error
                    if state["submit"]:
                        raise state["submit"].pop(0)
                    return {"output": {"task_id": "task-1", "task_status": "PENDING"}}

                provider.calls.append(Call(kind="poll", path=path))
                if behaviours.poll_error is not None:
                    raise behaviours.poll_error
                statuses = behaviours.poll_statuses
                index = min(state["polls"], len(statuses) - 1)
                state["polls"] += 1
                output = {"task_id": "task-1", "task_status": statuses[index].upper()}
                if statuses[index] == "succeeded" and behaviours.result_urls:
                    output["video_url"] = behaviours.result_urls[0]
                return {"output": output}

            def download(self, url):
                provider.downloads.append(url)
                provider.calls.append(Call(kind="download", url=url))
                if behaviours.download_error is not None:
                    raise behaviours.download_error
                return behaviours.result_bytes

        fake = FakeClient()
        monkeypatch.setattr(self.engine_class(), "_client", lambda _self: fake)
        monkeypatch.setenv("ALIBABA_WORKSPACE_ID", "ws-conformance")
        return provider
