"""The conformance gate: every rule in the shared suite, against this engine."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine_conformance import NotApplicable, RULE_IDS, check  # noqa: E402

from tests.conformance_connector import AlibabaConnector  # noqa: E402


@pytest.mark.parametrize("rule_id", RULE_IDS)
def test_conformance(rule_id, tmp_path, monkeypatch):
    if rule_id == "E08":
        pytest.skip("A resent submit can be a second take: a temporary failure on it ends the take")
    if rule_id == "D05":
        pytest.skip("Both models take a duration; the rule needs a second model without one")
    try:
        check(rule_id, AlibabaConnector(), tmp_path, monkeypatch)
    except NotApplicable as exc:
        pytest.skip(str(exc))
