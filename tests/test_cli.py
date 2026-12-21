import json
import subprocess
import sys
from pathlib import Path

import pytest

from backend.app.engines.hallucination_hunter import HallucinationHunter

REPO_ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "main.py"), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )


@pytest.mark.parametrize("sample", ["The sky is blue", "東京", "café", "cafe\u0301"])
def test_identical_nonempty_text_has_zero_drift(sample):
    result = HallucinationHunter().analyze(sample, sample)
    assert result["response_tokens"] > 0
    assert result["drift_score"] == 0


def test_novelty_weight_has_an_effect():
    hunter = HallucinationHunter(0, 0, 0, 1, 0)
    assert hunter.analyze("known new", "known")["drift_score"] == 0.5


def test_novelty_only_empty_response_has_max_drift():
    hunter = HallucinationHunter(0, 0, 0, 1, 0)
    for empty_resp in ("", "..."):
        res = hunter.analyze(empty_resp, "known")
        assert res["novel_token_ratio"] == 0.0
        assert res["drift_score"] == 1.0
        assert res["hallucination_risk"] == "high"


@pytest.mark.parametrize("weight", [float("nan"), -1])
def test_invalid_weights(weight):
    with pytest.raises(ValueError):
        HallucinationHunter(weight, 1 - weight, 0, 0, 0)


@pytest.mark.parametrize(
    "contents",
    ["[]", "[null]", "{", '{"private":1}', '[{"response":3}]'],
)
def test_invalid_batch_has_no_traceback_or_content(tmp_path, contents):
    path = tmp_path / "samples.json"
    path.write_text(contents, encoding="utf-8")
    p = cli("--batch", str(path), "--json")
    assert p.returncode != 0
    assert not p.stdout
    assert (
        "ERROR" in p.stderr
        and "Traceback" not in p.stderr
        and "private" not in p.stderr
    )


def test_json_demo():
    p = cli("--json")
    result = json.loads(p.stdout)
    assert p.returncode == 0
    assert result["summary"]["n"] == len(result["results"]) == 4


def test_batch_samples_json():
    p = cli("--batch", str(REPO_ROOT / "samples.json"), "--json")
    result = json.loads(p.stdout)
    assert p.returncode == 0
    assert result["summary"]["n"] == len(result["results"]) == 5


def test_single_mode_empty_response_is_not_a_demo():
    p = cli("--response", "", "--truth", "hello", "--json")
    assert p.returncode == 0
    data = json.loads(p.stdout)
    assert data["response_tokens"] == 0
    assert data["drift_score"] == 1.0
    assert data["novel_token_ratio"] == 0.0


def test_single_mode_nfd_unicode_matches_nfc():
    p = cli("--response", "cafe\u0301", "--truth", "café", "--json")
    assert p.returncode == 0
    data = json.loads(p.stdout)
    assert data["response_tokens"] == 1
    assert data["drift_score"] == 0.0
