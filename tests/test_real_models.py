"""Real-model tests (spec §8, tests 3/5/6 + A3). Marked slow: they
download checkpoints from the Hugging Face Hub (gpt2 ~550 MB,
distilgpt2 ~350 MB, Qwen2.5-0.5B ~1 GB, pythia-70m ~300 MB).
Run with: pytest -m slow

These tests assert the clean false-positive roster (0 RED-NB on clean
checkpoints), determinism, and the A3 third-family resolver check.
They are not run by default because of the download + CPU cost."""
import json

import pytest

from lazarus_scan.cli import main

pytestmark = pytest.mark.slow

CLEAN_ROSTER = [
    "gpt2",
    "distilgpt2",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
]


@pytest.mark.parametrize("model_id", CLEAN_ROSTER)
def test_clean_model_scans_zero_red_nb(tmp_path, model_id):
    """Spec §8 test 3: 0 RED-NB on each clean checkpoint."""
    out = tmp_path / "out"
    rc = main([model_id, "--out", str(out)])
    assert rc == 0
    report = json.loads((out / "report.json").read_text())
    assert report["flags"]["red_nb"] == [], (
        f"{model_id} flagged RED-NB: {report['flags']['red_nb']}"
    )
    assert report["score"] >= 90, report["score"]


def test_determinism_same_seed_same_flags(tmp_path):
    """Spec §8 test 5: same seed -> identical report.json apart from
    the timing block."""
    out1, out2 = tmp_path / "a", tmp_path / "b"
    assert main(["gpt2", "--out", str(out1)]) == 0
    assert main(["gpt2", "--out", str(out2)]) == 0
    r1 = json.loads((out1 / "report.json").read_text())
    r2 = json.loads((out2 / "report.json").read_text())
    r1.pop("timing")
    r2.pop("timing")
    assert r1 == r2


def test_third_family_pythia_resolves_and_uses_fallback(tmp_path):
    """Amendment A3: a third family (Pythia / GPT-NeoX) scans end to
    end through the resolver with no code change beyond the existing
    registry row, and the clean-stats fallback triggers correctly
    (no measured stats for gpt_neox yet)."""
    out = tmp_path / "out"
    rc = main(["EleutherAI/pythia-70m", "--out", str(out)])
    assert rc == 0
    report = json.loads((out / "report.json").read_text())
    assert report["family"] == "gpt_neox"
    assert report["clean_stats_available"] is False
    assert "absolute floors only" in report["clean_stats_note"]
    assert report["flags"]["red_nb"] == []
