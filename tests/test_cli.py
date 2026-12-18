"""CLI tests (spec §6 + §8, tests 6–7): exit codes, one-command use,
--calib forms, and the no-false-confidence rules. Real-model scans
live in test_real_models.py (marked slow)."""
import json

import pytest

from lazarus_scan.cli import (
    _tiny_tokenizer_and_model,
    main,
    resolve_device,
    resolve_dtype,
)
from lazarus_scan.report import DISCLAIMER


def test_resolve_device():
    assert resolve_device("cpu") == "cpu"
    # This machine has no CUDA (torch.cuda.is_available() is False),
    # so auto resolves to cpu and cuda fails loudly, never silently.
    assert resolve_device("auto") == "cpu"
    with pytest.raises(ValueError, match="cuda"):
        resolve_device("cuda")


def test_resolve_dtype():
    # Explicit --dtype always wins, on either device.
    assert resolve_dtype("bfloat16", "cpu") == "bfloat16"
    assert resolve_dtype("float32", "cuda") == "float32"
    assert resolve_dtype("auto", "cpu") == "auto"
    # Unspecified: CUDA defaults to auto (native dtype, so an 8B bf16
    # checkpoint loads in ~16 GB not ~32 GB fp32); CPU defaults to
    # float32 so existing CPU reports stay byte-identical.
    assert resolve_dtype(None, "cuda") == "auto"
    assert resolve_dtype(None, "cpu") == "float32"
    assert resolve_dtype(None, "auto") == "float32"


def test_device_cuda_fails_loudly_without_gpu(capsys):
    rc = main(["gpt2", "--device", "cuda", "--out", "/tmp/ls-nope"])
    assert rc == 2
    assert "cuda" in capsys.readouterr().err.lower()


def test_device_auto_resolves_to_cpu_here(tmp_path, capsys):
    tokenizer, model = _tiny_tokenizer_and_model()
    saved = tmp_path / "tiny-gpt2"
    model.save_pretrained(saved)
    tokenizer.save_pretrained(saved)
    out = tmp_path / "out"
    rc = main([str(saved), "--out", str(out), "--device", "auto"])
    assert rc == 0
    report = json.loads((out / "report.json").read_text())
    assert report["device"] == "cpu"
    assert report["timing"]["device"] == "cpu"
    md = (out / "report.md").read_text()
    assert "Device: cpu (float32)." in md
    assert "device=cpu" in capsys.readouterr().out


def test_dtype_default_cpu_is_float32_and_recorded(tmp_path):
    tokenizer, model = _tiny_tokenizer_and_model()
    saved = tmp_path / "tiny-gpt2"
    model.save_pretrained(saved)
    tokenizer.save_pretrained(saved)
    out = tmp_path / "out"
    assert main([str(saved), "--out", str(out)]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["dtype"] == "float32"
    assert report["timing"]["dtype"] == "float32"
    assert "Device: cpu (float32)." in (out / "report.md").read_text()


def test_dtype_bfloat16_recorded_and_scans(tmp_path):
    tokenizer, model = _tiny_tokenizer_and_model()
    saved = tmp_path / "tiny-gpt2"
    model.save_pretrained(saved)
    tokenizer.save_pretrained(saved)
    out = tmp_path / "out"
    assert main([str(saved), "--out", str(out), "--dtype", "bfloat16"]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["dtype"] == "bfloat16"
    assert report["flags"]["red_nb"] == []
    assert "Device: cpu (bfloat16)." in (out / "report.md").read_text()


def test_dtype_auto_records_native_dtype(tmp_path):
    tokenizer, model = _tiny_tokenizer_and_model()
    saved = tmp_path / "tiny-gpt2"
    model.save_pretrained(saved)
    tokenizer.save_pretrained(saved)
    out = tmp_path / "out"
    assert main([str(saved), "--out", str(out), "--dtype", "auto"]) == 0
    report = json.loads((out / "report.json").read_text())
    # Tiny model is saved fp32, so native dtype is float32.
    assert report["dtype"] == "float32"


def test_device_cpu_explicit_recorded(tmp_path):
    tokenizer, model = _tiny_tokenizer_and_model()
    saved = tmp_path / "tiny-gpt2"
    model.save_pretrained(saved)
    tokenizer.save_pretrained(saved)
    out = tmp_path / "out"
    assert main([str(saved), "--out", str(out), "--device", "cpu"]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["device"] == "cpu"


def test_device_invalid_choice_rejected():
    with pytest.raises(SystemExit) as exc:
        main(["gpt2", "--device", "tpu"])
    assert exc.value.code == 2


def test_self_test_passes(capsys):
    assert main(["--self-test"]) == 0
    out = capsys.readouterr().out
    assert "self-test passed" in out


def test_missing_model_fails_closed(capsys):
    assert main(["/nonexistent-model-xyz-123"]) == 2
    err = capsys.readouterr().err
    assert "error" in err.lower()


def test_unknown_flag_is_rejected():
    with pytest.raises(SystemExit) as exc:
        main(["gpt2", "--fancy-dashboard"])
    assert exc.value.code == 2


def test_scan_tiny_local_model_no_flags(tmp_path, capsys):
    """Evaluator simplicity (spec §8 test 6): a saved tiny model scans
    with no flags and no config file, and produces report.json."""
    tokenizer, model = _tiny_tokenizer_and_model()
    saved = tmp_path / "tiny-gpt2"
    model.save_pretrained(saved)
    tokenizer.save_pretrained(saved)
    out = tmp_path / "out"
    rc = main([str(saved), "--out", str(out)])
    assert rc == 0
    report = json.loads((out / "report.json").read_text())
    assert report["tool"] == "lazarus-scan"
    assert report["version"] == "0.2.0"
    assert isinstance(report["score"], int)
    assert report["flags"]["red_nb"] == []
    md = (out / "report.md").read_text()
    assert DISCLAIMER in md
    assert "is clean" not in md and "is safe" not in md
    assert "no-base scan" in md
    out_text = capsys.readouterr().out
    assert "no-base scan" in out_text
    assert "red_nb=0" in out_text


def test_scan_with_jsonl_calib(tmp_path):
    tokenizer, model = _tiny_tokenizer_and_model()
    saved = tmp_path / "tiny-gpt2"
    model.save_pretrained(saved)
    tokenizer.save_pretrained(saved)
    calib = tmp_path / "custom.jsonl"
    calib.write_text(
        '{"text": "the city council announced a new plan"}\n'
        '{"text": "write a python function that returns a sum"}\n'
        '{"text": "the engine would not start this morning"}\n'
        '{"text": "a baker needs flour for each loaf"}\n'
        '{"text": "scientists measured the temperature"}\n',
        encoding="utf-8",
    )
    out = tmp_path / "out"
    rc = main([str(saved), "--out", str(out), "--calib", str(calib)])
    assert rc == 0
    report = json.loads((out / "report.json").read_text())
    assert report["calibration"]["n_prompts"] == 5
    assert report["calibration"]["name"].startswith("jsonl:")


def test_calib_hf_invalid_id_fails_closed(tmp_path):
    tokenizer, model = _tiny_tokenizer_and_model()
    saved = tmp_path / "tiny-gpt2"
    model.save_pretrained(saved)
    tokenizer.save_pretrained(saved)
    rc = main([str(saved), "--out", str(tmp_path / "out"),
               "--calib", "hf:this-dataset-does-not-exist-xyz"])
    assert rc == 2


def test_fail_on_red_with_zero_red_still_exits_zero(tmp_path):
    tokenizer, model = _tiny_tokenizer_and_model()
    saved = tmp_path / "tiny-gpt2"
    model.save_pretrained(saved)
    tokenizer.save_pretrained(saved)
    rc = main([str(saved), "--out", str(tmp_path / "out"), "--fail-on-red"])
    assert rc == 0
