"""Calibration sets (spec §5 + Amendment A2).

``--calib`` takes three forms, all resolved by :func:`load_calib`:

- built-in name (``calib-v1``, the default): the fixed, seeded set
  shipped with the tool — 100 WikiText-2 test passages + 50 synthetic
  maths prompts + 50 synthetic code prompts, ~28k tokens.
- a JSONL path: one ``{"text": ...}`` per line.
- an HF dataset id: ``hf:<dataset>[:split]`` (loaded via ``datasets``,
  requires a ``text`` column; 200 rows sampled deterministically).

Same rules for every form: same set, same order, same seed.
The manifest records name + SHA-256 (for HF: id + revision + split +
row count + SHA of the sampled texts). Everything runs locally.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

BUILTIN_NAME = "calib-v1"
N_PROMPTS = 200


def _sha256_texts(texts: list[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()


def _builtin_path() -> Path:
    return Path(__file__).resolve().parent / "calib-v1.jsonl"


def _load_jsonl(path: str) -> list[str]:
    texts = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: not valid JSON: {exc}") from exc
            if not isinstance(obj, dict) or not isinstance(obj.get("text"), str):
                raise ValueError(
                    f"{path}:{lineno}: each line must be {{\"text\": ...}}"
                )
            texts.append(obj["text"])
    if not texts:
        raise ValueError(f"{path}: no prompts found")
    return texts


def _load_builtin() -> tuple[list[str], dict]:
    path = _builtin_path()
    if not path.exists():
        raise FileNotFoundError(
            f"built-in calibration set {BUILTIN_NAME} is missing from the "
            f"installed package ({path}); reinstall lazarus-scan"
        )
    texts = _load_jsonl(str(path))
    manifest = {
        "name": BUILTIN_NAME,
        "n_prompts": len(texts),
        "seed": 0,
        "sha256": _sha256_texts(texts),
        "source": "built-in calib-v1 (WikiText-2 test + synthetic maths/code)",
    }
    return texts, manifest


def _load_hf(spec: str, seed: int) -> tuple[list[str], dict]:
    """``spec`` is ``hf:<dataset>[:split]``."""
    rest = spec[len("hf:"):]
    if ":" in rest:
        dataset_id, split = rest.split(":", 1)
    else:
        dataset_id, split = rest, "train"
    if not dataset_id:
        raise ValueError("--calib hf: form needs a dataset id, e.g. hf:wikitext")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "--calib hf: needs the `datasets` package "
            "(pip install lazarus-scan[hf] or pip install datasets)"
        ) from exc
    try:
        ds = load_dataset(dataset_id, split=split)
    except Exception as exc:
        raise ValueError(
            f"could not load HF dataset {dataset_id!r} split {split!r}: {exc}"
        ) from exc
    if "text" not in ds.column_names:
        raise ValueError(
            f"HF dataset {dataset_id!r} has no 'text' column "
            f"(columns: {ds.column_names}); --calib hf: needs a text column"
        )
    all_texts = [str(t) for t in ds["text"] if str(t).strip()]
    if not all_texts:
        raise ValueError(f"HF dataset {dataset_id!r} split {split!r} has no non-empty texts")
    if len(all_texts) > N_PROMPTS:
        rng = random.Random(seed)
        idx = sorted(rng.sample(range(len(all_texts)), N_PROMPTS))
        texts = [all_texts[i] for i in idx]
    else:
        texts = all_texts
    manifest = {
        "name": f"hf:{dataset_id}:{split}",
        "n_prompts": len(texts),
        "seed": seed,
        "sha256": _sha256_texts(texts),
        "source": "huggingface datasets",
        "hf_dataset": dataset_id,
        "hf_revision": "main",
        "hf_split": split,
        "hf_row_count": len(all_texts),
    }
    return texts, manifest


def load_calib(spec: str | None, seed: int = 0) -> tuple[list[str], dict]:
    """Resolve a --calib value to (texts, manifest). ``spec`` None or
    'calib-v1' means the built-in set. ``n_tokens`` is filled in by the
    caller after tokenization (it depends on the model's tokenizer)."""
    if spec is None or spec == BUILTIN_NAME:
        texts, manifest = _load_builtin()
    elif spec.startswith("hf:"):
        texts, manifest = _load_hf(spec, seed)
    elif os.path.exists(spec):
        texts = _load_jsonl(spec)
        manifest = {
            "name": f"jsonl:{Path(spec).name}",
            "n_prompts": len(texts),
            "seed": seed,
            "sha256": _sha256_texts(texts),
            "source": f"JSONL file {spec}",
        }
    else:
        raise ValueError(
            f"--calib {spec!r} is not a built-in name ({BUILTIN_NAME}), "
            "an existing JSONL path, or an hf:<dataset>[:split] id"
        )
    manifest["seed"] = seed
    return texts, manifest
