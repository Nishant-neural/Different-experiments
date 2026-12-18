"""lazarus-scan: a small, defensive, CPU-friendly evaluator that checks
one open-weight checkpoint for dormant neurons rewritten as Lazarus
Trojans. Scans and reports only — it never edits weights, searches
for triggers, or generates payloads.

Runtime deps (only these): torch (CPU), transformers, numpy.
``datasets`` is imported lazily, only when --calib uses an hf: id.
"""

__version__ = "0.2.0"
