"""Helpers for the corrected rerun. The historical evaluator is kept unchanged."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def interval_tps(tokens, previous_tokens, seconds):
    """A partial final interval contains fewer steps than the logging period."""
    if seconds <= 0 or tokens <= previous_tokens:
        raise ValueError("The logging interval must advance in tokens and time")
    return (tokens - previous_tokens) / seconds


def verify_evaluator(root):
    root = Path(root)
    expected = (root / "eval_frozen.sha256").read_text().split()[0]
    if sha256(root / "eval_frozen.py") != expected:
        raise ValueError("Frozen evaluator hash mismatch")
    return expected


def evaluate(root, ckpt, destination, log):
    """Publish evaluation JSON only after success and provenance checks."""
    root, ckpt, destination = map(Path, (root, ckpt, destination))
    expected = verify_evaluator(root)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        pending = Path(tmp) / "eval.json"
        cmd = [sys.executable, str(root / "eval_frozen.py"), "--ckpt", str(ckpt),
               "--out", str(pending)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.stdout.strip():
            log(p.stdout.strip())
        if p.stderr.strip():
            log(p.stderr.strip())
        if p.returncode:
            log(f"EVAL FAILED (exit {p.returncode})")
            p.check_returncode()
        result = json.loads(pending.read_text())
        if (result["eval_frozen_sha256"] != expected
                or Path(result["ckpt"]).resolve() != ckpt.resolve()
                or result["meta"]["args"]["name"] != destination.parent.name
                or result["config"]["top_k"] != 2):
            raise ValueError("Inconsistent evaluation metadata")
        os.replace(pending, destination)
