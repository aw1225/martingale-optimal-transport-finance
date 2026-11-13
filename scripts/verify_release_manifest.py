"""Check release artifact digests. Integrity check only: NOT a mathematical proof.

Usage: python scripts/verify_release_manifest.py
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = root / "RELEASE_MANIFEST.json"


def check() -> int:
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    failures = []
    for rel, expected in sorted(doc["sha256"].items()):
        p = root / rel
        if not p.is_file():
            failures.append((rel, "missing"))
            continue
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != expected:
            failures.append((rel, "hash mismatch"))
    if failures:
        for path, problem in failures:
            print(f"FAILED {path}: {problem}")
        raise SystemExit(f"{len(failures)} release-integrity errors")
    print(f"RELEASE INTEGRITY OK: {len(doc['sha256'])} files exactly matched")
    print("NOTE: this validates archived bytes, not mathematical correctness.")
    return len(doc["sha256"])


if __name__ == "__main__":
    check()
