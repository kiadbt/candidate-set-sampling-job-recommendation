#!/usr/bin/env python3
"""Independently verify the controlled-scale source checkpoint hashes.

The controlled local-reference producer records the exact 140 authoritative
checkpoint files it consumed, including bytes, SHA-256, and selected-row
counts.  This verifier is intentionally independent of the producer: it reads
that immutable audit, streams every recorded file, compares size and SHA-256,
checks the separately recorded source-manifest and integrity-audit hashes, and
emits only a compact aggregate QA record.  It does not release row-level data
or local absolute paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_CHECKPOINTS = 140


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--producer-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_set_digest(records: list[tuple[str, int, str, int]]) -> str:
    payload = json.dumps(sorted(records), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def main() -> None:
    args = parse_args()
    audit_path = args.producer_audit.resolve(strict=True)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    inputs = audit.get("inputs")
    if not isinstance(inputs, list):
        raise ValueError("Producer audit lacks an inputs list")
    if audit.get("checkpoint_files") != EXPECTED_CHECKPOINTS:
        raise ValueError("Producer audit does not declare exactly 140 checkpoints")
    if len(inputs) != EXPECTED_CHECKPOINTS:
        raise ValueError("Producer audit does not contain exactly 140 input records")

    compared: list[tuple[str, int, str, int]] = []
    mismatches: list[str] = []
    seen_paths: set[Path] = set()
    total_bytes = 0
    total_selected_rows = 0
    for index, record in enumerate(inputs):
        path = Path(record["file"]).resolve(strict=True)
        if path in seen_paths:
            mismatches.append(f"duplicate input at record {index}")
            continue
        seen_paths.add(path)
        expected_bytes = int(record["bytes"])
        expected_sha256 = str(record["sha256"])
        selected_rows = int(record["selected_rows"])
        observed_bytes = path.stat().st_size
        observed_sha256 = sha256_file(path)
        if observed_bytes != expected_bytes:
            mismatches.append(f"byte-size mismatch at record {index}")
        if observed_sha256 != expected_sha256:
            mismatches.append(f"SHA-256 mismatch at record {index}")
        relative_identity = "/".join(path.parts[-3:])
        compared.append((relative_identity, observed_bytes, observed_sha256, selected_rows))
        total_bytes += observed_bytes
        total_selected_rows += selected_rows

    auxiliary_results: dict[str, dict[str, object]] = {}
    for key in ("checkpoint_manifest", "authoritative_integrity_audit"):
        specification = audit.get(key)
        if not isinstance(specification, dict):
            raise ValueError(f"Producer audit lacks {key}")
        source = Path(str(specification["path"])).resolve(strict=True)
        observed_sha256 = sha256_file(source)
        expected_sha256 = str(specification["sha256"])
        matches = observed_sha256 == expected_sha256
        if not matches:
            mismatches.append(f"{key} SHA-256 mismatch")
        auxiliary_results[key] = {
            "expected_sha256": expected_sha256,
            "observed_sha256": observed_sha256,
            "matches": matches,
        }

    passed = not mismatches and len(compared) == EXPECTED_CHECKPOINTS
    result = {
        "qa_schema": 1,
        "analysis": "independent controlled local-reference checkpoint-hash validation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "producer_audit_sha256": sha256_file(audit_path),
        "expected_checkpoint_count": EXPECTED_CHECKPOINTS,
        "verified_checkpoint_count": len(compared),
        "unique_checkpoint_count": len(seen_paths),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "total_compressed_bytes": total_bytes,
        "total_selected_rows": total_selected_rows,
        "checkpoint_set_sha256": canonical_set_digest(compared),
        "auxiliary_source_checks": auxiliary_results,
        "path_disclosure": "aggregate only; absolute source paths omitted",
        "passed": passed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not passed:
        raise SystemExit("Independent checkpoint validation failed")


if __name__ == "__main__":
    main()
