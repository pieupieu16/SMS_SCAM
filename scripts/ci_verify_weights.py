#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CI/CD Artifact Integrity Gate:
Kiểm chứng mã băm SHA256 & kích thước byte của toàn bộ 6 tệp trọng số thật trên đĩa
đối chiếu trực tiếp với `data/processed/colab_v6_dapt_results.json`.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
V6_JSON = BASE_DIR / "data" / "processed" / "colab_v6_dapt_results.json"
MODELS_DIR = BASE_DIR / "data" / "processed" / "saved_models"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SHA256 integrity of v6.1 model artifacts")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Validate manifest hashes without failing if large binary weights are not downloaded on cloud CI",
    )
    args = parser.parse_args()

    if not V6_JSON.exists():
        if args.allow_missing:
            print(f"[SKIP] {V6_JSON.relative_to(BASE_DIR)} is gitignored on cloud runner; skipping local artifact check.")
            return 0
        print(f"[FAIL] Missing manifest: {V6_JSON}")
        return 1

    meta = json.loads(V6_JSON.read_text(encoding="utf-8"))
    expected = [
        (
            "phobert_scam_end2end_v6_int8.onnx",
            meta["onnx_v6_export"]["file_bytes"],
            meta["onnx_v6_export"]["sha256"],
        ),
        (
            "mbert_scam_end2end_v6_int8.onnx",
            meta["onnx_b_v6_export"]["file_bytes"],
            meta["onnx_b_v6_export"]["sha256"],
        ),
        (
            "mbert_tokenizer_assets.json",
            meta["mbert_tokenizer_assets"]["file_bytes"],
            meta["mbert_tokenizer_assets"]["sha256"],
        ),
        (
            "tier1_char_svm_v6.joblib",
            meta["tier1_char_svm_v6"]["file_bytes"],
            meta["tier1_char_svm_v6"]["sha256"],
        ),
        (
            "tf_phobert_scam_detector_v6.keras",
            meta["v6_model_a_phobert"]["keras_bytes"],
            meta["v6_model_a_phobert"]["keras_sha256"],
        ),
        (
            "tf_mbert_scam_detector_v6.keras",
            meta["v6_model_b_mbert"]["keras_bytes"],
            meta["v6_model_b_mbert"]["keras_sha256"],
        ),
    ]

    print("=" * 88)
    print(" VN-ScamGuard AI v6.1 — CI/CD Model Artifact SHA256 Integrity Gate")
    print("=" * 88)

    missing = 0
    for fname, exp_bytes, exp_sha in expected:
        assert len(exp_sha) == 64 and exp_bytes > 0, f"Invalid manifest entry for {fname}"
        fpath = MODELS_DIR / fname
        if not fpath.exists():
            missing += 1
            status = "SKIP (Not cached)" if args.allow_missing else "MISSING"
            print(f"  [{status}] {fname} (expected {exp_bytes:,} bytes | {exp_sha[:16]}...)")
            continue
        actual_bytes = fpath.stat().st_size
        actual_sha = sha256_file(fpath)
        if actual_bytes != exp_bytes or actual_sha != exp_sha:
            print(f"  [FAIL] {fname}: size={actual_bytes} (exp {exp_bytes}), sha={actual_sha} (exp {exp_sha})")
            return 1
        print(f"  [VERIFIED 100%] {fname:38s} | {actual_bytes:12,d} B | SHA256={actual_sha[:20]}...")

    if missing > 0 and not args.allow_missing:
        print(f"\n[FAIL] {missing} required weight artifact(s) missing in {MODELS_DIR}")
        return 1

    print("-" * 88)
    print(f"[PASS] Artifact Gate Passed ({len(expected) - missing}/{len(expected)} binary weights verified on disk).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
