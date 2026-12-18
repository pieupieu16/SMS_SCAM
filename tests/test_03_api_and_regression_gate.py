#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CI Gate #3: FastAPI Endpoints Contract Tests & Real Dual-ONNX Regression Gate.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import MODELS_DIR, app

client = TestClient(app)

REQUIRED_WEIGHTS = (
    "phobert_scam_end2end_v6_int8.onnx",
    "phobert_tokenizer_assets.json",
    "mbert_scam_end2end_v6_int8.onnx",
    "mbert_tokenizer_assets.json",
    "tier1_char_svm_v6.joblib",
    "tf_phobert_scam_detector_v6.keras",
    "tf_mbert_scam_detector_v6.keras",
)
ALL_WEIGHTS_PRESENT = all((MODELS_DIR / fn).exists() for fn in REQUIRED_WEIGHTS)


def test_health_and_static_ui_endpoints():
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "healthy"
    assert "pure_argmax" in body["decision_rule"]

    r_fav = client.get("/favicon.ico")
    assert r_fav.status_code == 200
    assert "image/svg+xml" in r_fav.headers.get("content-type", "")

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "VN-ScamGuard AI" in r_home.text

    r_pitch = client.get("/pitch-3d")
    assert r_pitch.status_code == 200
    assert "Three.js" in r_pitch.text or "three" in r_pitch.text.lower()


def test_realtime_summary_samples_references_and_telemetry():
    from app.main import PROC_DIR, V6_RESULTS_PATH

    assert client.get("/api/v5-comparison").status_code == 200
    assert client.get("/api/references").status_code == 200
    assert client.get("/api/ab-telemetry").status_code == 200

    if V6_RESULTS_PATH.exists():
        r_v6 = client.get("/api/v6-summary")
        assert r_v6.status_code == 200
        d_v6 = r_v6.json()
        assert d_v6["v6_zero_threshold_cascade"]["f1"] >= 85.0
        assert "probs_a_v6" not in d_v6
    else:
        assert client.get("/api/v6-summary").status_code == 404

    if (PROC_DIR / "ab_evaluation_summary.json").exists():
        assert client.get("/api/summary").status_code == 200
    else:
        assert client.get("/api/summary").status_code == 404

    if (PROC_DIR / "test_set_597_predictions.json").exists():
        for mode in ("all", "a_better", "b_better", "scam", "ham", "unaccented"):
            r_ts = client.get(f"/api/test-samples?filter_mode={mode}&limit=10")
            assert r_ts.status_code == 200
            assert "items" in r_ts.json()
    else:
        assert client.get("/api/test-samples?filter_mode=all&limit=10").status_code == 404


def test_input_validation_error_contracts():
    assert client.post("/api/ab-predict", json={"message": "   "}).status_code == 400
    assert client.post("/api/ab-route", json={"message": ""}).status_code == 400
    assert client.post(
        "/api/ab-feedback", json={"message": "test", "true_label": 9}
    ).status_code == 400


@pytest.mark.real_weights
@pytest.mark.skipif(
    not ALL_WEIGHTS_PRESENT,
    reason="Real Dual-ONNX binary weights not cached on this runner",
)
def test_real_weights_sha256_and_dual_onnx_regression_gate():
    # 1. Weights verification endpoint
    r_wv = client.get("/api/keras-weights-verify")
    assert r_wv.status_code == 200
    wv = r_wv.json()
    assert wv["zero_surrogate_model_a"] is True
    assert wv["zero_surrogate_model_b"] is True
    assert wv["zero_lookup_table"] is True

    # 2. Regression Gate: Obfuscated URL [.] Biometrics Phishing MUST be caught by ALL models (Pure argmax)
    obf_scam = (
        "[TB] Thong bao: Tai khoan cua quy khach se bi tam ngung giao dich online tu ngay mai "
        "do chua cap nhat du lieu sinh trac hoc theo quy dinh moi. "
        "Vui long cap nhat ngay tai: https://capnhat-nganhang[.]vip."
    )
    r_scam = client.post("/api/ab-predict", json={"message": obf_scam})
    assert r_scam.status_code == 200
    ds = r_scam.json()
    assert ds["zero_surrogate_both_models"] is True
    assert ds["model_a"]["label"] == 1 and ds["model_a"]["scam_prob_pct"] >= 90.0
    assert ds["model_b"]["label"] == 1 and ds["model_b"]["scam_prob_pct"] >= 90.0
    assert ds["deep_ensemble"]["label"] == 1
    assert ds["two_stage_cascade"]["label"] == 1
    assert len(ds["neural_attention_tokens"]) >= 10
    assert len(ds["neural_attention_tokens_model_b"]) >= 10

    # 3. Regression Gate: Legitimate Vietcombank OTP MUST be classified HAM (Zero False Positive)
    legit_otp = (
        "Ma OTP xac thuc GD la 066595, hieu luc 2 phut. "
        "Chi tiet GD: Chuyen khoan nhanh tren kenh Mobile cua dich vu VCB Digibank."
    )
    r_ham = client.post("/api/ab-predict", json={"message": legit_otp})
    assert r_ham.status_code == 200
    dh = r_ham.json()
    assert dh["model_a"]["label"] == 0
    assert dh["model_b"]["label"] == 0
    assert dh["deep_ensemble"]["label"] == 0
    assert dh["two_stage_cascade"]["label"] == 0

    # 4. Online Router (100% A, 100% B, and Cascade)
    r_ra = client.post(
        "/api/ab-route",
        json={"message": obf_scam, "user_id": "ci_user", "strategy": "ab_split", "traffic_split_a_pct": 100},
    )
    assert r_ra.status_code == 200 and r_ra.json()["served_variant"] == "model_a_champion"

    r_rb = client.post(
        "/api/ab-route",
        json={"message": obf_scam, "user_id": "ci_user", "strategy": "ab_split", "traffic_split_a_pct": 0},
    )
    assert r_rb.status_code == 200 and r_rb.json()["served_variant"] == "model_b_challenger"

    r_rc = client.post(
        "/api/ab-route",
        json={"message": legit_otp, "user_id": "ci_user", "strategy": "cascade"},
    )
    assert r_rc.status_code == 200 and r_rc.json()["served_prediction"]["label"] == 0
