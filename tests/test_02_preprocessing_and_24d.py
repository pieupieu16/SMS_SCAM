#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CI Gate #2: Unified v6.0 Preprocessing, 3 Root-Cause Fixes, 24-D Feature Engineering & Zero-Leakage Check.
"""

import csv
import os
import numpy as np

from app.main import (
    BASE_DIR,
    DOMAIN_CONFIG_PATH,
    extract_24d_features_v6,
    extract_hosts,
    get_domain_config,
    normalize_sms_pii_and_homographs,
    refang_obfuscated_urls,
)


def test_fix1_url_refanging_and_deobfuscation():
    msg = "Vui long cap nhat ngay tai: https://capnhat-nganhang[.]vip hoac hxxps://vcb-check(.)top."
    refanged, has_obf = refang_obfuscated_urls(msg)
    assert has_obf is True
    assert "https://capnhat-nganhang.vip" in refanged
    assert "https://vcb-check.top" in refanged
    hosts = extract_hosts(msg)
    assert "capnhat-nganhang.vip" in hosts
    assert "vcb-check.top" in hosts


def test_fix2_and_fix3_biometrics_and_generic_banking_24d():
    phishing_sms = (
        "[TB] Thong bao: Tai khoan cua quy khach se bi tam ngung giao dich online tu ngay mai "
        "do chua cap nhat du lieu sinh trac hoc theo quy dinh moi. "
        "Vui long cap nhat ngay tai: https://capnhat-nganhang[.]vip."
    )
    vec = extract_24d_features_v6(phishing_sms)
    assert vec.shape == (24,)
    assert vec.dtype == np.float32
    # Scaled by 2.5 when active (= 2.5)
    assert vec[0] == 2.5, "f0_url must fire after refanging [.]"
    assert vec[1] == 2.5, "f1_susp_tld (.vip) must fire"
    assert vec[3] == 2.5, "f3_evasion ([.]) must fire"
    assert vec[5] == 2.5, "f5_lock_urg (tam ngung giao dich / sinh trac hoc) must fire"
    assert vec[7] == 2.5, "f7_bank_phish (generic tai khoan quy khach + untrusted url) must fire"
    assert vec[17] == 2.5, "f17_untrusted_link must fire"
    assert vec[23] == 2.5, "f23_brand_mismatch must fire"


def test_official_bank_whitelist_prevents_false_alarm_features():
    legit_vcb = (
        "Vietcombank thong bao: Quy khach tra cuu bieu phi moi tai https://vietcombank.com.vn. "
        "Ma OTP xac thuc GD la 482910, khong chia se ma nay."
    )
    vec = extract_24d_features_v6(legit_vcb)
    assert vec[7] == 0.0, "f7_bank_phish must NOT fire for official vietcombank.com.vn"
    assert vec[10] == 2.5, "f10_legit_otp must fire"
    assert vec[11] == 2.5 and vec[16] == 2.5, "official domain whitelist flags must fire"
    assert vec[23] == 0.0, "f23_brand_mismatch must be 0 for official bank URL"


def test_cyrillic_homograph_and_pii_normalization():
    # 'с' in 'xaс' is Cyrillic U+0441
    evasive = "VIETCOMBANK: Vui long xa\u0441 minh SĐT 0912345678 nhan 5.000.000d ngay 15/11/2026."
    norm_txt, has_evasion = normalize_sms_pii_and_homographs(evasive)
    assert has_evasion is True
    assert "xac minh" in norm_txt
    assert "[PHONE]" in norm_txt
    assert "[MONEY]" in norm_txt
    assert "[DATE]" in norm_txt


def test_realtime_domain_config_reload():
    cfg1 = get_domain_config()
    assert "vietcombank.com.vn" in cfg1["_official_bank"]
    # Touch mtime without altering file content and confirm reload succeeds cleanly
    st = DOMAIN_CONFIG_PATH.stat()
    os.utime(DOMAIN_CONFIG_PATH, (st.st_atime, st.st_mtime + 1))
    try:
        cfg2 = get_domain_config()
        assert cfg2["version"] == cfg1["version"]
    finally:
        os.utime(DOMAIN_CONFIG_PATH, (st.st_atime, st.st_mtime))


def test_dataset_split_and_augmentation_zero_leakage():
    tr_p = BASE_DIR / "data" / "raw" / "train.csv"
    te_p = BASE_DIR / "data" / "raw" / "test.csv"
    v6_p = BASE_DIR / "data" / "processed" / "colab_v6_dapt_results.json"

    if tr_p.exists() and te_p.exists():
        with open(tr_p, encoding="utf-8-sig") as f:
            tr_rows = list(csv.DictReader(f))
        with open(te_p, encoding="utf-8-sig") as f:
            te_rows = list(csv.DictReader(f))
        assert len(tr_rows) == 2394 and len(te_rows) == 597
        # Stratified scam ratio (~26.5% - 26.8%) preserved across train and locked test
        tr_scam_ratio = sum(int(r["label"]) for r in tr_rows) / len(tr_rows)
        te_scam_ratio = sum(int(r["label"]) for r in te_rows) / len(te_rows)
        assert abs(tr_scam_ratio - te_scam_ratio) < 0.015

        # Zero label-contradiction leakage across splits
        tr_label_map = {r["message"].strip(): int(r["label"]) for r in tr_rows}
        contradictions = sum(
            1
            for r in te_rows
            if r["message"].strip() in tr_label_map and tr_label_map[r["message"].strip()] != int(r["label"])
        )
        assert contradictions == 0, f"Found {contradictions} label contradictions between train and test!"

    if v6_p.exists():
        import json

        v6_d = json.loads(v6_p.read_text(encoding="utf-8"))
        max_j = v6_d["protocol"]["zero_leakage_max_jaccard_pack_vs_test"]
        assert max_j < 0.45, f"Synthetic pack Jaccard vs test too high: {max_j}"
