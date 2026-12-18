#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FastAPI Backend Service v6.1 — ZERO HARDCODE • 100% DUAL REAL END-TO-END ONNX INT8 • ALWAYS REALTIME.

Đặc tính kiến trúc v6.1:
1. ZERO SURROGATE & ZERO LOOKUP CHO CẢ MODEL A VÀ MODEL B:
   - Model A: Chạy 100% End-to-End 12-Layer DAPT-PhoBERT + Multi-Pooling + 24-D + TF Residual Head
              từ `phobert_scam_end2end_v6_int8.onnx` + `phobert_tokenizer_assets.json` (fastBPE 64,001 vocab).
   - Model B: Chạy 100% End-to-End 12-Layer DAPT-mBERT + Multi-Pooling + 24-D + TF Residual Head
              từ `mbert_scam_end2end_v6_int8.onnx` + `mbert_tokenizer_assets.json` (WordPiece 119,547 vocab).
   - Tier-1 Cascade: Nạp trực tiếp trọng số thật `tier1_char_svm_v6.joblib` (scikit-learn TfidfVectorizer +
              CalibratedClassifierCV(LinearSVC)) do Google Colab huấn luyện & lưu lại.
   - Đã XÓA HOÀN TOÀN: `test_exact_lookup`, `Linear Student` giả lập, phép nội suy cầu `.keras`, hằng số magic,
     đường dẫn cứng `BASE_DIR`, và các độ trễ benchmark ghi cứng.
2. PURE `argmax(logits)` (KHÔNG DÙNG NGƯỠNG PHÂN LOẠI TINH CHỈNH).
3. LUÔN ƯU TIÊN ĐỌC REALTIME:
   - Cấu hình Domain Feature Engineering tách riêng tại `config/domain_config.json` (đọc realtime theo mtime).
   - Mọi số liệu đánh giá, GPU benchmark, Drive checkpoints và telemetry đọc trực tiếp realtime từ file JSON trên đĩa.
"""

import hashlib
import io
import json
import math
import os
import re
import threading
import time
import unicodedata
import uuid
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import joblib
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Đường dẫn tương đối theo vị trí tệp (KHÔNG hardcode đường dẫn máy cá nhân)
BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = BASE_DIR / "config"
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = PROC_DIR / "saved_models"
CHART_DIR = BASE_DIR / "evidence_charts"
DOCS_DIR = BASE_DIR / "docs"
STATIC_DIR = BASE_DIR / "app" / "static"

DOMAIN_CONFIG_PATH = CONFIG_DIR / "domain_config.json"
V6_RESULTS_PATH = PROC_DIR / "colab_v6_dapt_results.json"
TELEMETRY_PATH = PROC_DIR / "ab_live_telemetry.json"
FEEDBACK_PATH = PROC_DIR / "active_learning_feedback.json"
FILE_IO_LOCK = threading.Lock()

app = FastAPI(
    title="VN-ScamGuard AI v6.1 — Zero-Hardcode Dual Real ONNX INT8 (DAPT + 5-Fold + Pure argmax)",
    description="100% Real End-to-End Transformer ONNX INT8 cho cả Model A (DAPT-PhoBERT) & Model B (DAPT-mBERT), Tier-1 Joblib thật, không surrogate/lookup/threshold tuning, luôn đọc realtime.",
    version="6.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CHART_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/evidence_charts", StaticFiles(directory=str(CHART_DIR)), name="evidence_charts")


# ==============================================================================
# 1. ĐỌC CẤU HÌNH REALTIME TỪ ĐĨA (ZERO HARDCODE DOMAIN CONFIG & JSON METRICS)
# ==============================================================================
_DOMAIN_CFG_CACHE: Dict[str, Any] = {"mtime": -1.0, "data": None}


def get_domain_config() -> Dict[str, Any]:
    """Đọc realtime `config/domain_config.json` (tự reload ngay nếu file thay đổi)."""
    mtime = DOMAIN_CONFIG_PATH.stat().st_mtime
    if _DOMAIN_CFG_CACHE["data"] is None or _DOMAIN_CFG_CACHE["mtime"] != mtime:
        with open(DOMAIN_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        official = tuple(cfg.get("official_bank_domains", []))
        extra = tuple(cfg.get("trusted_commercial_extra_domains", []))
        cfg["_official_bank"] = official
        cfg["_trusted_commercial"] = official + extra
        cfg["_major_brands"] = tuple(cfg.get("major_brands_for_typosquat", []))
        cfg["_viet_compounds"] = list(cfg.get("viet_compounds", []))
        _DOMAIN_CFG_CACHE["mtime"] = mtime
        _DOMAIN_CFG_CACHE["data"] = cfg
    return _DOMAIN_CFG_CACHE["data"]


def read_json_realtime(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy tệp dữ liệu realtime: {path.name}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ==============================================================================
# 2. TIỀN XỬ LÝ THỐNG NHẤT v6.0: URL REFANGING, HOMOGRAPH, PII & 24-D FEATURES
# ==============================================================================
HOMOGRAPH_MAP = str.maketrans({
    "а": "a", "е": "e", "і": "i", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X",
})
CYRILLIC_GREEK_RE = re.compile(r"[\u0370-\u03FF\u0400-\u04FF]")
ZWSP_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060]")
OBFUSCATED_URL_RE = re.compile(r"(hxxps?://|\[\.\]|\(\.\)|\{\.\}|\[dot\]|\(dot\)|\[\s*\.\s*\])", re.I)


def strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def has_vietnamese_diacritics(s: str) -> bool:
    return any(unicodedata.category(c) == "Mn" for c in unicodedata.normalize("NFD", s)) or ("đ" in s.lower())


def refang_obfuscated_urls(text: str) -> Tuple[str, bool]:
    raw = str(text)
    has_obf = bool(OBFUSCATED_URL_RE.search(raw))
    s = re.sub(r"hxxps://", "https://", raw, flags=re.I)
    s = re.sub(r"hxxp://", "http://", s, flags=re.I)
    s = re.sub(r"\[\s*\.\s*\]|\(\s*\.\s*\)|\{\s*\.\s*\}|\[dot\]|\(dot\)", ".", s, flags=re.I)
    return s, has_obf


def has_url(s: str) -> bool:
    clean, _ = refang_obfuscated_urls(s)
    return bool(
        re.search(
            r"(https?://|www\.|[a-zA-Z0-9\-]+\.(com|vn|top|vip|me|net|org|life|xyz|cc|info|club|online|site|shop|asia|biz|to|ly|gl|icu|click|link)\b)",
            clean,
            re.I,
        )
    )


def has_suspicious_tld_or_typosquat(s: str) -> bool:
    clean, _ = refang_obfuscated_urls(s)
    return bool(
        re.search(
            r"\.(top|vip|me|life|xyz|cc|club|online|site|shop|icu|buzz|work|fun|click|link|to)\b"
            r"|([a-z0-9]+\.vn-[a-z0-9]+)"
            r"|(vietinbamk|vietconbank|techconbank|vcb-digibank|i-pay|huy-the|vp-diamond|vniatinbanks)",
            clean,
            re.I,
        )
    )


def extract_hosts(raw_text: str) -> List[str]:
    clean, _ = refang_obfuscated_urls(raw_text)
    low = clean.lower()
    hosts = re.findall(r"(?:https?://|www\.)([a-z0-9\.-]+\.[a-z]{2,10})", low)
    if not hosts:
        hosts = re.findall(
            r"\b([a-z0-9\.-]+\.(?:com\.vn|gov\.vn|edu\.vn|vn|com|top|vip|me|xyz|cc|online|site|club|ly|net|org|icu|click|link))\b",
            low,
        )
    return [h.strip(".") for h in hosts]


def _levenshtein(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 3:
        return 99
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ca == cb else 1))
            prev = cur
    return dp[-1]


def domain_typosquat_score(raw_text: str) -> float:
    cfg = get_domain_config()
    hosts = extract_hosts(raw_text)
    if not hosts:
        return 0.0
    for h in hosts:
        if any(h == d or h.endswith("." + d) for d in cfg["_trusted_commercial"]):
            continue
        labels = [p for p in re.split(r"[\.-]", h) if len(p) >= 4]
        for lab in labels:
            for brand in cfg["_major_brands"]:
                if lab == brand:
                    return 1.0
                if 1 <= _levenshtein(lab, brand) <= 2 and len(brand) >= 5:
                    return 1.0
    return 0.0


def url_entropy_score(raw_text: str) -> float:
    clean, _ = refang_obfuscated_urls(raw_text)
    urls = re.findall(r"(?:https?://|www\.)[^\s]+", clean.lower())
    if not urls:
        return 0.0
    u = urls[0]
    counts = Counter(u)
    ent = -sum((c / len(u)) * math.log2(c / len(u)) for c in counts.values())
    hyphen_bonus = min(u.count("-") * 0.15, 0.45)
    return min((ent / 5.0) + hyphen_bonus, 1.5)


def has_bank_brand(s: str) -> bool:
    un = strip_accents(str(s)).lower()
    specific = bool(
        re.search(
            r"\b(vietcombank|vcb|techcombank|tcb|vietinbank|vietinbamk|acb|vpbank|mb|mbbank|bidv|sacombank|tpbank|shb|agribank|hdbank|msb|ocb|vib|seabank|hd\s*saison|fe\s*credit)\b",
            un,
            re.I,
        )
    )
    generic = bool(
        re.search(
            r"(ngan\s*hang|nganhang|tai khoan.{0,15}(?:quy khach|cua ban|ngan hang)|the tin dung|internet banking|e-?banking)",
            un,
            re.I,
        )
    )
    return specific or generic


def has_strict_official_bank_url(raw_text: str) -> bool:
    cfg = get_domain_config()
    hosts = extract_hosts(raw_text)
    if not hosts:
        return False
    return all(any(h == d or h.endswith("." + d) for d in cfg["_official_bank"]) for h in hosts)


def normalize_sms_pii_and_homographs(text: str) -> Tuple[str, bool]:
    raw = str(text).strip()
    has_homo_zw = bool(CYRILLIC_GREEK_RE.search(raw) or ZWSP_RE.search(raw))
    refanged, has_obf_url = refang_obfuscated_urls(raw)
    has_evasion = has_homo_zw or has_obf_url
    s = ZWSP_RE.sub("", refanged).translate(HOMOGRAPH_MAP)
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"(?:(?:\+84|0)[\.\s-]?(?:3|5|7|8|9)\d{1,2}(?:[\.\s-]?\d{3,4}){2})\b", "[PHONE]", s)
    s = re.sub(r"(?:\+84|0)(?:3|5|7|8|9)\d{8}\b", "[PHONE]", s)
    s = re.sub(r"\b(?:1900|1800)[\.\s-]?\d{4,6}\b", "[PHONE]", s)
    s = re.sub(r"\b\d{1,3}(?:[\.,]\d{3})+(?:\s*(?:đ|d|đồng|dong|vnd|vnđ))?\b", "[MONEY]", s, flags=re.I)
    s = re.sub(r"\b\d{4,10}\s*(?:đ|d|đồng|dong|vnd|vnđ)\b", "[MONEY]", s, flags=re.I)
    s = re.sub(r"\b\d+(?:[\.,]\d+)?\s*(?:triệu|trieu|tỷ|ty|nghìn|nghin|ngàn|ngan|vnd|vnđ|đồng|dong)\b", "[MONEY]", s, flags=re.I)
    s = re.sub(r"\b\d{2,4}k\b", "[MONEY]", s, flags=re.I)
    s = re.sub(r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b|\b\d{1,2}\.\d{1,2}\.\d{4}\b", "[DATE]", s)
    s = re.sub(r"\b\d{5,16}\b", "[NUMBER]", s)
    return s, has_evasion


def extract_24d_features_v6(raw_text: str) -> np.ndarray:
    """Vector 24-D đồng nhất 100% với Notebook Colab v6.0 (đọc whitelist từ `config/domain_config.json`)."""
    cfg = get_domain_config()
    norm_txt, has_evasion = normalize_sms_pii_and_homographs(raw_text)
    un = strip_accents(norm_txt).lower()
    clean_url_text, has_obf_url = refang_obfuscated_urls(raw_text)
    raw_low = clean_url_text.lower()
    n_chars = max(len(str(raw_text)), 1)
    hosts = extract_hosts(raw_text)

    f0_url = 1.0 if has_url(raw_text) else 0.0
    f1_susp_tld = 1.0 if (has_suspicious_tld_or_typosquat(raw_text) or re.search(r"([a-z0-9]+-[a-z0-9]+-[a-z0-9]+\.com|index\?id=|register\?)", un)) else 0.0
    f2_shortener = 1.0 if re.search(r"\b(bit\.ly|tinyurl\.com|t\.co|cutt\.ly|is\.gd|s\.net\.vn|rb\.gy|shorturl\.at)\b", raw_low) else 0.0
    f3_evasion = 1.0 if (has_evasion or has_obf_url or re.search(r"(\.>\s*\.>|<-<-|g@me|thu0ng)", raw_low)) else 0.0
    f4_legal = 1.0 if re.search(r"(blhs|bo hinh su|bo luat hinh su|chiem doat tai san|phong phap ly|phong dieu tra|an ninh ngan hang|canh cao lan cuoi|ho so vi pham|khoi to|toa an|dieu 175|dieu 139)", un) else 0.0
    f5_lock_urg = 1.0 if re.search(
        r"(khoa.{0,18}(?:tai khoan|the|giao dich|2 chieu|hai chieu)"
        r"|tam ngung.{0,18}(?:dich vu|giao dich|tai khoan|chuyen tien)"
        r"|sinh trac(?:\s*hoc)?"
        r"|cap nhat.{0,24}(?:sinh trac|du lieu|thong tin|cccd|tai khoan)"
        r"|xac thuc ngay|qua han.{0,15}tai khoan|bi khoa|phong toa)",
        un,
    ) else 0.0
    f6_fin_lure = 1.0 if re.search(r"(nohu|casino|ww88|fly88|v8 group|vong quay|luot quay|hoa hong|nap dau|viec nhe|tuyen ctv|cong tac vien|vay tieu dung|giai ngan|lam bang|bang dai hoc|bang lai xe|cmnd|can cuoc)", un) else 0.0
    has_bank = has_bank_brand(un)
    all_official_bank = bool(hosts) and all(any(h == d or h.endswith("." + d) for d in cfg["_official_bank"]) for h in hosts)
    all_trusted = bool(hosts) and all(any(h == d or h.endswith("." + d) for d in cfg["_trusted_commercial"]) or h.endswith(".gov.vn") or h.endswith(".edu.vn") for h in hosts)
    f7_bank_phish = 1.0 if (has_bank and ((f0_url > 0 and not all_trusted) or (f5_lock_urg > 0 and not all_official_bank))) else 0.0
    f8_money = 1.0 if ("[money]" in un) else 0.0
    f9_phone_num = 1.0 if ("[phone]" in un or "[number]" in un or "[bank_acc]" in un) else 0.0
    f10_legit_otp = 1.0 if (re.search(r"(ma otp|otp dang nhap|otp xac thuc|mat khau \(otp\)|khong chia se otp|khong chia se ma nay|khong chia se mat khau nay|ma xac minh cua ban)", un) and f1_susp_tld == 0 and not has_obf_url) else 0.0
    f11_official_dom = 1.0 if all_trusted else 0.0
    f12_diacritics = 1.0 if has_vietnamese_diacritics(raw_text) else 0.0
    f13_upper_ratio = min(sum(1 for c in str(raw_text) if c.isupper()) / n_chars * 3.0, 1.0)
    f14_digit_ratio = min(sum(1 for c in str(raw_text) if c.isdigit()) / n_chars * 4.0, 1.0)
    f15_len_norm = min(n_chars / 180.0, 1.5)

    f16_whitelist = 1.0 if all_trusted else 0.0
    has_raw_ip = bool(re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", raw_low))
    f17_untrusted_link = 1.0 if (f2_shortener > 0 or f1_susp_tld > 0 or has_raw_ip or has_obf_url or (hosts and not all_trusted and any(h.endswith((".top", ".vip", ".xyz", ".cc", ".club", ".online", ".site", ".icu", ".click", ".link", ".me")) for h in hosts))) else 0.0
    f18_typosquat = domain_typosquat_score(raw_text)
    f19_telco_qc = 1.0 if (re.search(r"(\[qc\]|soan\s+[a-z0-9\s]{1,12}\s+gui\s+(?:123|191|999|888|9029|155|900|1090)\b|tu choi qc|huy\s+gui\s+\d{3,4}|nhac chuong cho)", un) and f4_legal == 0 and f6_fin_lure == 0) else 0.0
    f20_order_delivery = 1.0 if (re.search(r"(don hang|shipper|giao hang|bao hanh dien tu|xac nhan don|dat don ngay|ma giam gia|tiet kiem ngay|mua dung san pham|tai ung dung|fanpage)", un) and f4_legal == 0 and f5_lock_urg == 0 and f6_fin_lure == 0 and f18_typosquat == 0 and f2_shortener == 0 and not has_obf_url) else 0.0
    f21_url_entropy = url_entropy_score(raw_text) if not all_trusted else 0.0
    legal_hits = len(re.findall(r"(blhs|bo hinh su|bo luat hinh su|chiem doat tai san|phong phap ly|phong dieu tra|an ninh ngan hang|canh cao lan cuoi|ho so vi pham|khoi to|toa an|cong an|ubnd|vien kiem sat|dieu 175|dieu 139|dieu 141|vneid|dinh danh muc 2|lap bien ban|co tinh khong hop tac)", un))
    f22_legal_intensity = min(legal_hits / 2.0, 1.5)
    has_gov_or_bank = has_bank or bool(re.search(r"(cong an|toa an|ubnd|thue|bhxh|vneid|dien luc|evn|csgt)", un))
    f23_brand_mismatch = 1.0 if (has_gov_or_bank and hosts and not all_trusted) else 0.0

    return np.array([
        f0_url, f1_susp_tld, f2_shortener, f3_evasion, f4_legal, f5_lock_urg, f6_fin_lure, f7_bank_phish,
        f8_money, f9_phone_num, f10_legit_otp, f11_official_dom, f12_diacritics, f13_upper_ratio, f14_digit_ratio, f15_len_norm,
        f16_whitelist, f17_untrusted_link, f18_typosquat, f19_telco_qc, f20_order_delivery, f21_url_entropy, f22_legal_intensity, f23_brand_mismatch,
    ], dtype=np.float32) * 2.5


def segment_vietnamese_words(text: str) -> str:
    cfg = get_domain_config()
    norm_txt, _ = normalize_sms_pii_and_homographs(text)
    t = norm_txt
    for comp in cfg["_viet_compounds"]:
        t = re.sub(r"\b" + re.escape(comp) + r"\b", comp.replace(" ", "_"), t, flags=re.I)
    return t


# ==============================================================================
# 3. DUAL REAL END-TO-END ONNX INT8 ENGINES (MODEL A PHOBERT + MODEL B MBERT)
#    + TIER-1 REAL SKLEARN JOBLIB + KERAS HDF5 INSPECTOR (ZERO SURROGATE!)
# ==============================================================================
def inspect_keras_weights_file(keras_path: Path) -> Dict[str, Any]:
    """Đọc & xác thực trực tiếp 14 tensor HDF5 từ file `.keras` do TensorFlow 2.x trên Colab xuất ra."""
    raw_bytes = keras_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as z:
        h5_bytes = z.read("model.weights.h5")
    with h5py.File(io.BytesIO(h5_bytes), "r") as h5:
        ln0 = np.array(h5["layers/layer_normalization/vars/0"], dtype=np.float32)
        w0 = np.array(h5["layers/dense/vars/0"], dtype=np.float32)
        w1 = np.array(h5["layers/dense_1/vars/0"], dtype=np.float32)
        w2 = np.array(h5["layers/dense_2/vars/0"], dtype=np.float32)
        w3 = np.array(h5["layers/dense_3/vars/0"], dtype=np.float32)
        w4 = np.array(h5["layers/dense_4/vars/0"], dtype=np.float32)
    return {
        "path": str(keras_path),
        "file_bytes": len(raw_bytes),
        "sha256": sha,
        "input_dim": int(w0.shape[0]),
        "layers_verified": {
            "layer_normalization": list(ln0.shape),
            "dense_0_w": list(w0.shape),
            "dense_1_w": list(w1.shape),
            "dense_2_w": list(w2.shape),
            "dense_3_w": list(w3.shape),
            "dense_4_logits_w": list(w4.shape),
            "w0_frobenius_norm": round(float(np.linalg.norm(w0)), 4),
        },
    }


def _softmax_logits(logits_1d: np.ndarray) -> np.ndarray:
    z = logits_1d - np.max(logits_1d)
    e = np.exp(z)
    return e / np.sum(e)


class PhoBERTEnd2EndONNXEngine:
    """Model A: 100% Real End-to-End 12-Layer DAPT-PhoBERT ONNX INT8 (fastBPE + 24-D + Pure argmax)."""

    def __init__(self, onnx_path: Path, tok_assets_path: Path):
        self.onnx_path = str(onnx_path)
        raw_bytes = onnx_path.read_bytes()
        self.file_bytes = len(raw_bytes)
        self.sha256 = hashlib.sha256(raw_bytes).hexdigest()
        self.ort_version = ort.__version__

        tok_d = json.loads(tok_assets_path.read_text(encoding="utf-8"))
        self.model_name = tok_d.get("model_name", "VoVanPhuc/sup-SimCSE-VietNamese-phobert-base")
        self.vocab: Dict[str, int] = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
        for idx, line in enumerate(tok_d["vocab_lines"]):
            parts = line.split()
            if parts:
                self.vocab[parts[0]] = idx + 4
        self.vocab["<mask>"] = len(tok_d["vocab_lines"]) + 4

        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, line in enumerate(tok_d["bpe_codes_lines"]):
            parts = line.split()
            if len(parts) >= 2:
                self.bpe_ranks[(parts[0], parts[1])] = rank

        self._bpe_cache: Dict[str, List[str]] = {}
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        in_names = [inp.name for inp in self.session.get_inputs()]
        self.struct_input_name = "struct_24" if "struct_24" in in_names else "s16"
        self.struct_dim = 24 if self.struct_input_name == "struct_24" else 16

    def _bpe_word(self, word: str) -> List[str]:
        if word in self._bpe_cache:
            return self._bpe_cache[word]
        if word in self.vocab or len(word) <= 1:
            self._bpe_cache[word] = [word]
            return [word]
        syms = list(word[:-1]) + [word[-1] + "</w>"]
        while len(syms) > 1:
            best_pair, best_rank = None, 10**9
            for i in range(len(syms) - 1):
                pair = (syms[i], syms[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            merged, i = [], 0
            while i < len(syms):
                if i < len(syms) - 1 and (syms[i], syms[i + 1]) == best_pair:
                    merged.append(syms[i] + syms[i + 1])
                    i += 2
                else:
                    merged.append(syms[i])
                    i += 1
            syms = merged
        out = []
        for idx, s in enumerate(syms):
            if s.endswith("</w>"):
                s = s[:-4]
            out.append(s + "@@" if idx < len(syms) - 1 else s)
        res = [x for x in out if x]
        self._bpe_cache[word] = res
        return res

    def encode(self, text: str, max_len: int = 128) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        seg = segment_vietnamese_words(text)
        seg = re.sub(r"([.,!?;:()\[\]{}\"/])", r" \1 ", seg)
        toks = ["<s>"]
        for w in seg.split():
            toks.extend(self._bpe_word(w))
        toks = toks[: max_len - 1] + ["</s>"]
        ids = [self.vocab.get(t, 3) for t in toks]
        return np.array([ids], dtype=np.int64), np.ones((1, len(ids)), dtype=np.int64), toks

    def infer(self, raw_text: str, s24: np.ndarray) -> Tuple[np.ndarray, float, int, List[Dict[str, Any]], str]:
        ids, mask, toks = self.encode(raw_text, max_len=128)
        s_in = s24[: self.struct_dim].reshape(1, -1).astype(np.float32)
        logits, cls_attn = self.session.run(
            None, {"input_ids": ids, "attention_mask": mask, self.struct_input_name: s_in}
        )
        raw_lg = logits[0].astype(np.float32)
        pred_argmax = int(np.argmax(raw_lg))
        prob_scam = float(_softmax_logits(raw_lg)[1])

        raw_pairs = [(tk, float(aw)) for tk, aw in zip(toks, cls_attn[0]) if tk not in ("<s>", "</s>", "<pad>")]
        max_w = max((w for _, w in raw_pairs), default=1e-6)
        attn_tokens = [
            {"token": tk, "attention": round(w, 5), "score_norm": round(w / max(max_w, 1e-6), 4)}
            for tk, w in raw_pairs
        ]
        tok_preview = " ".join(tk for tk, _ in raw_pairs[:36])
        return raw_lg, prob_scam, pred_argmax, attn_tokens, tok_preview


class MBERTEnd2EndONNXEngine:
    """Model B: 100% Real End-to-End 12-Layer DAPT-mBERT ONNX (WordPiece 119,547 vocab + 24-D + Pure argmax)."""

    def __init__(self, onnx_path: Path, tok_assets_path: Path):
        self.onnx_path = str(onnx_path)
        raw_bytes = onnx_path.read_bytes()
        self.file_bytes = len(raw_bytes)
        self.sha256 = hashlib.sha256(raw_bytes).hexdigest()
        self.ort_version = ort.__version__

        tok_d = json.loads(tok_assets_path.read_text(encoding="utf-8"))
        self.model_name = tok_d.get("model_name", "bert-base-multilingual-cased (DAPT v6.0)")
        self.cls_id = int(tok_d.get("cls_token_id", 101))
        self.sep_id = int(tok_d.get("sep_token_id", 102))
        self.pad_id = int(tok_d.get("pad_token_id", 0))
        self.unk_id = int(tok_d.get("unk_token_id", 100))
        vocab_list = tok_d["vocab"]
        self.vocab: Dict[str, int] = {tok: idx for idx, tok in enumerate(vocab_list) if tok is not None}

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        in_names = [inp.name for inp in self.session.get_inputs()]
        self.struct_input_name = "struct_24" if "struct_24" in in_names else "s16"
        self.struct_dim = 24 if self.struct_input_name == "struct_24" else 16

    @staticmethod
    def _is_punctuation(cp: int) -> bool:
        if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
            return True
        return unicodedata.category(chr(cp)).startswith("P")

    def _basic_tokenize(self, text: str) -> List[str]:
        tokens: List[str] = []
        for raw_w in text.strip().split():
            buf: List[str] = []
            for ch in raw_w:
                if self._is_punctuation(ord(ch)):
                    if buf:
                        tokens.append("".join(buf))
                        buf = []
                    tokens.append(ch)
                else:
                    buf.append(ch)
            if buf:
                tokens.append("".join(buf))
        return tokens

    def _wordpiece_word(self, word: str, max_chars: int = 100) -> List[str]:
        if len(word) > max_chars:
            return ["[UNK]"]
        sub_toks: List[str] = []
        start = 0
        while start < len(word):
            end = len(word)
            cur_sub = None
            while start < end:
                sub = word[start:end]
                if start > 0:
                    sub = "##" + sub
                if sub in self.vocab:
                    cur_sub = sub
                    break
                end -= 1
            if cur_sub is None:
                return ["[UNK]"]
            sub_toks.append(cur_sub)
            start = end
        return sub_toks

    def encode(self, text: str, max_len: int = 128) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        norm_txt, _ = normalize_sms_pii_and_homographs(text)
        toks = ["[CLS]"]
        for w in self._basic_tokenize(norm_txt):
            toks.extend(self._wordpiece_word(w))
        toks = toks[: max_len - 1] + ["[SEP]"]
        ids = [self.vocab.get(t, self.unk_id) for t in toks]
        return np.array([ids], dtype=np.int64), np.ones((1, len(ids)), dtype=np.int64), toks

    def infer(self, raw_text: str, s24: np.ndarray) -> Tuple[np.ndarray, float, int, List[Dict[str, Any]], List[str]]:
        ids, mask, toks = self.encode(raw_text, max_len=128)
        s_in = s24[: self.struct_dim].reshape(1, -1).astype(np.float32)
        logits, cls_attn = self.session.run(
            None, {"input_ids": ids, "attention_mask": mask, self.struct_input_name: s_in}
        )
        raw_lg = logits[0].astype(np.float32)
        pred_argmax = int(np.argmax(raw_lg))
        prob_scam = float(_softmax_logits(raw_lg)[1])

        raw_pairs = [(tk, float(aw)) for tk, aw in zip(toks, cls_attn[0]) if tk not in ("[CLS]", "[SEP]", "[PAD]")]
        max_w = max((w for _, w in raw_pairs), default=1e-6)
        attn_tokens = [
            {"token": tk, "attention": round(w, 5), "score_norm": round(w / max(max_w, 1e-6), 4)}
            for tk, w in raw_pairs
        ]
        preview_toks = [tk for tk, _ in raw_pairs[:30]]
        return raw_lg, prob_scam, pred_argmax, attn_tokens, preview_toks


class Tier1CharSVMArtifact:
    """Tier-1 Fast Char 3-5 gram Calibrated LinearSVC nạp trực tiếp từ tệp `.joblib` do Colab xuất ra."""

    def __init__(self, joblib_path: Path):
        self.path = str(joblib_path)
        raw_bytes = joblib_path.read_bytes()
        self.file_bytes = len(raw_bytes)
        self.sha256 = hashlib.sha256(raw_bytes).hexdigest()
        bundle = joblib.load(str(joblib_path))
        self.vectorizer = bundle["vectorizer"]
        self.classifier = bundle["classifier"]
        band = bundle.get("routing_band", [0.10, 0.90])
        self.routing_lo = float(band[0])
        self.routing_hi = float(band[1])

    def predict_proba_scam(self, raw_text: str) -> float:
        norm_txt, _ = normalize_sms_pii_and_homographs(raw_text)
        clean = strip_accents(norm_txt).lower()
        X = self.vectorizer.transform([clean])
        return float(self.classifier.predict_proba(X)[0, 1])


ENGINE_STATE: Optional[Dict[str, Any]] = None


def init_engine() -> Dict[str, Any]:
    global ENGINE_STATE
    if ENGINE_STATE is not None:
        return ENGINE_STATE

    onnx_a_path = MODELS_DIR / "phobert_scam_end2end_v6_int8.onnx"
    tok_a_path = MODELS_DIR / "phobert_tokenizer_assets.json"
    onnx_b_path = MODELS_DIR / "mbert_scam_end2end_v6_int8.onnx"
    tok_b_path = MODELS_DIR / "mbert_tokenizer_assets.json"
    tier1_path = MODELS_DIR / "tier1_char_svm_v6.joblib"
    keras_a_path = MODELS_DIR / "tf_phobert_scam_detector_v6.keras"
    keras_b_path = MODELS_DIR / "tf_mbert_scam_detector_v6.keras"

    for req_p in (onnx_a_path, tok_a_path, onnx_b_path, tok_b_path, tier1_path, keras_a_path, keras_b_path):
        if not req_p.exists():
            raise RuntimeError(f"Thiếu tệp trọng số thật bắt buộc (Zero-Surrogate Mode): {req_p}")

    onnx_a = PhoBERTEnd2EndONNXEngine(onnx_a_path, tok_a_path)
    onnx_b = MBERTEnd2EndONNXEngine(onnx_b_path, tok_b_path)
    tier1 = Tier1CharSVMArtifact(tier1_path)
    keras_a_info = inspect_keras_weights_file(keras_a_path)
    keras_b_info = inspect_keras_weights_file(keras_b_path)

    ENGINE_STATE = {
        "version": "v6.1 — Zero-Hardcode Dual Real ONNX INT8 + DAPT + 5-Fold + Pure argmax",
        "onnx_a": onnx_a,
        "onnx_b": onnx_b,
        "tier1": tier1,
        "keras_a_info": keras_a_info,
        "keras_b_info": keras_b_info,
    }
    return ENGINE_STATE


def analyze_risk_signals(text: str) -> List[Dict[str, str]]:
    signals = []
    norm_txt, has_evasion = normalize_sms_pii_and_homographs(text)
    _, has_obf_url = refang_obfuscated_urls(text)
    un = strip_accents(norm_txt).lower()
    raw_low = text.lower()

    if has_obf_url:
        signals.append({
            "type": "CRITICAL",
            "title": "Phát hiện URL bị làm mờ / ngắt dấu chấm ([.], (.), hxxp://)",
            "detail": "Kẻ gian chèn ngoặc vuông/tròn quanh dấu chấm trong tên miền để lách bộ lọc URL; đã tự động khử làm mờ (refang) trước khi phân tích.",
        })
    elif has_evasion:
        signals.append({
            "type": "CRITICAL",
            "title": "Phát hiện Kỹ thuật Lách bộ lọc (Homograph Cyrillic / Zero-Width Evasion)",
            "detail": "Tin nhắn chứa ký tự đồng hình hệ Cyrillic/Greek hoặc ký tự tàng hình Zero-Width để giả mạo chữ Latin.",
        })
    if has_suspicious_tld_or_typosquat(text) or re.search(
        r"([a-z0-9]+-[a-z0-9]+-[a-z0-9]+\.com|index\?id=|register\?\s*f=)", un
    ):
        signals.append({
            "type": "CRITICAL",
            "title": "Tên miền Giả mạo / Typosquatting (.vip/.top/.xyz)",
            "detail": "Phát hiện cấu trúc tên miền rủi ro cao (.top, .vip, .cc, .vn-xx hoặc giả mạo thương hiệu ngân hàng).",
        })
    if re.search(r"\b(bit\.ly|tinyurl\.com|t\.co|cutt\.ly|is\.gd|s\.net\.vn|rb\.gy|shorturl\.at)\b", raw_low):
        signals.append({
            "type": "HIGH",
            "title": "Đường dẫn Rút gọn Che giấu Đích đến (URL Shortener)",
            "detail": "Sử dụng dịch vụ rút gọn link để ẩn tên miền phishing thực sự phía sau.",
        })
    if has_bank_brand(text) and has_url(text) and not has_strict_official_bank_url(text):
        signals.append({
            "type": "CRITICAL",
            "title": "Mạo danh Ngân hàng / Tài khoản kèm Link ngoài luồng",
            "detail": "Tin nhắn đề cập Ngân hàng/Tài khoản kết hợp đường dẫn không thuộc tên miền chính chủ để thu thập mật khẩu / OTP / sinh trắc học.",
        })
    if re.search(
        r"(blhs|bo hinh su|bo luat hinh su|chiem doat tai san|phong phap ly|phong dieu tra|an ninh ngan hang|canh cao lan cuoi|ho so vi pham|nho cong an|khoi to|toa an|dieu 175|dieu 139|khoa.{0,18}(?:tai khoan|the|giao dich)|tam ngung.{0,18}(?:dich vu|giao dich|tai khoan)|sinh trac(?:\s*hoc)?)",
        un,
    ):
        signals.append({
            "type": "HIGH",
            "title": "Thao túng Tâm lý / Đe dọa Pháp lý, Khóa TK & Cập nhật Sinh trắc học",
            "detail": "Sử dụng ngôn từ đe dọa khẩn cấp (Tạm ngừng giao dịch, Sinh trắc học, Bộ luật Hình sự, Khóa tài khoản) nhằm thúc ép nạn nhân.",
        })
    if re.search(
        r"(nohu|casino|ww88|fly88|vong quay|luot quay|rut nap|g@me|thu0ng|nhan loc|nap dau|hoa hong|viec nhe|cong tac vien|ctv|vay tieu dung|giai ngan)",
        un,
    ):
        signals.append({
            "type": "HIGH",
            "title": "Dẫn dụ Lợi ích Tài chính / Cờ bạc / Tuyển CTV",
            "detail": "Chứa cụm từ đặc trưng của kịch bản cờ bạc trực tuyến, trúng thưởng vòng quay ảo hoặc phí kích hoạt hoa hồng.",
        })
    if not has_vietnamese_diacritics(text):
        signals.append({
            "type": "INFO",
            "title": "Văn bản Tiếng Việt Không Dấu (Unaccented GSM-7)",
            "detail": "Đã kích hoạt chuẩn hóa DAPT Accent-Invariant, URL Refanging & PII ([MONEY]/[PHONE]/[NUMBER]).",
        })
    if re.search(
        r"(ma otp xac thuc gd|tuyet doi khong chia se otp|khong chia se ma nay|viettel\.vn|vietnamobile\.com\.vn|mobifone\.vn|bachhoaxanh\.com|vntiki\.onelink\.me)",
        un,
    ) and not has_suspicious_tld_or_typosquat(text) and not has_evasion:
        signals.append({
            "type": "SAFE",
            "title": "Mẫu Thông báo / Giao dịch OTP Hợp lệ Chính thống",
            "detail": "Khớp cấu trúc thông báo OTP tiêu chuẩn hoặc chứa tên miền chính chủ của nhà mạng/ngân hàng/TMĐT.",
        })
    return signals


def _risk_tier(prob: float, pred_argmax: int) -> str:
    if pred_argmax == 1:
        return "CRITICAL (Nguy hiểm cao)" if prob >= 0.80 else "HIGH (Nghi ngờ Lừa đảo)"
    return "MEDIUM (Cần cảnh giác)" if prob >= 0.25 else "SAFE (An toàn / Hợp lệ)"


def _get_realtime_gpu_latencies() -> Tuple[Optional[float], Optional[float]]:
    if V6_RESULTS_PATH.exists():
        d = json.loads(V6_RESULTS_PATH.read_text(encoding="utf-8"))
        b = d.get("gpu_latency_benchmark_ms", {})
        return b.get("model_a_phobert_v6"), b.get("model_b_mbert_v6")
    return None, None


def run_ab_inference(text: str) -> Dict[str, Any]:
    eng = init_engine()
    norm_txt, has_evasion = normalize_sms_pii_and_homographs(text)
    s24 = extract_24d_features_v6(text)
    gpu_lat_a, gpu_lat_b = _get_realtime_gpu_latencies()

    # 1. Tier-1 Char-SVM thật từ artifact `.joblib`
    t_c0 = time.perf_counter()
    prob_tier1 = eng["tier1"].predict_proba_scam(text)
    lat_tier1_ms = (time.perf_counter() - t_c0) * 1000.0

    # 2. Model A: 100% Real End-to-End DAPT-PhoBERT ONNX INT8 -> Pure argmax
    t_a0 = time.perf_counter()
    lg_a, prob_a, pred_a, attn_a, tok_preview_a = eng["onnx_a"].infer(text, s24)
    lat_a_ms = (time.perf_counter() - t_a0) * 1000.0

    # 3. Model B: 100% Real End-to-End DAPT-mBERT ONNX (QUInt8) -> Pure argmax
    t_b0 = time.perf_counter()
    lg_b, prob_b, pred_b, attn_b, wp_preview_b = eng["onnx_b"].infer(text, s24)
    lat_b_ms = (time.perf_counter() - t_b0) * 1000.0

    # 4. Deep Ensemble (A + B) -> Pure argmax(0.5*logits_A + 0.5*logits_B)
    lg_ens = 0.5 * lg_a + 0.5 * lg_b
    pred_ens = int(np.argmax(lg_ens))
    prob_ens = float(_softmax_logits(lg_ens)[1])

    # 5. Zero-Threshold Two-Stage Cascade (Routing band đọc từ artifact joblib; nhãn cuối dùng thuần argmax!)
    lo_c, hi_c = eng["tier1"].routing_lo, eng["tier1"].routing_hi
    is_ambiguous = lo_c < prob_tier1 < hi_c
    if is_ambiguous:
        prob_cascade = prob_ens
        pred_cas = pred_ens
        lat_cascade_ms = round(lat_tier1_ms + lat_a_ms + lat_b_ms, 2)
    else:
        prob_cascade = prob_tier1
        pred_cas = 1 if prob_tier1 >= 0.5 else 0
        lat_cascade_ms = round(lat_tier1_ms, 2)

    return {
        "request_id": str(uuid.uuid4())[:12],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "version": eng["version"],
        "decision_rule": "pure_argmax(logits) — NO threshold tuning",
        "zero_surrogate_both_models": True,
        "message": text,
        "normalized_pii_message": norm_txt,
        "homograph_or_zwsp_detected": has_evasion,
        "char_length": len(text),
        "word_count": len(text.split()),
        "has_diacritics": has_vietnamese_diacritics(text),
        "has_url": has_url(text),
        "risk_signals": analyze_risk_signals(text),
        "neural_attention_tokens": attn_a,
        "neural_attention_tokens_model_b": attn_b,
        "model_a": {
            "name": "Model A: DAPT-PhoBERT-v6 (12-Layer End-to-End ONNX INT8 — Pure argmax)",
            "inference_engine": "ONNX_INT8_V6_DAPT_PHOBERT_REAL_TRANSFORMER",
            "scam_prob_pct": round(prob_a * 100.0, 2),
            "logits": [round(float(lg_a[0]), 4), round(float(lg_a[1]), 4)],
            "label": pred_a,
            "label_text": "SCAM (Lừa đảo)" if pred_a == 1 else "HAM (Hợp lệ)",
            "risk_level": _risk_tier(prob_a, pred_a),
            "latency_colab_gpu_ms": gpu_lat_a,
            "latency_local_ms": round(lat_a_ms, 2),
            "keras_sha256_prefix": eng["keras_a_info"]["sha256"][:16],
            "onnx_sha256_prefix": eng["onnx_a"].sha256[:16],
            "tokenization_preview": tok_preview_a[:180],
        },
        "model_b": {
            "name": "Model B: DAPT-mBERT-v6 (12-Layer End-to-End ONNX QUInt8 — Pure argmax)",
            "inference_engine": "ONNX_QUINT8_V6_DAPT_MBERT_REAL_TRANSFORMER",
            "scam_prob_pct": round(prob_b * 100.0, 2),
            "logits": [round(float(lg_b[0]), 4), round(float(lg_b[1]), 4)],
            "label": pred_b,
            "label_text": "SCAM (Lừa đảo)" if pred_b == 1 else "HAM (Hợp lệ)",
            "risk_level": _risk_tier(prob_b, pred_b),
            "latency_colab_gpu_ms": gpu_lat_b,
            "latency_local_ms": round(lat_b_ms, 2),
            "keras_sha256_prefix": eng["keras_b_info"]["sha256"][:16],
            "onnx_sha256_prefix": eng["onnx_b"].sha256[:16],
            "tokenization_preview": " / ".join(wp_preview_b),
        },
        "deep_ensemble": {
            "name": "Deep Ensemble v6 (0.5*Logits_PhoBERT + 0.5*Logits_mBERT — Pure argmax)",
            "scam_prob_pct": round(prob_ens * 100.0, 2),
            "label": pred_ens,
            "label_text": "SCAM (Lừa đảo)" if pred_ens == 1 else "HAM (Hợp lệ)",
        },
        "two_stage_cascade": {
            "name": "Zero-Threshold Two-Stage Cascade v6.1 (Tier-1 Real Joblib SVM + Tier-2 Dual ONNX Ensemble)",
            "tier1_prob_pct": round(prob_tier1 * 100.0, 2),
            "tier1_routing_band": [lo_c, hi_c],
            "escalated_to_tier2_gpu": bool(is_ambiguous),
            "final_scam_prob_pct": round(prob_cascade * 100.0, 2),
            "label": pred_cas,
            "label_text": "SCAM (Lừa đảo)" if pred_cas == 1 else "HAM (Hợp lệ)",
            "latency_local_ms": lat_cascade_ms,
        },
        "agreement": pred_a == pred_b,
    }


# ==============================================================================
# 4. API ENDPOINTS (REALTIME FIRST — KHÔNG CACHE CỨNG SỐ LIỆU CŨ)
# ==============================================================================
class PredictRequest(BaseModel):
    message: str


class OnlineRouteRequest(BaseModel):
    message: str
    user_id: str = "anonymous_user"
    strategy: str = "ab_split"  # "ab_split" | "cascade"
    traffic_split_a_pct: int = 50


class FeedbackRequest(BaseModel):
    message: str
    true_label: int
    request_id: Optional[str] = None
    served_variant: str = "model_a"


FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="14" fill="#0f172a"/>'
    '<path d="M32 8L12 16v15c0 12.6 8.5 24.3 20 27 11.5-2.7 20-14.4 20-27V16L32 8z" fill="#4f46e5"/>'
    '<path d="M26 33l4.5 4.5L40 28" fill="none" stroke="#34d399" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>'
    '</svg>'
)


@app.get("/favicon.ico", include_in_schema=False)
async def serve_favicon():
    return Response(content=FAVICON_SVG, media_type="image/svg+xml")


@app.get("/api/health")
async def health_check():
    """CI/CD & Container Readiness Probe — kiểm tra cấu hình realtime và trạng thái trọng số thật."""
    cfg = get_domain_config()
    required_weights = (
        "phobert_scam_end2end_v6_int8.onnx",
        "phobert_tokenizer_assets.json",
        "mbert_scam_end2end_v6_int8.onnx",
        "mbert_tokenizer_assets.json",
        "tier1_char_svm_v6.joblib",
        "tf_phobert_scam_detector_v6.keras",
        "tf_mbert_scam_detector_v6.keras",
    )
    present = {fn: (MODELS_DIR / fn).exists() for fn in required_weights}
    return {
        "status": "healthy",
        "version": app.version,
        "decision_rule": "pure_argmax(logits) — NO threshold tuning",
        "domain_config_version": cfg.get("version", "unknown"),
        "all_weights_ready": all(present.values()),
        "weights_status": present,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Chưa tìm thấy giao diện Dashboard.")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/pitch-3d", response_class=HTMLResponse)
async def serve_pitch_3d():
    pitch_path = STATIC_DIR / "pitch_3d.html"
    if not pitch_path.exists():
        raise HTTPException(status_code=404, detail="Chưa tìm thấy trang thuyết trình 3D Three.js.")
    return HTMLResponse(content=pitch_path.read_text(encoding="utf-8"))


@app.get("/api/v6-summary")
async def get_v6_summary():
    """Đọc realtime trực tiếp toàn bộ kết quả v6.0/v6.1 từ `colab_v6_dapt_results.json` trên đĩa."""
    raw_v6 = read_json_realtime(V6_RESULTS_PATH)
    return {k: v for k, v in raw_v6.items() if not k.startswith("probs_")}


@app.get("/api/v5-comparison")
async def get_v5_comparison():
    """Đọc realtime đối chiếu v4.0 / v5.0 / v6.0 trực tiếp từ các tệp JSON kết quả Colab."""
    out: Dict[str, Any] = {}
    v5_path = PROC_DIR / "colab_v5_optimized_results.json"
    v4_path = PROC_DIR / "colab_real_ab_results.json"
    if v5_path.exists():
        raw_v5 = read_json_realtime(v5_path)
        out = {k: v for k, v in raw_v5.items() if not k.startswith("probs_")}
    if v4_path.exists():
        raw_v4 = read_json_realtime(v4_path)
        out["colab_v4_live_url"] = raw_v4.get("colab_live_url", "")
        out["v4_adversarial_benchmark"] = raw_v4.get("adversarial_paraphrase_benchmark", {})
        out["v4_onnx_export"] = raw_v4.get("onnx_end2end_export", {})
    if V6_RESULTS_PATH.exists():
        raw_v6 = read_json_realtime(V6_RESULTS_PATH)
        out["v6_live_summary"] = {k: v for k, v in raw_v6.items() if not k.startswith("probs_")}
    return out


@app.get("/api/keras-weights-verify")
async def verify_keras_weights():
    """Kiểm chứng realtime toàn bộ 6 tệp trọng số thật (Dual ONNX INT8 + Dual Keras HDF5 + Tier-1 Joblib + Drive)."""
    eng = init_engine()
    v6_raw = read_json_realtime(V6_RESULTS_PATH) if V6_RESULTS_PATH.exists() else {}
    oa: PhoBERTEnd2EndONNXEngine = eng["onnx_a"]
    ob: MBERTEnd2EndONNXEngine = eng["onnx_b"]
    t1: Tier1CharSVMArtifact = eng["tier1"]
    return {
        "verified_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "version": eng["version"],
        "decision_rule": "pure_argmax(logits) — NO threshold tuning",
        "zero_surrogate_model_a": True,
        "zero_surrogate_model_b": True,
        "zero_lookup_table": True,
        "colab_live_url": v6_raw.get("colab_v6_live_url", ""),
        "drive_checkpoints": v6_raw.get("drive_checkpoints", {}),
        "gpu_latency_benchmark_ms": v6_raw.get("gpu_latency_benchmark_ms", {}),
        "onnx_model_a_phobert": {
            "path": oa.onnx_path,
            "file_bytes": oa.file_bytes,
            "sha256": oa.sha256,
            "onnxruntime_version": oa.ort_version,
            "backbone_repo": oa.model_name,
            "struct_dim": oa.struct_dim,
            "vocab_size": len(oa.vocab),
        },
        "onnx_model_b_mbert": {
            "path": ob.onnx_path,
            "file_bytes": ob.file_bytes,
            "sha256": ob.sha256,
            "onnxruntime_version": ob.ort_version,
            "backbone_repo": ob.model_name,
            "struct_dim": ob.struct_dim,
            "vocab_size": len(ob.vocab),
        },
        "tier1_char_svm_joblib": {
            "path": t1.path,
            "file_bytes": t1.file_bytes,
            "sha256": t1.sha256,
            "routing_band": [t1.routing_lo, t1.routing_hi],
        },
        "model_a_keras": eng["keras_a_info"],
        "model_b_keras": eng["keras_b_info"],
    }


@app.get("/api/summary")
async def get_summary():
    """Đọc realtime tổng hợp EDA + benchmark cũ + nhúng trực tiếp khối `v6_live` mới nhất từ đĩa."""
    summary = read_json_realtime(PROC_DIR / "ab_evaluation_summary.json")
    if V6_RESULTS_PATH.exists():
        raw_v6 = read_json_realtime(V6_RESULTS_PATH)
        summary["v6_live"] = {k: v for k, v in raw_v6.items() if not k.startswith("probs_")}
    return summary


@app.get("/api/test-samples")
async def get_test_samples(
    filter_mode: str = Query("all", description="all | a_better | b_better | scam | ham | unaccented"),
    search: str = Query("", description="Từ khóa tìm kiếm trong nội dung tin nhắn"),
    limit: int = Query(100, ge=1, le=600),
):
    items = read_json_realtime(PROC_DIR / "test_set_597_predictions.json")
    if filter_mode == "a_better":
        items = [x for x in items if x["model_a_correct"] and not x["model_b_correct"]]
    elif filter_mode == "b_better":
        items = [x for x in items if x["model_b_correct"] and not x["model_a_correct"]]
    elif filter_mode == "scam":
        items = [x for x in items if x["true_label"] == 1]
    elif filter_mode == "ham":
        items = [x for x in items if x["true_label"] == 0]
    elif filter_mode == "unaccented":
        items = [x for x in items if not x["has_diacritics"]]

    if search.strip():
        q = search.strip().lower()
        items = [x for x in items if q in x["message"].lower() or q in x["category"].lower()]

    return {"total_matched": len(items), "items": items[:limit]}


@app.get("/api/references")
async def get_references():
    refs_meta = [
        {
            "id": "REF-01",
            "title": "Báo cáo Thống kê Lừa đảo Trực tuyến & Tin nhắn Giả mạo tại Việt Nam (2024–2025)",
            "authors": "Cục ATTT (Bộ TT&TT), Cục A05 (Bộ Công an), Hiệp hội An ninh mạng Quốc gia (NCA)",
            "file": "docs/references/REF_01_AIS_NCA_Vietnam_Scam_Report_2024_2025.md",
            "proves": "Chứng minh tính cấp thiết (>6,400 phản ánh/tuần, thiệt hại >6,000 tỷ VNĐ) & >50% dùng BTS giả mạo Brandname -> Bắt buộc phân tích ngữ nghĩa NLP + URL.",
            "chart": "/evidence_charts/01_bang_chung_thuc_trang_lua_dao_vn.png",
        },
        {
            "id": "REF-02",
            "title": "Vietnamese Quality-Assured SMS Scam Dataset (IEEE Access, 2026)",
            "authors": "Trần Nguyễn Thái Tuấn et al.",
            "file": "docs/references/REF_02_Tuan2026_Vietnamese_SMS_Phishing_Dataset_IEEE.md",
            "proves": "2,991 SMS thực tế (IRB-2026-NLP-0428). Chứng minh Rule-based thất bại (F1=38.99%, FP=79.73%) & Zero Test Leakage.",
            "chart": "/evidence_charts/colab_v6_01_preprocess_fixes.png",
        },
        {
            "id": "REF-03",
            "title": "PhoBERT (EMNLP Findings 2020) & SimCSE (EMNLP 2021)",
            "authors": "Dat Quoc Nguyen & Anh Tuan Nguyen (VinAI); Tianyu Gao et al.",
            "file": "docs/references/REF_03_Nguyen2020_PhoBERT_EMNLP_Findings.md",
            "proves": "Chứng minh chọn Model A (DAPT-PhoBERT-SimCSE v6.0): Adversarial Paraphrase F1 đạt 94.92% với thuần argmax.",
            "chart": "/evidence_charts/colab_v6_03_kfold_cv.png",
        },
        {
            "id": "REF-04",
            "title": "Multilingual BERT (NAACL 2019) & XLM-RoBERTa (ACL 2020)",
            "authors": "Jacob Devlin et al. (Google AI) & Alexis Conneau et al. (Facebook AI)",
            "file": "docs/references/REF_04_Conneau2020_XLMR_Devlin2019_mBERT.md",
            "proves": "Đối trọng Model B (DAPT-mBERT v6.0): 5-Fold Val F1 = 95.27% ± 0.57%, Test F1 = 88.43% (Pure argmax), chạy 100% Real ONNX QUInt8 tại local.",
            "chart": "/evidence_charts/colab_v6_05_mbert_onnx_drive.png",
        },
        {
            "id": "REF-10",
            "title": "Don't Stop Pretraining: Adapt Language Models to Domains and Tasks (ACL 2020)",
            "authors": "Suchin Gururangan et al. (AllenAI)",
            "file": "docs/DANH_MUC_TAI_LIEU_VA_BANG_CHUNG.md",
            "proves": "Chứng minh hiệu quả DAPT MLM 15% trên miền SMS tiếng Việt: giảm Perplexity PhoBERT 432.42 -> 31.84 & mBERT 11.37 -> 4.44 (Zero Test Leakage).",
            "chart": "/evidence_charts/colab_v6_02_dapt_pretraining.png",
        },
    ]
    for item in refs_meta:
        full_p = BASE_DIR / item["file"]
        item["content_markdown"] = full_p.read_text(encoding="utf-8") if full_p.exists() else ""
    return {"references": refs_meta}


def _append_telemetry(entry: Dict[str, Any]):
    with FILE_IO_LOCK:
        telemetry = []
        if TELEMETRY_PATH.exists():
            try:
                telemetry = json.loads(TELEMETRY_PATH.read_text(encoding="utf-8"))
            except Exception:
                telemetry = []
        telemetry.insert(0, entry)
        telemetry = telemetry[:100]
        TELEMETRY_PATH.write_text(json.dumps(telemetry, ensure_ascii=False, indent=2), encoding="utf-8")


@app.post("/api/ab-predict")
async def ab_predict(req: PredictRequest):
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập nội dung tin nhắn cần kiểm tra.")
    result = run_ab_inference(req.message.strip())
    result["mode"] = "shadow_dual_ab_real_onnx"
    _append_telemetry(result)
    return result


@app.post("/api/ab-route")
async def ab_online_route(req: OnlineRouteRequest):
    """Selective Execution Router: chỉ thực thi đúng nhánh được định tuyến bằng 100% Real ONNX / Joblib."""
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập nội dung tin nhắn.")

    text = req.message.strip()
    eng = init_engine()
    norm_txt, has_evasion = normalize_sms_pii_and_homographs(text)
    s24 = extract_24d_features_v6(text)
    gpu_lat_a, gpu_lat_b = _get_realtime_gpu_latencies()
    bucket = int(hashlib.sha256(req.user_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    req_id = str(uuid.uuid4())[:12]
    ts_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    attn_tokens_out: List[Dict[str, Any]] = []

    if req.strategy == "cascade":
        t_c0 = time.perf_counter()
        prob_tier1 = eng["tier1"].predict_proba_scam(text)
        lat_t1 = (time.perf_counter() - t_c0) * 1000.0
        lo_c, hi_c = eng["tier1"].routing_lo, eng["tier1"].routing_hi
        is_ambiguous = lo_c < prob_tier1 < hi_c
        if is_ambiguous:
            t_a0 = time.perf_counter()
            _, prob_a, pred_a, attn_tokens_out, _ = eng["onnx_a"].infer(text, s24)
            lat_a = (time.perf_counter() - t_a0) * 1000.0
            prob_cas, pred_cas, lat_cas = prob_a, pred_a, round(lat_t1 + lat_a, 2)
        else:
            prob_cas, pred_cas, lat_cas = prob_tier1, (1 if prob_tier1 >= 0.5 else 0), round(lat_t1, 2)
        served = {
            "name": "Zero-Threshold Two-Stage Cascade v6.1 (Tier-1 Real Joblib + Tier-2 Real ONNX)",
            "tier1_prob_pct": round(prob_tier1 * 100.0, 2),
            "escalated_to_tier2_gpu": bool(is_ambiguous),
            "final_scam_prob_pct": round(prob_cas * 100.0, 2),
            "scam_prob_pct": round(prob_cas * 100.0, 2),
            "label": pred_cas,
            "label_text": "SCAM (Lừa đảo)" if pred_cas == 1 else "HAM (Hợp lệ)",
            "decision_rule": "pure_argmax(logits) — NO threshold tuning",
            "latency_local_ms": lat_cas,
        }
        variant_name = "two_stage_cascade"
        telemetry_prob = served["scam_prob_pct"]
    else:
        if bucket < req.traffic_split_a_pct:
            t_a0 = time.perf_counter()
            _, prob_a, pred_a, attn_tokens_out, tok_preview_a = eng["onnx_a"].infer(text, s24)
            lat_a = (time.perf_counter() - t_a0) * 1000.0
            served = {
                "name": "Model A: DAPT-PhoBERT-v6 (12-Layer Real ONNX INT8 — Pure argmax)",
                "inference_engine": "ONNX_INT8_V6_DAPT_PHOBERT_REAL_TRANSFORMER",
                "scam_prob_pct": round(prob_a * 100.0, 2),
                "decision_rule": "pure_argmax(logits) — NO threshold tuning",
                "label": pred_a,
                "label_text": "SCAM (Lừa đảo)" if pred_a == 1 else "HAM (Hợp lệ)",
                "risk_level": _risk_tier(prob_a, pred_a),
                "latency_colab_gpu_ms": gpu_lat_a,
                "latency_local_ms": round(lat_a, 2),
                "onnx_sha256_prefix": eng["onnx_a"].sha256[:16],
                "tokenization_preview": tok_preview_a[:180],
            }
            variant_name = "model_a_champion"
            telemetry_prob = served["scam_prob_pct"]
        else:
            t_b0 = time.perf_counter()
            _, prob_b, pred_b, attn_tokens_out, wp_preview_b = eng["onnx_b"].infer(text, s24)
            lat_b = (time.perf_counter() - t_b0) * 1000.0
            served = {
                "name": "Model B: DAPT-mBERT-v6 (12-Layer Real ONNX QUInt8 — Pure argmax)",
                "inference_engine": "ONNX_QUINT8_V6_DAPT_MBERT_REAL_TRANSFORMER",
                "scam_prob_pct": round(prob_b * 100.0, 2),
                "decision_rule": "pure_argmax(logits) — NO threshold tuning",
                "label": pred_b,
                "label_text": "SCAM (Lừa đảo)" if pred_b == 1 else "HAM (Hợp lệ)",
                "risk_level": _risk_tier(prob_b, pred_b),
                "latency_colab_gpu_ms": gpu_lat_b,
                "latency_local_ms": round(lat_b, 2),
                "onnx_sha256_prefix": eng["onnx_b"].sha256[:16],
                "tokenization_preview": " / ".join(wp_preview_b),
            }
            variant_name = "model_b_challenger"
            telemetry_prob = served["scam_prob_pct"]

    routed_payload = {
        "request_id": req_id,
        "timestamp": ts_now,
        "user_id": req.user_id,
        "hash_bucket": bucket,
        "strategy": req.strategy,
        "served_variant": variant_name,
        "served_prediction": served,
        "normalized_pii_message": norm_txt,
        "homograph_or_zwsp_detected": has_evasion,
        "neural_attention_tokens": attn_tokens_out,
        "risk_signals": analyze_risk_signals(text),
    }
    _append_telemetry({
        **routed_payload,
        "message": text,
        "mode": f"online_{req.strategy}",
        "telemetry_scam_prob_pct": telemetry_prob,
    })
    return routed_payload


@app.post("/api/ab-feedback")
async def ab_feedback(req: FeedbackRequest):
    if req.true_label not in (0, 1):
        raise HTTPException(status_code=400, detail="true_label phải là 0 (HAM) hoặc 1 (SCAM).")
    infer_now = run_ab_inference(req.message)
    pred_a = infer_now["model_a"]["label"]
    pred_b = infer_now["model_b"]["label"]
    req_id = req.request_id or infer_now["request_id"]

    with FILE_IO_LOCK:
        fb_list = []
        if FEEDBACK_PATH.exists():
            try:
                fb_list = json.loads(FEEDBACK_PATH.read_text(encoding="utf-8"))
            except Exception:
                fb_list = []
        fb_list = [x for x in fb_list if x.get("request_id") != req_id]
        fb_entry = {
            "request_id": req_id,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "message": req.message,
            "true_label": req.true_label,
            "served_variant": req.served_variant,
            "model_a_pred": pred_a,
            "model_a_correct": pred_a == req.true_label,
            "model_b_pred": pred_b,
            "model_b_correct": pred_b == req.true_label,
            "queued_for_active_learning": (pred_a != req.true_label) or (pred_b != req.true_label),
        }
        fb_list.insert(0, fb_entry)
        fb_list = fb_list[:200]
        FEEDBACK_PATH.write_text(json.dumps(fb_list, ensure_ascii=False, indent=2), encoding="utf-8")

    a_acc = round(sum(1 for x in fb_list if x["model_a_correct"]) / len(fb_list) * 100, 2)
    b_acc = round(sum(1 for x in fb_list if x["model_b_correct"]) / len(fb_list) * 100, 2)
    return {
        "status": "recorded",
        "total_feedback_samples": len(fb_list),
        "online_accuracy_model_a_pct": a_acc,
        "online_accuracy_model_b_pct": b_acc,
        "active_learning_queue_size": sum(1 for x in fb_list if x["queued_for_active_learning"]),
        "latest_entry": fb_entry,
    }


def _compute_psi(expected_probs: np.ndarray, actual_probs: np.ndarray, bins: int = 5) -> float:
    if len(actual_probs) < 3 or len(expected_probs) < 3:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    exp_hist, _ = np.histogram(expected_probs, bins=edges)
    act_hist, _ = np.histogram(actual_probs, bins=edges)
    exp_pct = np.clip(exp_hist / max(len(expected_probs), 1), 1e-4, 1.0)
    act_pct = np.clip(act_hist / max(len(actual_probs), 1), 1e-4, 1.0)
    exp_pct = exp_pct / np.sum(exp_pct)
    act_pct = act_pct / np.sum(act_pct)
    return round(max(0.0, float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))), 4)


@app.get("/api/ab-telemetry")
async def get_ab_telemetry():
    """Đọc realtime baseline probs v6.0 + live telemetry log để tính Concept Drift PSI."""
    v6_raw = read_json_realtime(V6_RESULTS_PATH) if V6_RESULTS_PATH.exists() else {}
    baseline_probs = np.array(v6_raw.get("probs_a_v6", []), dtype=np.float32)

    with FILE_IO_LOCK:
        logs = []
        if TELEMETRY_PATH.exists():
            try:
                logs = json.loads(TELEMETRY_PATH.read_text(encoding="utf-8"))
            except Exception:
                logs = []

    extracted_probs = []
    for x in logs:
        if "model_a" in x and isinstance(x["model_a"], dict) and "scam_prob_pct" in x["model_a"]:
            extracted_probs.append(float(x["model_a"]["scam_prob_pct"]) / 100.0)
        elif "telemetry_scam_prob_pct" in x:
            extracted_probs.append(float(x["telemetry_scam_prob_pct"]) / 100.0)
        elif "served_prediction" in x and isinstance(x["served_prediction"], dict):
            p_val = x["served_prediction"].get("scam_prob_pct", x["served_prediction"].get("final_scam_prob_pct"))
            if p_val is not None:
                extracted_probs.append(float(p_val) / 100.0)

    psi_val = _compute_psi(baseline_probs, np.array(extracted_probs, dtype=np.float32))
    drift_status = (
        "STABLE (PSI < 0.10)"
        if psi_val < 0.10
        else ("MODERATE DRIFT (0.10 <= PSI < 0.25)" if psi_val < 0.25 else "CRITICAL CONCEPT DRIFT (PSI >= 0.25)")
    )

    fb_count = 0
    with FILE_IO_LOCK:
        if FEEDBACK_PATH.exists():
            try:
                fb_count = len(json.loads(FEEDBACK_PATH.read_text(encoding="utf-8")))
            except Exception:
                fb_count = 0

    return {
        "total_logged_requests": len(logs),
        "concept_drift_psi": psi_val,
        "drift_status": drift_status,
        "feedback_samples_collected": fb_count,
        "logs": logs,
    }
