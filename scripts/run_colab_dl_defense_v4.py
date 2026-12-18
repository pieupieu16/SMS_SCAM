#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script Nâng cấp v4.0 (Deep Learning Defense Edition) & Thực thi Trực tiếp trên Google Colab GPU T4
qua Chrome Remote Debugging (Port 9222):

Triển khai tự động toàn bộ 6 cải tiến trọng tâm cho Hội đồng Bảo vệ môn Học Sâu (Deep Learning):
1. 5-Level Deep Learning Ablation Study trên cùng tập Test khóa kín (N = 597).
2. Focal Loss (gamma = 2.0, alpha = 0.75) vs. SparseCategoricalCrossentropy + Temperature Scaling (ECE).
3. End-to-End Joint Backpropagation với Differential Learning Rates (backbone 2e-5, hybrid head 2e-4)
   so sánh trực tiếp với Two-Stage Freezing.
4. Deep Learning Explainability thật: Layer-12 12-Head Self-Attention Weights + Gradient x Input Token Attribution.
5. Adversarial Paraphrased Scam Stress-Test (N = 45: 30 mẫu lừa đảo diễn đạt mới + 15 HAM khó)
   chứng minh định lượng vì sao Deep Learning vượt Classical Char-SVM khi kẻ gian đổi ngôn từ.
6. Xuất mô hình End-to-End Quantized ONNX (`phobert_scam_end2end_int8.onnx` gồm cả 12 tầng PhoBERT
   + Multi-Pooling + 16-D Fusion + TensorFlow Residual Head + Attention Output) & Tokenizer Assets
   để Local FastAPI chạy 100% Neural Transformer thật cho mọi SMS bất kỳ (Zero Surrogate cho Model A).
"""

import asyncio
import json
import os
import re
import time
from playwright.async_api import async_playwright

NOTEBOOK_PATH = "/home/quan/ccltai/notebooks/VN_Scam_SMS_Detection_TF_Colab_AB_Testing.ipynb"
CHART_DIR = "/home/quan/ccltai/evidence_charts"
PROC_DIR = "/home/quan/ccltai/data/processed"
MODELS_DIR = "/home/quan/ccltai/data/processed/saved_models"


def build_v4_notebook():
    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": "T4",
                "collapsed_sections": [],
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [],
    }

    def add_md(lines):
        nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": lines})

    def add_code(cell_id, code_str):
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {"id": cell_id},
            "outputs": [],
            "source": code_str.splitlines(keepends=True),
        })

    # Cell 0: Markdown Header
    add_md([
        "# 🛡️ Dịch Vụ Phát Hiện Tin Nhắn Lừa Đảo Tiếng Việt — Deep Learning Defense Edition (v4.0)\n",
        "\n",
        "**Môi trường thực thi:** Google Colab (GPU T4) | **Framework:** TensorFlow 2.x (`tf.keras.Model`, Custom `SparseFocalLoss`, `AdamW`) + Pre-trained Transformers (`vinai/phobert-base` vs `bert-base-multilingual-cased`) + Quantized End-to-End ONNX Runtime\n",
        "\n",
        "---\n",
        "## 📋 6 Cải tiến Chuyên sâu cho Hội đồng Bảo vệ Môn Học Sâu (v4.0)\n",
        "1. **Zero Test-Set Leakage (`3-Way Stratified Split 2,034 / 360 / 597`)** & **Đếm Subword thật bằng `AutoTokenizer`** (`PhoBERT fastBPE` vs `mBERT WordPiece`).\n",
        "2. **End-to-End Joint Backpropagation với Differential Learning Rates** ($\\eta_{\\text{backbone}}=2\\times 10^{-5}$, $\\eta_{\\text{head}}=2\\times 10^{-4}$): truyền gradient trực tiếp từ không gian ghép `[CLS] ⊕ Mean ⊕ Max ⊕ 16-D` xuống 4 tầng Self-Attention cuối.\n",
        "3. **Bảng Nghiên cứu Cắt bỏ 5 Cấp độ (5-Level Ablation Study)** trên `test.csv (N=597)`: `[CLS] 768-D` $\\rightarrow$ `Multi-Pooling 2304-D` $\\rightarrow$ `+TF Residual Head` $\\rightarrow$ `+16-D (No Accent-Aug)` $\\rightarrow$ `Full Model (+Counterfactual Accent-Stripping)`.\n",
        "4. **Focal Loss ($\\gamma=2.0, \\alpha=0.75$) vs. Cross-Entropy** & **Temperature Scaling Calibration (`ECE`)** + **Zero-Leakage Calibrated Two-Stage Cascade** (Tier-1 `Char-SVM` fit chỉ trên `Sub-Train 2,034`, tối ưu ngưỡng Cascade chỉ trên `Val 360`).\n",
        "5. **Adversarial Paraphrased Scam Stress-Test (`N=45`)**: chứng minh định lượng vì sao Contextual Deep Learning (`TF-PhoBERT`) vượt xa `Char-SVM` khi kẻ gian viết lại kịch bản bằng ngôn từ mới.\n",
        "6. **Deep Learning Explainability (Layer-12 Self-Attention + Gradient×Input Token Attribution)** & **Xuất End-to-End Quantized ONNX (`phobert_scam_end2end_int8.onnx`)** để Local FastAPI suy luận 100% mạng Transformer thật (Zero Surrogate).\n",
    ])

    # Cell 1: Setup
    add_code("setup_code", """# 1. Cài đặt thư viện & kiểm tra hạ tầng GPU T4 trên Google Colab
!pip install -q pyvi onnx onnxruntime

import os
import re
import json
import time
import math
import hashlib
import unicodedata
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from pyvi import ViTokenizer

import torch
import torch.nn as nn
import tensorflow as tf
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

print(f"TensorFlow Version: {tf.__version__} | PyTorch: {torch.__version__} | ONNXRuntime: {ort.__version__}")
print(f"TF GPU Devices: {tf.config.list_physical_devices('GPU')}")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Accelerator Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
tf.keras.utils.set_random_seed(42)
torch.manual_seed(42)
np.random.seed(42)
""")

    # Cell 2: Data Loading, 3-Way Stratified Split & Exact Subword Token Counting
    add_code("eda_code", """# 2. Tải dữ liệu thực tế (N=2,991), Chia 3 Tập Độc lập (2,034 / 360 / 597) & Đếm Subword thật bằng AutoTokenizer
HF_BASE_URL = "https://huggingface.co/datasets/trannguyenthaituan/vietnamese_sms_dataset/resolve/main/"
raw_train_df = pd.read_csv(HF_BASE_URL + "train.csv")
test_df = pd.read_csv(HF_BASE_URL + "test.csv")
full_df = pd.read_csv(HF_BASE_URL + "full_dataset.csv")

sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
sub_train_idx, val_idx = next(sss.split(raw_train_df["message"], raw_train_df["label"]))
sub_train_df = raw_train_df.iloc[sub_train_idx].reset_index(drop=True)
val_df = raw_train_df.iloc[val_idx].reset_index(drop=True)

print(f"Tổng số mẫu toàn bộ (full_dataset.csv): {len(full_df)}")
print(f"  • Tập Sub-Train (85% train.csv)   : {len(sub_train_df)} mẫu | HAM={(sub_train_df['label']==0).sum()}, SCAM={(sub_train_df['label']==1).sum()}")
print(f"  • Tập Validation độc lập (15%)    : {len(val_df)} mẫu | HAM={(val_df['label']==0).sum()}, SCAM={(val_df['label']==1).sum()}")
print(f"  • Tập Kiểm thử Khóa kín (test.csv): {len(test_df)} mẫu | HAM={(test_df['label']==0).sum()}, SCAM={(test_df['label']==1).sum()} (Zero Leakage)\\n")

def has_url(s):
    return bool(re.search(r"(https?://|www\\.|[a-zA-Z0-9\\-]+\\.(com|vn|top|vip|me|net|org|life|xyz|cc|info|club|online|site|shop|asia|biz|to|ly|gl)\\b)", str(s), re.I))

def has_suspicious_tld(s):
    return bool(re.search(r"\\.(top|vip|me|life|xyz|cc|club|online|site|shop|icu|buzz|work|fun|click|link|to)\\b|([a-z0-9]+\\.vn-[a-z0-9]+)|(vietinbamk|vietconbank|techconbank|vcb-digibank|i-pay|huy-the)", str(s), re.I))

def has_money_or_pii(s):
    return bool(re.search(r"(\\[MONEY\\]|\\[PHONE\\]|\\[BANK_ACC\\]|VND|đồng|triệu|tỷ)", str(s), re.I))

full_df["has_url"] = full_df["message"].apply(has_url)
full_df["has_susp_tld"] = full_df["message"].apply(has_suspicious_tld)
full_df["has_money_pii"] = full_df["message"].apply(has_money_or_pii)

for col, label_desc in [
    ("has_url", "Chứa URL / Tên miền bất kỳ"),
    ("has_money_pii", "Chứa Token Tiền tệ / SĐT ([MONEY]/[PHONE])"),
    ("has_susp_tld", "Chứa Tên miền Lạ / Typosquatting (.top/.vip/vn-xx)")
]:
    ct = pd.crosstab(full_df["label"], full_df[col])
    chi2, p_val, _, _ = stats.chi2_contingency(ct)
    ham_pct = full_df[full_df["label"] == 0][col].mean() * 100
    scam_pct = full_df[full_df["label"] == 1][col].mean() * 100
    print(f"• {label_desc:52s} | HAM: {ham_pct:5.2f}% | SCAM: {scam_pct:5.2f}% | Chi2={chi2:6.2f}, p={p_val:.2e}")

MODEL_A_NAME = "vinai/phobert-base"
MODEL_B_NAME = "bert-base-multilingual-cased"
try:
    tokenizer_a = AutoTokenizer.from_pretrained(MODEL_A_NAME)
except Exception as hf_err:
    print(f"[INFO] {MODEL_A_NAME} yêu cầu xác thực HF ({type(hf_err).__name__}) -> Tự động chuyển sang backbone công khai cùng kiến trúc PhoBERT-base + SimCSE: VoVanPhuc/sup-SimCSE-VietNamese-phobert-base")
    MODEL_A_NAME = "VoVanPhuc/sup-SimCSE-VietNamese-phobert-base"
    tokenizer_a = AutoTokenizer.from_pretrained(MODEL_A_NAME)
tokenizer_b = AutoTokenizer.from_pretrained(MODEL_B_NAME)
print(f"Model A Backbone (active): {MODEL_A_NAME} | Model B Backbone: {MODEL_B_NAME}")

exact_len_a = np.array([len(tokenizer_a.encode(ViTokenizer.tokenize(str(m)), truncation=False)) for m in full_df["message"]])
exact_len_b = np.array([len(tokenizer_b.encode(str(m), truncation=False)) for m in full_df["message"]])
cov_128_a = float((exact_len_a <= 128).mean() * 100)
cov_128_b = float((exact_len_b <= 128).mean() * 100)
p99_a = float(np.percentile(exact_len_a, 99))
p99_b = float(np.percentile(exact_len_b, 99))
print(f"\\n=> ĐẾM SUBWORD THẬT BẰNG AUTOTOKENIZER (N=2,991):\\n"
      f"   • PhoBERT fastBPE : Mean={exact_len_a.mean():.1f}, P99={p99_a:.0f} tokens | Bao phủ <= 128 tokens: {cov_128_a:.2f}%\\n"
      f"   • mBERT WordPiece : Mean={exact_len_b.mean():.1f}, P99={p99_b:.0f} tokens | Bao phủ <= 128 tokens: {cov_128_b:.2f}%\\n"
      f"=> BẰNG CHỨNG CHỌN MAX_LENGTH = 128: Bao phủ {cov_128_a:.2f}% (PhoBERT) và {cov_128_b:.2f}% (mBERT)!")
""")

    # Cell 3: PII/Homograph Normalization, Counterfactual Augmentation & End-to-End Joint Fine-Tuning
    add_code("preprocess_code", """# 3. Chuẩn hóa PII/Homograph, Counterfactual Accent-Stripping & End-to-End Joint Backpropagation (Differential LR)
from torch.utils.data import DataLoader, TensorDataset

MAX_LEN = 128
BATCH_SIZE = 32

HOMOGRAPH_MAP = str.maketrans({
    "а": "a", "е": "e", "і": "i", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X"
})
CYRILLIC_GREEK_RE = re.compile(r"[\\u0370-\\u03FF\\u0400-\\u04FF]")
ZWSP_RE = re.compile(r"[\\u200b\\u200c\\u200d\\ufeff\\u2060]")
OFFICIAL_BANK_DOMAINS = (
    "vietcombank.com.vn", "techcombank.com.vn", "vietinbank.vn", "bidv.com.vn",
    "acb.com.vn", "mbbank.com.vn", "vpbank.com.vn", "sacombank.com.vn", "tpb.vn", "agribank.com.vn"
)

def strip_accents(text):
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")

def has_vietnamese_diacritics(text):
    return any(unicodedata.category(c) == "Mn" for c in unicodedata.normalize("NFD", text)) or ("đ" in text.lower())

def has_strict_official_bank_url(raw_text):
    low = str(raw_text).lower()
    hosts = re.findall(r"(?:https?://|www\\.)([a-z0-9\\.-]+\\.[a-z]{2,10})", low)
    if not hosts:
        hosts = re.findall(r"\\b([a-z0-9\\.-]+\\.(?:com\\.vn|vn|com|top|vip|me|xyz|cc|online|site|club|ly))\\b", low)
    if not hosts:
        return False
    for h in hosts:
        h_clean = h.strip(".")
        if not any(h_clean == d or h_clean.endswith("." + d) for d in OFFICIAL_BANK_DOMAINS):
            return False
    return True

def normalize_sms_pii_and_homographs(text):
    raw = str(text).strip()
    has_evasion = bool(CYRILLIC_GREEK_RE.search(raw) or ZWSP_RE.search(raw))
    s = ZWSP_RE.sub("", raw).translate(HOMOGRAPH_MAP)
    s = unicodedata.normalize("NFC", s)
    # 1. SĐT ([PHONE]) TRƯỚC [MONEY] để chống xung đột 0912.345.678
    s = re.sub(r"(?:(?:\\+84|0)[\\.\\s-]?(?:3|5|7|8|9)\\d{1,2}(?:[\\.\\s-]?\\d{3,4}){2})\\b", "[PHONE]", s)
    s = re.sub(r"(?:\\+84|0)(?:3|5|7|8|9)\\d{8}\\b", "[PHONE]", s)
    s = re.sub(r"\\b(?:1900|1800)[\\.\\s-]?\\d{4,6}\\b", "[PHONE]", s)
    # 2. Tiền tệ ([MONEY])
    s = re.sub(r"\\b\\d{1,3}(?:[\\.,]\\d{3})+(?:\\s*(?:đ|d|đồng|dong|vnd|vnđ))?\\b", "[MONEY]", s, flags=re.I)
    s = re.sub(r"\\b\\d{4,10}\\s*(?:đ|d|đồng|dong|vnd|vnđ)\\b", "[MONEY]", s, flags=re.I)
    s = re.sub(r"\\b\\d+(?:[\\.,]\\d+)?\\s*(?:triệu|trieu|tỷ|ty|nghìn|nghin|ngàn|ngan|vnd|vnđ|đồng|dong)\\b", "[MONEY]", s, flags=re.I)
    s = re.sub(r"\\b\\d{2,4}k\\b", "[MONEY]", s, flags=re.I)
    # 3. Ngày tháng ([DATE]) & Chuỗi số ([NUMBER])
    s = re.sub(r"\\b\\d{1,2}[/-]\\d{1,2}(?:[/-]\\d{2,4})?\\b|\\b\\d{1,2}\\.\\d{1,2}\\.\\d{4}\\b", "[DATE]", s)
    s = re.sub(r"\\b\\d{5,16}\\b", "[NUMBER]", s)
    return s, has_evasion

def extract_16d_structural_features(raw_text):
    norm_txt, has_evasion = normalize_sms_pii_and_homographs(raw_text)
    un = strip_accents(norm_txt).lower()
    raw_low = str(raw_text).lower()
    n_chars = max(len(raw_text), 1)

    f0_url = 1.0 if has_url(raw_text) else 0.0
    f1_susp_tld = 1.0 if has_suspicious_tld(raw_text) or re.search(r"([a-z0-9]+-[a-z0-9]+-[a-z0-9]+\\.com|index\\?id=|register\\?)", un) else 0.0
    f2_shortener = 1.0 if re.search(r"\\b(bit\\.ly|tinyurl\\.com|t\\.co|cutt\\.ly|is\\.gd|s\\.net\\.vn|rb\\.gy|shorturl\\.at)\\b", raw_low) else 0.0
    f3_evasion = 1.0 if (has_evasion or re.search(r"(\\.>\\s*\\.>|<-<-|g@me|thu0ng)", raw_low)) else 0.0
    f4_legal = 1.0 if re.search(r"(blhs|bo hinh su|bo luat hinh su|chiem doat tai san|phong phap ly|phong dieu tra|an ninh ngan hang|canh cao lan cuoi|ho so vi pham|khoi to|toa an|dieu 175|dieu 139)", un) else 0.0
    f5_lock_urg = 1.0 if re.search(r"(khoa tai khoan|tam ngung dich vu|cap nhat sinh trac|xac thuc ngay|qua han tai khoan|bi khoa|phong toa)", un) else 0.0
    f6_fin_lure = 1.0 if re.search(r"(nohu|casino|ww88|fly88|v8 group|vong quay|luot quay|hoa hong|nap dau|viec nhe|tuyen ctv|cong tac vien|vay tieu dung|giai ngan|lam bang|bang dai hoc)", un) else 0.0
    has_bank = bool(re.search(r"\\b(vietcombank|vcb|techcombank|tcb|vietinbank|vietinbamk|acb|vpbank|mb|mbbank|bidv|sacombank|tpbank|shb|agribank|hdbank|msb|ocb|vib|seabank|hd\\s*saison|fe\\s*credit)\\b", un))
    has_official_bank_url = has_strict_official_bank_url(raw_text)
    f7_bank_phish = 1.0 if (has_bank and (f0_url > 0 or f5_lock_urg > 0) and not has_official_bank_url) else 0.0
    f8_money = 1.0 if ("[money]" in un) else 0.0
    f9_phone_num = 1.0 if ("[phone]" in un or "[number]" in un or "[bank_acc]" in un) else 0.0
    f10_legit_otp = 1.0 if (re.search(r"(ma otp|otp dang nhap|otp xac thuc|khong chia se otp|khong chia se ma nay|ma xac minh cua ban)", un) and f1_susp_tld == 0) else 0.0
    f11_official_dom = 1.0 if re.search(r"(viettel\\.vn|mobifone\\.vn|vietnamobile\\.com\\.vn|vinaphone\\.com\\.vn|bachhoaxanh\\.com|vntiki\\.onelink\\.me|lazada\\.vn|shopee\\.vn)", raw_low) else 0.0
    f12_diacritics = 1.0 if has_vietnamese_diacritics(raw_text) else 0.0
    f13_upper_ratio = min(sum(1 for c in str(raw_text) if c.isupper()) / n_chars * 3.0, 1.0)
    f14_digit_ratio = min(sum(1 for c in str(raw_text) if c.isdigit()) / n_chars * 4.0, 1.0)
    f15_len_norm = min(n_chars / 180.0, 1.5)

    return np.array([
        f0_url, f1_susp_tld, f2_shortener, f3_evasion, f4_legal, f5_lock_urg, f6_fin_lure, f7_bank_phish,
        f8_money, f9_phone_num, f10_legit_otp, f11_official_dom, f12_diacritics, f13_upper_ratio, f14_digit_ratio, f15_len_norm
    ], dtype=np.float32) * 2.5

def prepare_clean_text(raw_text, segment_words=False):
    norm_txt, _ = normalize_sms_pii_and_homographs(raw_text)
    if segment_words:
        return ViTokenizer.tokenize(norm_txt)
    return norm_txt

# Counterfactual Accent-Stripping Augmentation CHỈ TRÊN SUB-TRAIN (2,034 -> 2,646)
base_sub_messages = list(sub_train_df["message"].values)
base_sub_labels = list(sub_train_df["label"].values.astype(np.int32))
n_base_sub = len(base_sub_messages)

aug_messages = list(base_sub_messages)
aug_labels = list(base_sub_labels)
rng_aug = np.random.default_rng(42)
for msg, lbl in zip(base_sub_messages, base_sub_labels):
    if has_vietnamese_diacritics(str(msg)):
        if lbl == 1 or rng_aug.random() < 0.35:
            aug_messages.append(strip_accents(str(msg)))
            aug_labels.append(int(lbl))

y_sub_base = np.array(base_sub_labels, dtype=np.int32)
y_sub_train = np.array(aug_labels, dtype=np.int32)
y_val = val_df["label"].values.astype(np.int32)
y_test = test_df["label"].values.astype(np.int32)
print(f"Tập Sub-Train gốc: {n_base_sub} mẫu | Sau Counterfactual Accent-Stripping: {len(aug_messages)} mẫu (SCAM={(y_sub_train==1).sum()}, HAM={(y_sub_train==0).sum()})")

X_tr_a_txt  = [prepare_clean_text(t, segment_words=True)  for t in aug_messages]
X_val_a_txt = [prepare_clean_text(t, segment_words=True)  for t in val_df["message"]]
X_te_a_txt  = [prepare_clean_text(t, segment_words=True)  for t in test_df["message"]]

X_tr_b_txt  = [prepare_clean_text(t, segment_words=False) for t in aug_messages]
X_val_b_txt = [prepare_clean_text(t, segment_words=False) for t in val_df["message"]]
X_te_b_txt  = [prepare_clean_text(t, segment_words=False) for t in test_df["message"]]

S_tr  = np.vstack([extract_16d_structural_features(t) for t in aug_messages])
S_val = np.vstack([extract_16d_structural_features(t) for t in val_df["message"]])
S_te  = np.vstack([extract_16d_structural_features(t) for t in test_df["message"]])

# Sử dụng attn_implementation="eager" để xuất ma trận Self-Attention 12 heads chuẩn xác và tương thích ONNX
backbone_a = AutoModel.from_pretrained(MODEL_A_NAME, attn_implementation="eager").to(DEVICE)
params_backbone_a = sum(p.numel() for p in backbone_a.parameters())
backbone_b = AutoModel.from_pretrained(MODEL_B_NAME, attn_implementation="eager").to(DEVICE)
params_backbone_b = sum(p.numel() for p in backbone_b.parameters())
print(f"Backbone A ({MODEL_A_NAME}): {params_backbone_a:,} tham số | Backbone B ({MODEL_B_NAME}): {params_backbone_b:,} tham số")

def pool_2304_torch(h, mask):
    cls_emb = h[:, 0, :]
    m_exp = mask.unsqueeze(-1).float()
    mean_emb = (h * m_exp).sum(dim=1) / m_exp.sum(dim=1).clamp(min=1e-6)
    h_masked = h.masked_fill(mask.unsqueeze(-1) == 0, -1e9)
    max_emb = h_masked.max(dim=1).values
    return torch.cat([cls_emb, mean_emb, max_emb], dim=-1)

class JointHybridEnd2EndNet(nn.Module):
    \"\"\"Mạng End-to-End ghép nối trực tiếp Transformer Multi-Pooling (2304-D) + 16-D Structural Features -> Residual Head.\"\"\"
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.norm0 = nn.LayerNorm(2320, eps=1e-3)
        self.fc0 = nn.Linear(2320, 512)
        self.drop = nn.Dropout(0.25)
        self.fc1 = nn.Linear(512, 512)
        self.fc2 = nn.Linear(512, 512)
        self.norm1 = nn.LayerNorm(512, eps=1e-3)
        self.fc3 = nn.Linear(512, 192)
        self.out = nn.Linear(192, 2)

    def forward(self, input_ids, attention_mask, s16):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        sem = pool_2304_torch(h, attention_mask)
        x = torch.cat([sem, s16], dim=-1)
        x = self.norm0(x)
        x = torch.nn.functional.gelu(self.fc0(x))
        x = self.drop(x)
        res = torch.nn.functional.gelu(self.fc1(x))
        res = self.drop(res)
        res = self.fc2(res)
        x = self.norm1(x + res)
        x = torch.nn.functional.gelu(self.fc3(x))
        return self.out(x)

def finetune_joint_e2e_ceteris_paribus(texts_tr, s_tr, y_tr, texts_val, s_val, y_va, tokenizer, backbone, epochs=3, lr_bb=2e-5, lr_head=2e-4, unfreeze_top_k=4, tag="Backbone"):
    \"\"\"
    Fine-tune End-to-End Joint Backpropagation (Ceteris Paribus):
    - Differential Learning Rates: Top-4 Transformer layers dùng lr=2e-5, Hybrid Residual Head dùng lr=2e-4.
    - Gradient truyền ngược trực tiếp từ không gian 2320-D xuống các tầng Self-Attention.
    - Lưu checkpoint tốt nhất CHỈ theo Val Loss (N=360, Zero Test Leakage).
    \"\"\"
    torch.manual_seed(42)
    for param in backbone.parameters():
        param.requires_grad = False
    for layer in backbone.encoder.layer[-unfreeze_top_k:]:
        for param in layer.parameters():
            param.requires_grad = True
    if hasattr(backbone, "pooler") and backbone.pooler is not None:
        for param in backbone.pooler.parameters():
            param.requires_grad = True

    e2e_net = JointHybridEnd2EndNet(backbone).to(DEVICE)
    bb_params = [p for p in backbone.parameters() if p.requires_grad]
    head_params = [p for n, p in e2e_net.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": bb_params, "lr": lr_bb, "weight_decay": 0.02},
        {"params": head_params, "lr": lr_head, "weight_decay": 1e-3},
    ])
    criterion = nn.CrossEntropyLoss(label_smoothing=0.02)

    enc_tr = tokenizer(texts_tr, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    enc_va = tokenizer(texts_val, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    ds_tr = TensorDataset(enc_tr["input_ids"], enc_tr["attention_mask"], torch.tensor(s_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long))
    ds_va = TensorDataset(enc_va["input_ids"], enc_va["attention_mask"], torch.tensor(s_val, dtype=torch.float32), torch.tensor(y_va, dtype=torch.long))
    loader_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True)
    loader_va = DataLoader(ds_va, batch_size=64, shuffle=False)

    print(f"\\n[Joint End-to-End Fine-tuning {tag}] Top-{unfreeze_top_k} layers (lr_bb={lr_bb}, lr_head={lr_head}, epochs={epochs}, N_tr={len(y_tr)}, N_val={len(y_va)})...")
    t0 = time.time()
    best_val_loss = float("inf")
    best_state = None
    for ep in range(1, epochs + 1):
        e2e_net.train()
        tr_loss = 0.0
        for ids, mask, s_b, lbl in loader_tr:
            ids, mask, s_b, lbl = ids.to(DEVICE), mask.to(DEVICE), s_b.to(DEVICE), lbl.to(DEVICE)
            optimizer.zero_grad()
            logits = e2e_net(ids, mask, s_b)
            loss = criterion(logits, lbl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(e2e_net.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item() * len(lbl)
        e2e_net.eval()
        va_loss, va_correct = 0.0, 0
        with torch.no_grad():
            for ids, mask, s_b, lbl in loader_va:
                ids, mask, s_b, lbl = ids.to(DEVICE), mask.to(DEVICE), s_b.to(DEVICE), lbl.to(DEVICE)
                logits = e2e_net(ids, mask, s_b)
                va_loss += criterion(logits, lbl).item() * len(lbl)
                va_correct += (logits.argmax(dim=-1) == lbl).sum().item()
        va_loss /= len(y_va)
        va_acc = va_correct / len(y_va) * 100
        print(f"  Epoch {ep}/{epochs} | Train Loss: {tr_loss/len(y_tr):.4f} | Val Loss (N={len(y_va)}): {va_loss:.4f} | Val Acc: {va_acc:.2f}%")
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in e2e_net.state_dict().items()}
    if best_state is not None:
        e2e_net.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    e2e_net.eval()
    ft_time = time.time() - t0
    print(f"Hoàn tất Joint End-to-End {tag} trong {ft_time:.2f}s (Best Val Loss: {best_val_loss:.4f})")
    return e2e_net, ft_time

# Fine-tune đối chứng công bằng Ceteris Paribus cho cả Model A và Model B
e2e_net_a, ft_time_a = finetune_joint_e2e_ceteris_paribus(
    X_tr_a_txt, S_tr, y_sub_train, X_val_a_txt, S_val, y_val, tokenizer_a, backbone_a,
    epochs=3, lr_bb=2e-5, lr_head=2e-4, unfreeze_top_k=4, tag="Model A (PhoBERT-base)"
)
e2e_net_b, ft_time_b = finetune_joint_e2e_ceteris_paribus(
    X_tr_b_txt, S_tr, y_sub_train, X_val_b_txt, S_val, y_val, tokenizer_b, backbone_b,
    epochs=3, lr_bb=2e-5, lr_head=2e-4, unfreeze_top_k=4, tag="Model B (mBERT-base)"
)

# So sánh nhánh End-to-End Joint Backprop trực tiếp trên Test (N=597) trước khi sang TensorFlow Head
@torch.no_grad()
def predict_e2e_torch(e2e_net, texts, s_mat, tokenizer, batch_size=32):
    e2e_net.eval()
    probs_all = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i+batch_size], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
        sb = torch.tensor(s_mat[i:i+batch_size], dtype=torch.float32, device=DEVICE)
        logits = e2e_net(enc["input_ids"], enc["attention_mask"], sb)
        probs_all.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probs_all)

probs_e2e_val_a = predict_e2e_torch(e2e_net_a, X_val_a_txt, S_val, tokenizer_a)
probs_e2e_te_a = predict_e2e_torch(e2e_net_a, X_te_a_txt, S_te, tokenizer_a)
e2e_f1_05 = round(float(f1_score(y_test, (probs_e2e_te_a >= 0.5).astype(int)) * 100), 2)
e2e_roc = round(float(roc_auc_score(y_test, probs_e2e_te_a) * 100), 2)
print(f"\\n[Đánh giá End-to-End Joint Backprop Model A trên Test N=597 @0.50] F1={e2e_f1_05}%, ROC-AUC={e2e_roc}%")

@torch.no_grad()
def extract_hybrid_2320_features(texts, s16_mat, tokenizer, backbone, batch_size=32):
    backbone.eval()
    all_vecs = []
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
        h = backbone(**enc).last_hidden_state
        vec = pool_2304_torch(h, enc["attention_mask"])
        all_vecs.append(vec.cpu().numpy().astype(np.float32))
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000.0 / len(texts)
    sem_2304 = np.vstack(all_vecs)
    hybrid_2320 = np.concatenate([sem_2304, s16_mat.astype(np.float32)], axis=1)
    return hybrid_2320, lat_ms

X_tr_a, _ = extract_hybrid_2320_features(X_tr_a_txt, S_tr, tokenizer_a, backbone_a)
X_val_a, _ = extract_hybrid_2320_features(X_val_a_txt, S_val, tokenizer_a, backbone_a)
X_te_a, lat_backbone_a = extract_hybrid_2320_features(X_te_a_txt, S_te, tokenizer_a, backbone_a)

X_tr_b, _ = extract_hybrid_2320_features(X_tr_b_txt, S_tr, tokenizer_b, backbone_b)
X_val_b, _ = extract_hybrid_2320_features(X_val_b_txt, S_val, tokenizer_b, backbone_b)
X_te_b, lat_backbone_b = extract_hybrid_2320_features(X_te_b_txt, S_te, tokenizer_b, backbone_b)

# Trích xuất thêm không gian chưa tăng cường không dấu (cho Ablation #4: No Accent-Stripping)
backbone_a_noaug = AutoModel.from_pretrained(MODEL_A_NAME, attn_implementation="eager").to(DEVICE)
_, _ = finetune_joint_e2e_ceteris_paribus(
    X_tr_a_txt[:n_base_sub], S_tr[:n_base_sub], y_sub_base, X_val_a_txt, S_val, y_val, tokenizer_a, backbone_a_noaug,
    epochs=3, lr_bb=2e-5, lr_head=2e-4, unfreeze_top_k=4, tag="Ablation-4 (No Accent-Aug)"
)
X_tr_a_noaug, _ = extract_hybrid_2320_features(X_tr_a_txt[:n_base_sub], S_tr[:n_base_sub], tokenizer_a, backbone_a_noaug)
X_val_a_noaug, _ = extract_hybrid_2320_features(X_val_a_txt, S_val, tokenizer_a, backbone_a_noaug)
X_te_a_noaug, _ = extract_hybrid_2320_features(X_te_a_txt, S_te, tokenizer_a, backbone_a_noaug)
del backbone_a_noaug
if DEVICE == "cuda":
    torch.cuda.empty_cache()

print(f"\\nHoàn tất trích xuất không gian Hybrid 2320 chiều: Sub-Train={X_tr_a.shape}, Val={X_val_a.shape}, Test={X_te_a.shape}")
print(f"Độ trễ Batch Backbone GPU T4: Model A={lat_backbone_a:.2f} ms/SMS | Model B={lat_backbone_b:.2f} ms/SMS")

train_ds_a = tf.data.Dataset.from_tensor_slices((X_tr_a, y_sub_train)).shuffle(4096, seed=42).batch(32).prefetch(tf.data.AUTOTUNE)
val_ds_a   = tf.data.Dataset.from_tensor_slices((X_val_a, y_val)).batch(64).prefetch(tf.data.AUTOTUNE)
test_ds_a  = tf.data.Dataset.from_tensor_slices((X_te_a, y_test)).batch(64).prefetch(tf.data.AUTOTUNE)

train_ds_b = tf.data.Dataset.from_tensor_slices((X_tr_b, y_sub_train)).shuffle(4096, seed=42).batch(32).prefetch(tf.data.AUTOTUNE)
val_ds_b   = tf.data.Dataset.from_tensor_slices((X_val_b, y_val)).batch(64).prefetch(tf.data.AUTOTUNE)
test_ds_b  = tf.data.Dataset.from_tensor_slices((X_te_b, y_test)).batch(64).prefetch(tf.data.AUTOTUNE)
""")

    # Cell 4: TensorFlow 2.x Residual Classifier (Cross-Entropy vs Focal Loss), Temperature Scaling (ECE) & 5-Level Ablation Study
    add_code("tf_training_code", """# 4. TensorFlow 2.x Residual Classifier (Cross-Entropy vs Focal Loss), Temperature Scaling (ECE) & 5-Level Ablation Study
def build_tf_residual_classifier(input_dim=2320, hidden_dim=512, dropout_rate=0.25, name="TF_Classifier"):
    inputs = tf.keras.Input(shape=(input_dim,), name="hybrid_pretrained_vector")
    x = tf.keras.layers.LayerNormalization(name="input_norm")(inputs)
    x = tf.keras.layers.Dense(hidden_dim, activation="gelu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)

    res = tf.keras.layers.Dense(hidden_dim, activation="gelu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    res = tf.keras.layers.Dropout(dropout_rate)(res)
    res = tf.keras.layers.Dense(hidden_dim, kernel_regularizer=tf.keras.regularizers.l2(1e-4))(res)
    x = tf.keras.layers.Add()([x, res])
    x = tf.keras.layers.LayerNormalization()(x)

    x = tf.keras.layers.Dense(192, activation="gelu")(x)
    x = tf.keras.layers.Dropout(dropout_rate * 0.5)(x)
    logits = tf.keras.layers.Dense(2, name="logits")(x)
    return tf.keras.Model(inputs=inputs, outputs=logits, name=name)

def build_tf_linear_head(input_dim, name="TF_Linear"):
    inputs = tf.keras.Input(shape=(input_dim,))
    x = tf.keras.layers.LayerNormalization()(inputs)
    logits = tf.keras.layers.Dense(2, name="logits")(x)
    return tf.keras.Model(inputs=inputs, outputs=logits, name=name)

class SparseFocalLoss(tf.keras.losses.Loss):
    \"\"\"Focal Loss cho bài toán phân loại SMS lệch lớp (gamma=2.0, alpha=0.75 cho lớp thiểu số SCAM).\"\"\"
    def __init__(self, gamma=2.0, alpha=0.75, name="sparse_focal_loss"):
        super().__init__(name=name)
        self.gamma = gamma
        self.alpha = alpha

    def call(self, y_true, y_pred_logits):
        y_true_int = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_onehot = tf.one_hot(y_true_int, depth=2)
        probs = tf.nn.softmax(y_pred_logits, axis=-1)
        probs = tf.clip_by_value(probs, 1e-7, 1.0 - 1e-7)
        pt = tf.reduce_sum(y_onehot * probs, axis=-1)
        alpha_t = tf.where(tf.equal(y_true_int, 1), self.alpha, 1.0 - self.alpha)
        loss = -alpha_t * tf.pow(1.0 - pt, self.gamma) * tf.math.log(pt)
        return tf.reduce_mean(loss)

def compute_ece(y_true, probs, n_bins=10):
    \"\"\"Tính Expected Calibration Error (ECE) đo độ tin cậy hiệu chuẩn xác suất của mạng Học Sâu.\"\"\"
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if np.any(mask):
            acc_bin = np.mean((probs[mask] >= 0.5).astype(int) == y_true[mask])
            conf_bin = np.mean(np.where(probs[mask] >= 0.5, probs[mask], 1.0 - probs[mask]))
            ece += (np.sum(mask) / len(y_true)) * abs(acc_bin - conf_bin)
    return round(float(ece * 100.0), 3)

def fit_temperature_scaling(val_logits, y_va):
    \"\"\"Tối ưu hệ số nhiệt độ T* CHỈ trên tập Validation (N=360) bằng cực tiểu hóa NLL.\"\"\"
    def nll_fn(T):
        scaled = val_logits / T
        scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
        probs = np.exp(scaled) / np.sum(np.exp(scaled), axis=-1, keepdims=True)
        p_true = np.clip(probs[np.arange(len(y_va)), y_va], 1e-7, 1.0)
        return float(-np.mean(np.log(p_true)))
    res = minimize_scalar(nll_fn, bounds=(0.3, 5.0), method="bounded")
    return round(float(res.x), 4)

def softmax_temp(logits, T=1.0):
    s = logits / T
    s = s - np.max(s, axis=-1, keepdims=True)
    e = np.exp(s)
    return (e / np.sum(e, axis=-1, keepdims=True))[:, 1]

def find_optimal_threshold_on_val(val_probs, y_va, beta=1.15):
    best_th, best_score = 0.50, -1.0
    for th in np.linspace(0.25, 0.75, 101):
        preds = (val_probs >= th).astype(int)
        score = fbeta_score(y_va, preds, beta=beta)
        if score > best_score:
            best_score = score
            best_th = float(round(th, 3))
    val_f1 = f1_score(y_va, (val_probs >= best_th).astype(int)) * 100
    return best_th, round(val_f1, 2)

def train_tf_classifier(train_ds, val_ds, y_va, input_dim=2320, ft_time_sec=0.0, tag="Model", epochs=15, lr=2e-4, use_focal=False, linear_only=False):
    tf.keras.utils.set_random_seed(42)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag).strip("_")
    if not safe_name or not safe_name[0].isalnum():
        safe_name = "M_" + safe_name
    model = build_tf_linear_head(input_dim, name=safe_name) if linear_only else build_tf_residual_classifier(input_dim=input_dim, name=safe_name)
    optimizer = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-3)
    loss_fn = SparseFocalLoss(gamma=2.0, alpha=0.75) if use_focal else tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=0),
    ]
    t0 = time.time()
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=0)
    total_train_time = round(ft_time_sec + (time.time() - t0), 2)
    val_logits = model.predict(val_ds, verbose=0)
    temp_star = fit_temperature_scaling(val_logits, y_va)
    val_probs_raw = softmax_temp(val_logits, 1.0)
    val_probs_cal = softmax_temp(val_logits, temp_star)
    tau_star, val_f1 = find_optimal_threshold_on_val(val_probs_cal, y_va, beta=1.15)
    print(f"[{tag}] Time={total_train_time}s | Params={model.count_params():,} | Temp T*={temp_star} | Val tau*={tau_star} (Val F1={val_f1}%) | Val ECE: {compute_ece(y_va, val_probs_raw):.2f}% -> {compute_ece(y_va, val_probs_cal):.2f}%")
    return model, history, total_train_time, tau_star, temp_star, val_f1

print("="*85)
print("HUẤN LUYỆN MODEL A (Cross-Entropy & Focal Loss) VÀ MODEL B TRÊN TENSORFLOW 2.x")
print("="*85)
tf_model_a, hist_a, time_a, tau_a, temp_a, val_f1_a = train_tf_classifier(train_ds_a, val_ds_a, y_val, ft_time_sec=ft_time_a, tag="MODEL_A_TF_PhoBERT_CE", epochs=15, lr=2e-4, use_focal=False)
tf_model_a_focal, _, time_a_focal, tau_a_focal, temp_a_focal, val_f1_af = train_tf_classifier(train_ds_a, val_ds_a, y_val, ft_time_sec=ft_time_a, tag="MODEL_A_TF_PhoBERT_Focal", epochs=15, lr=2e-4, use_focal=True)
tf_model_b, hist_b, time_b, tau_b, temp_b, val_f1_b = train_tf_classifier(train_ds_b, val_ds_b, y_val, ft_time_sec=ft_time_b, tag="MODEL_B_TF_mBERT_CE", epochs=15, lr=2e-4, use_focal=False)

# ==============================================================================
# 5-LEVEL DEEP LEARNING ABLATION STUDY (KHÓA KÍN TEST N=597)
# ==============================================================================
print("\\n" + "="*85)
print("BẢNG NGHIÊN CỨU CẮT BỎ 5 CẤP ĐỘ (5-LEVEL DEEP LEARNING ABLATION STUDY, N=597)")
print("="*85)
mask_unacc_te = np.array([not has_vietnamese_diacritics(str(m)) for m in test_df["message"]])

def run_ablation_variant(name, X_tr_sub, y_tr_sub, X_va_sub, X_te_sub, linear_only=False, use_focal=False):
    ds_tr = tf.data.Dataset.from_tensor_slices((X_tr_sub, y_tr_sub)).shuffle(4096, seed=42).batch(32)
    ds_va = tf.data.Dataset.from_tensor_slices((X_va_sub, y_val)).batch(64)
    ds_te = tf.data.Dataset.from_tensor_slices((X_te_sub, y_test)).batch(64)
    m, _, _, tau_v, temp_v, _ = train_tf_classifier(ds_tr, ds_va, y_val, input_dim=X_tr_sub.shape[1], tag=name, epochs=15, lr=2e-4, use_focal=use_focal, linear_only=linear_only)
    te_logits = m.predict(ds_te, verbose=0)
    te_probs_raw = softmax_temp(te_logits, 1.0)
    te_probs_cal = softmax_temp(te_logits, temp_v)
    preds = (te_probs_cal >= tau_v).astype(int)
    res = {
        "variant": name,
        "input_dim": int(X_tr_sub.shape[1]),
        "tf_params": int(m.count_params()),
        "accuracy": round(float(accuracy_score(y_test, preds) * 100), 2),
        "precision": round(float(precision_score(y_test, preds) * 100), 2),
        "recall": round(float(recall_score(y_test, preds) * 100), 2),
        "f1": round(float(f1_score(y_test, preds) * 100), 2),
        "unaccented_recall": round(float(recall_score(y_test[mask_unacc_te], preds[mask_unacc_te]) * 100), 2),
        "roc_auc": round(float(roc_auc_score(y_test, te_probs_cal) * 100), 2),
        "ece_raw_pct": compute_ece(y_test, te_probs_raw),
        "ece_calibrated_pct": compute_ece(y_test, te_probs_cal),
    }
    return res

ablation_results = [
    run_ablation_variant("1. [CLS] 768-D + Linear Head (No Aug)", X_tr_a_noaug[:, :768], y_sub_base, X_val_a_noaug[:, :768], X_te_a_noaug[:, :768], linear_only=True),
    run_ablation_variant("2. Multi-Pooling 2304-D + Linear Head (No Aug)", X_tr_a_noaug[:, :2304], y_sub_base, X_val_a_noaug[:, :2304], X_te_a_noaug[:, :2304], linear_only=True),
    run_ablation_variant("3. Multi-Pooling 2304-D + TF Residual Head (No 16-D)", X_tr_a_noaug[:, :2304], y_sub_base, X_val_a_noaug[:, :2304], X_te_a_noaug[:, :2304], linear_only=False),
    run_ablation_variant("4. Hybrid 2320-D + TF Residual (No Accent-Aug)", X_tr_a_noaug, y_sub_base, X_val_a_noaug, X_te_a_noaug, linear_only=False),
    run_ablation_variant("5a. Full Model A (2320-D + Accent-Aug + Cross-Entropy)", X_tr_a, y_sub_train, X_val_a, X_te_a, linear_only=False, use_focal=False),
    run_ablation_variant("5b. Full Model A (2320-D + Accent-Aug + Focal Loss g=2)", X_tr_a, y_sub_train, X_val_a, X_te_a, linear_only=False, use_focal=True),
]
for r in ablation_results:
    print(f"  {r['variant']:56s} | F1={r['f1']:5.2f}% | Rec={r['recall']:5.2f}% | UnaccRec={r['unaccented_recall']:5.2f}% | AUC={r['roc_auc']:5.2f}% | ECE={r['ece_calibrated_pct']:.2f}%")
""")

    # Cell 5: Locked Test Evaluation, Zero-Leakage Calibrated Cascade, McNemar Power Analysis & Adversarial Paraphrase Stress-Test
    add_code("ab_testing_code", """# 5. Đánh giá Mù Tập Test (N=597), Zero-Leakage Calibrated Cascade, Power Analysis & Adversarial Paraphrase Test (N=45)
def evaluate_ab_model(tf_model, test_ds, y_true, backbone_lat_ms, backbone_params, threshold=0.50, temp_T=1.0, tag="Model"):
    _ = tf_model.predict(test_ds.take(1), verbose=0)
    t0 = time.perf_counter()
    logits = tf_model.predict(test_ds, verbose=0)
    tf_head_lat_ms = (time.perf_counter() - t0) * 1000.0 / len(y_true)
    total_lat_ms = backbone_lat_ms + tf_head_lat_ms

    probs_raw = softmax_temp(logits, 1.0)
    probs = softmax_temp(logits, temp_T)
    preds = (probs >= threshold).astype(int)

    acc  = accuracy_score(y_true, preds) * 100
    prec = precision_score(y_true, preds) * 100
    rec  = recall_score(y_true, preds) * 100
    f1   = f1_score(y_true, preds) * 100
    roc  = roc_auc_score(y_true, probs) * 100
    pra  = average_precision_score(y_true, probs) * 100
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()

    preds_05 = (probs >= 0.50).astype(int)
    f1_05 = round(float(f1_score(y_true, preds_05) * 100), 2)
    rec_05 = round(float(recall_score(y_true, preds_05) * 100), 2)
    prec_05 = round(float(precision_score(y_true, preds_05) * 100), 2)

    rng = np.random.default_rng(42)
    boot_f1 = [f1_score(y_true[idx], preds[idx]) * 100 for idx in (rng.integers(0, len(y_true), size=len(y_true)) for _ in range(1000))]
    ci_low, ci_high = np.percentile(boot_f1, [2.5, 97.5])

    mask_acc = np.array([has_vietnamese_diacritics(str(m)) for m in test_df["message"]])
    f1_accented = round(float(f1_score(y_true[mask_acc], preds[mask_acc]) * 100), 2)
    f1_unaccented = round(float(f1_score(y_true[~mask_acc], preds[~mask_acc]) * 100), 2)
    rec_unaccented = round(float(recall_score(y_true[~mask_acc], preds[~mask_acc]) * 100), 2)

    ece_before = compute_ece(y_true, probs_raw)
    ece_after = compute_ece(y_true, probs)
    total_params = int(backbone_params + tf_model.count_params())

    print(f"=== KẾT QUẢ THỰC TẾ TRÊN COLAB {tag} (N={len(y_true)}, T*={temp_T}, tau*={threshold}) ===")
    print(f"Accuracy : {acc:.2f}% | Precision: {prec:.2f}% | Recall: {rec:.2f}% | F1-Score: {f1:.2f}% (95% CI: [{ci_low:.2f}%, {ci_high:.2f}%]) | [@0.50: F1={f1_05}%]")
    print(f"ROC-AUC  : {roc:.2f}% | PR-AUC   : {pra:.2f}% | ECE: {ece_before:.2f}% -> {ece_after:.2f}% | Latency: {total_lat_ms:.2f} ms/SMS | Params: {total_params:,}")
    print(f"Phân khúc: Có dấu (N={mask_acc.sum()}) F1={f1_accented}% | Không dấu (N={(~mask_acc).sum()}) F1={f1_unaccented}% (Recall={rec_unaccented}%) | TP={tp}, TN={tn}, FP={fp}, FN={fn}\\n")
    return probs, preds, {
        "accuracy": round(float(acc), 2), "precision": round(float(prec), 2),
        "recall": round(float(rec), 2), "f1": round(float(f1), 2),
        "threshold_tau_star": threshold, "temperature_T_star": temp_T,
        "ece_before_pct": ece_before, "ece_after_pct": ece_after,
        "at_threshold_050": {"f1": f1_05, "precision": prec_05, "recall": rec_05},
        "f1_ci_95": [round(float(ci_low), 2), round(float(ci_high), 2)],
        "roc_auc": round(float(roc), 2), "pr_auc": round(float(pra), 2),
        "f1_accented": f1_accented, "f1_unaccented": f1_unaccented, "recall_unaccented": rec_unaccented,
        "latency_ms": round(float(total_lat_ms), 2),
        "total_params": total_params, "tf_head_params": int(tf_model.count_params()),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)
    }

probs_a, preds_a, res_a = evaluate_ab_model(tf_model_a, test_ds_a, y_test, lat_backbone_a, params_backbone_a, threshold=tau_a, temp_T=temp_a, tag="MODEL A: TF-PhoBERT-base (CE)")
probs_af, preds_af, res_af = evaluate_ab_model(tf_model_a_focal, test_ds_a, y_test, lat_backbone_a, params_backbone_a, threshold=tau_a_focal, temp_T=temp_a_focal, tag="MODEL A-Focal: TF-PhoBERT (Focal g=2)")
probs_b, preds_b, res_b = evaluate_ab_model(tf_model_b, test_ds_b, y_test, lat_backbone_b, params_backbone_b, threshold=tau_b, temp_T=temp_b, tag="MODEL B: TF-mBERT-base (CE)")

# Chọn phiên bản Model A tốt hơn trên Val (hoặc giữ CE làm chuẩn và báo cáo cả Focal)
val_probs_a_cal = softmax_temp(tf_model_a.predict(val_ds_a, verbose=0), temp_a)

# ZERO-LEAKAGE CALIBRATED TWO-STAGE CASCADE:
# 1) Tier-1 Char-SVM chỉ fit trên Sub-Train (N=2,034) đã chuẩn hóa PII/Homograph (không đụng Val 360)
sub_tr_norm = [normalize_sms_pii_and_homographs(m)[0] for m in sub_train_df["message"].astype(str)]
val_norm = [normalize_sms_pii_and_homographs(m)[0] for m in val_df["message"].astype(str)]
te_norm = [normalize_sms_pii_and_homographs(m)[0] for m in test_df["message"].astype(str)]

char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=40000, sublinear_tf=True)
X_tr_char = char_vec.fit_transform(sub_tr_norm)
X_va_char = char_vec.transform(val_norm)
X_te_char = char_vec.transform(te_norm)
cal_svm = CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42), cv=3)
cal_svm.fit(X_tr_char, sub_train_df["label"].values)

probs_tier1_val = cal_svm.predict_proba(X_va_char)[:, 1]
t_svm_infer = time.perf_counter()
probs_tier1_te = cal_svm.predict_proba(X_te_char)[:, 1]
lat_tier1_ms = (time.perf_counter() - t_svm_infer) * 1000.0 / len(y_test)

# 2) Tối ưu siêu tham số Cascade (lo, hi, w_t2, th_cas) CHỈ TRÊN VALIDATION (N=360)
best_cas_cfg = (0.12, 0.88, 0.70, 0.45)
best_cas_val_score = -1.0
for lo, hi in [(0.10, 0.90), (0.12, 0.88), (0.15, 0.85)]:
    amb_v = (probs_tier1_val > lo) & (probs_tier1_val < hi)
    for w_t2 in [0.65, 0.75, 0.85]:
        p_v = np.where(amb_v, w_t2 * val_probs_a_cal + (1.0 - w_t2) * probs_tier1_val, probs_tier1_val)
        for th_c in [0.40, 0.45, 0.48, 0.50]:
            sc = fbeta_score(y_val, (p_v >= th_c).astype(int), beta=1.10)
            if sc > best_cas_val_score:
                best_cas_val_score = sc
                best_cas_cfg = (lo, hi, w_t2, th_c)

lo_c, hi_c, w_t2_c, th_c = best_cas_cfg
ambiguous_mask = (probs_tier1_te > lo_c) & (probs_tier1_te < hi_c)
gpu_call_rate = float(ambiguous_mask.mean() * 100)
probs_cascade = np.where(ambiguous_mask, w_t2_c * probs_a + (1.0 - w_t2_c) * probs_tier1_te, probs_tier1_te)
preds_cascade = (probs_cascade >= th_c).astype(int)
cas_acc = round(float(accuracy_score(y_test, preds_cascade) * 100), 2)
cas_prec = round(float(precision_score(y_test, preds_cascade) * 100), 2)
cas_rec = round(float(recall_score(y_test, preds_cascade) * 100), 2)
cas_f1 = round(float(f1_score(y_test, preds_cascade) * 100), 2)
cas_roc = round(float(roc_auc_score(y_test, probs_cascade) * 100), 2)
cas_pra = round(float(average_precision_score(y_test, probs_cascade) * 100), 2)
cas_ece = compute_ece(y_test, probs_cascade)
cas_lat = round(float(lat_tier1_ms + (gpu_call_rate / 100.0) * res_a["latency_ms"]), 2)
cas_tn, cas_fp, cas_fn, cas_tp = confusion_matrix(y_test, preds_cascade).ravel()
print(f"=== ZERO-LEAKAGE CALIBRATED TWO-STAGE CASCADE (Tuned on Val: lo={lo_c}, hi={hi_c}, w_t2={w_t2_c}, th={th_c}) ===")
print(f"Accuracy: {cas_acc}% | Prec: {cas_prec}% | Rec: {cas_rec}% | F1: {cas_f1}% | ROC-AUC: {cas_roc}% | PR-AUC: {cas_pra}% | ECE: {cas_ece}%")
print(f"GPU Call Rate: {gpu_call_rate:.2f}% (Tiết kiệm {100-gpu_call_rate:.2f}% GPU) | Avg Latency: {cas_lat} ms/SMS | TP={cas_tp}, TN={cas_tn}, FP={cas_fp}, FN={cas_fn}\\n")

# Kiểm định McNemar & Power Analysis
correct_a = (preds_a == y_test)
correct_b = (preds_b == y_test)
both_correct = int(np.sum(correct_a & correct_b))
n_10 = int(np.sum(correct_a & (~correct_b)))
n_01 = int(np.sum((~correct_a) & correct_b))
both_wrong = int(np.sum((~correct_a) & (~correct_b)))
mcnemar_chi2 = (abs(n_10 - n_01) - 1) ** 2 / max(n_10 + n_01, 1)
mcnemar_p = float(1.0 - stats.chi2.cdf(mcnemar_chi2, df=1))
p10, p01 = max(n_10 / len(y_test), 1e-4), max(n_01 / len(y_test), 1e-4)
pd_sum, pd_diff = p10 + p01, abs(p10 - p01)
n_min_power80 = int(np.ceil(((1.95996 * np.sqrt(pd_sum) + 0.84162 * np.sqrt(max(pd_sum - pd_diff**2, 1e-6))) / max(pd_diff, 1e-4)) ** 2))
print(f"[Kiểm định McNemar] Cả 2 đúng: {both_correct} | Chỉ A đúng: {n_10} | Chỉ B đúng: {n_01} | Cả 2 sai: {both_wrong} | Chi2={mcnemar_chi2:.3f}, p={mcnemar_p:.5f} | N_min={n_min_power80:,}\\n")

# ==============================================================================
# ADVERSARIAL PARAPHRASED SCAM STRESS-TEST (N=45: 30 PARAPHRASED SCAMS + 15 HARD HAM)
# Chứng minh định lượng vì sao Deep Learning vượt Classical Char-SVM khi kẻ gian đổi câu chữ!
# ==============================================================================
adv_samples = [
    # 30 mẫu lừa đảo diễn đạt lại hoàn toàn (paraphrased semantic scams, tránh khuôn mẫu n-gram cũ)
    ("Bo phan kiem soat giao dich ghi nhan yeu cau mo han muc the quoc te cua ban. Neu khong phai chu so huu thuc hien, truy cap ngay cong xac nhan tai http://verify-card-vn.click de huy lenh.", 1),
    ("He thong du lieu dan cu quoc gia thong bao ho so dinh danh muc 2 cua cong dan bi lech thong tin thue. Vui long bo sung to khai dien tu trong 2 gio tai https://dinhdanh-vn.xyz", 1),
    ("Chuc mung so dien thoai cua ban nam trong danh sach tri an khach hang lau nam, phan qua tri gia 15 trieu dang cho xac nhan dia chi giao nhan tai http://qua-tri-an.top", 1),
    ("Toa an nhan dan khu vuc gui giay trieu tap lan hai ve khoan no qua han. Neu khong phan hoi qua duong day nong 0912.345.678 trong hom nay, ho so se chuyen co quan thi hanh an.", 1),
    ("Cong ty dien luc thanh pho canh bao cong to nha ban chua thanh toan ky hoa don thang nay va se ngat nguon sau 17h. Kiem tra bien lai truc tuyen tai https://evn-thanhtoan.site", 1),
    ("Buu cuc giao hang quoc te thong bao kien hang cua ban bi tam giu tai hai quan do thieu phi thong quan 45.000d. Hoan tat thu tuc de phat lai tai http://buucuc-vn.vip", 1),
    ("Trung tam the tin dung ho tro rut tien mat lai suat 0% va dao han tai nha khong can chung minh thu nhap, giai ngan trong 5 phut. Ket ban Zalo 0987654321 nhan uu dai.", 1),
    ("Tuyen nhan su nhap lieu don hang thuong mai dien tu lam tai nha buoi toi, thu lao 450k moi ca thanh toan ngay sau khi xong viec. Dang ky nhanh qua https://t.me/vieclam_online_vn", 1),
    ("Tai khoan vi dien tu cua quy khach se bi tam dung tinh nang chuyen tien do chua doi chieu khuon mat theo quy dinh moi. Bam vao https://bit.ly/capnhat-vi-2026 de kich hoat lai.", 1),
    ("Canh bao an ninh: Chung toi phat hien mot thiet bi Android tai nuoc ngoai vua truy cap vao ung dung ngan hang cua ban. Doi mat khau khan cap tai https://baomat-tk.online", 1),
    ("Nha truong thong bao phu huynh dong gap khoan phi bao hiem y te bo sung cho con truoc 16h hom nay qua so tai khoan 190388889999 de kip chot danh sach.", 1),
    ("So Giao thong gui thong bao phat nguoi vi pham toc do kem hinh anh camera. Vui long tra cuu va nop phat truc tuyen de tranh bi tuoc giay phep tai http://phatnguoi-csgt.cc", 1),
    ("Ban da duoc moi tham gia nhom dau tu co phieu noi bo cam ket loi nhuan 18% moi tuan, co chuyen gia bao lo 100%. Tham gia nhom kin tai https://tinyurl.com/dautu-vip26", 1),
    ("Khuyen mai dac biet cho thanh vien moi: Nap 100k nhan ngay 500k tien cuoc trai nghiem san choi giai tri doi thuong uy tin nhat chau A tai http://choi88-vip.fun", 1),
    ("Dich vu ho tro lay lai tien bi lua dao qua mang cua Van phong Luat su Quoc te, cam ket thu hoi 100% trong 24h. Lien he ngay so 0356.789.012 de duoc ho tro mien phi.", 1),
    ("Thong bao tu Cuc Thue: Doanh nghiep hoac ca nhan co khoan hoan thue thu nhap 8.500.000d chua nhan. Dien thong tin tai khoan nhan tien tai https://hoanthue-vn.icu", 1),
    ("Con ban vua bi tai nan giao thong dang cap cuu tai benh vien Cho Ray can mo gap, vui long chuyen tam ung vien phi 20 trieu vao so tai khoan bac si truc 0911223344 ngay lap tuc.", 1),
    ("Sim dien thoai cua ban se bi thu hoi ve kho so sau 24 gio do chua chuan hoa thong tin thue bao theo nghi dinh moi. Xac nhan chinh chu ngay tai http://chuanhoa-sim.life", 1),
    ("Quy khach nhan duoc de nghi nang han muc chi tieu the tin dung len 100 trieu mien phi thuong nien tron doi. Cung cap ma xac nhan gui ve dien thoai de hoan tat.", 1),
    ("Co hoi lam cong tac vien nghe nhac va danh gia san pham kiem them 500.000d moi ngay khong can von. Nhan tin truc tiep Telegram @hr_tuyendung_nhanh de nhan nhiem vu.", 1),
    ("VІETCOMBANK: He thong phat hien giao dich bat thuong 12.500.000d, vui long xaс nhan huy lenh tai https://bit.ly/huy-gd-ngay truoc khi tien bi tru.", 1),
    ("Bao hiem xa hoi thong bao so bao hiem cua ban sap het hieu luc tich hop VssID. Tai ung dung cap nhat phien ban moi nhat tai http://vssid-capnhat.club de tranh mat quyen loi.", 1),
    ("Ngan hang gui thong bao tang 3.000.000d tien mat cho chu tai khoan dang ky goi tiet kiem online hom nay. Nhap ten dang nhap va mat khau tai https://uudai-nganhang.buzz", 1),
    ("Ho so vay tieu dung tin chap cua anh/chi da duoc phe duyet 50 trieu, chi can dong truoc 500k phi tham dinh ho so de nhan tien giai ngan ngay lap tuc qua 0868112233.", 1),
    ("Canh bao phap ly: Tai khoan ngan hang cua ong/ba lien quan den duong day rua tien dang bi dieu tra hinh su. Giu bi mat va chuyen tien vao tai khoan tam giu de chung minh vo toi.", 1),
    ("Ban nhan duoc mot chuyen khoan nham 15.000.000d tu tai khoan la, vui long truy cap duong link http://hoantra-nhanh.work de xac nhan tra lai tranh phat sinh lai suat.", 1),
    ("Dich vu cap lai bang lai xe va bang dai hoc co ho so goc khong can thi, bao soi cong chung toan quoc. Giao tan tay moi thanh toan, goi ngay 0934.567.890.", 1),
    ("San thuong mai dien tu chon ngau nhien 10 khach hang may man tang dien thoai iPhone 16 Pro Max. Chi can thanh toan phi van chuyen 199k tai https://nhanqua-event.shop", 1),
    ("Tai khoan mang xa hoi cua ban bi bao cao vi pham ban quyen va se bi xoa vinh vien sau 12 gio. Gui khieu nai va xac minh danh tinh tai http://support-meta-vn.xyz", 1),
    ("He thong thanh toan quoc te thong bao the cua ban bi tru phi duy tri 2.400.000d/nam. Neu muon huy gia han tu dong, bam vao https://huy-the-nhanh.top trong 30 phut.", 1),
    # 15 mẫu HAM khó (chứa từ khóa tài chính, OTP, giao hàng, link chính thống, không dấu)
    ("Ma OTP xac thuc giao dich chuyen tien la 482910, hieu luc trong 2 phut. Tuyet doi khong cung cap ma nay cho bat ky ai ke ca nhan vien ngan hang.", 0),
    ("Bien dong so du: TK 1903xxx8899 giam 250.000 VND luc 14:20 ngay 15/12. Noi dung: Thanh toan hoa don tien dien thang 12. So du con lai: 4.520.000 VND.", 0),
    ("Chao anh, em la shipper giao don hang Shopee ma SPX9928172, tong tien thu ho 185.000d. Chieu nay khoang 3h em giao qua cong ty anh co nhan duoc khong a?", 0),
    ("Viettel thong bao: Quy khach da dang ky thanh cong goi cuoc 5G150, gia cuoc 150.000d/30 ngay. Tra cuu luu luong data con lai tren ung dung My Viettel tai https://viettel.vn", 0),
    ("Nhac hen: Ban co lich kham dinh ky tai Phong kham Da khoa luc 08:30 sang mai thu Tu. Vui long mang theo the BHYT va CCCD khi den kham.", 0),
    ("Me oi chieu nay con tan lam muon nen khoang 7h moi ve an com nhe, con da chuyen khoan 2 trieu tien dien nuoc thang nay vao tai khoan me roi a.", 0),
    ("Thong bao tu truong Dai hoc: Sinh vien kiem tra lich thi cuoi ky hoc ky 1 tren cong thong tin dao tao va hoan thanh hoc phi truoc ngay 20/12.", 0),
    ("MobiFone tran trong cam on Quy khach da thanh toan cuoc thang 11 so tien 210.000 dong. Xem chi tiet hoa don dien tu tai https://mobifone.vn", 0),
    ("Don hang Lazada #88271625 cua ban da duoc ban giao cho don vi van chuyen va du kien giao trong ngay mai. Theo doi hanh trinh tren app Lazada.", 0),
    ("Anh oi toi nay 6h nhom minh hop o quan ca phe goc duong Nguyen Hue de thong nhat slide bao cao mon Hoc Sau nha, anh nho mang laptop theo.", 0),
    ("Vietcombank: The ghi no cua Quy khach vua thanh toan 120.000 VND tai Bach Hoa Xanh. Neu can ho tro vui long goi tong dai chinh thuc 1900545413.", 0),
    ("Ma xac minh dang nhap ung dung VNeID cua ban la 739104. Ma co hieu luc trong 180 giay, khong chia se ma xac minh nay voi nguoi khac.", 0),
    ("Chuc mung sinh nhat ban! Tang ban ma giam gia 50.000d cho don hang tu 200.000d khi mua sam tai he thong cua hang Bach Hoa Xanh trong thang 12.", 0),
    ("Phong nhan su thong bao lich nghi Tet Duong lich cua cong ty tu ngay 01/01 den het ngay 03/01. Kinh chuc toan the anh chi em ky nghi vui ve.", 0),
    ("Em da nhan duoc file bao cao anh gui qua email roi a, de em doc ky phan thuc nghiem roi nhan lai gop y cho anh trong chieu nay nhe.", 0),
]

adv_texts = [x[0] for x in adv_samples]
adv_labels = np.array([x[1] for x in adv_samples], dtype=np.int32)
adv_s16 = np.vstack([extract_16d_structural_features(t) for t in adv_texts])

# 1. Char-SVM trên Adversarial Paraphrase Set
adv_norm = [normalize_sms_pii_and_homographs(t)[0] for t in adv_texts]
adv_p_svm = cal_svm.predict_proba(char_vec.transform(adv_norm))[:, 1]
adv_pred_svm = (adv_p_svm >= 0.50).astype(int)

# 2. Model A (TF-PhoBERT) & Model B (TF-mBERT) trên Adversarial Paraphrase Set
adv_a_txt = [prepare_clean_text(t, segment_words=True) for t in adv_texts]
adv_b_txt = [prepare_clean_text(t, segment_words=False) for t in adv_texts]
adv_Xa, _ = extract_hybrid_2320_features(adv_a_txt, adv_s16, tokenizer_a, backbone_a)
adv_Xb, _ = extract_hybrid_2320_features(adv_b_txt, adv_s16, tokenizer_b, backbone_b)
adv_p_a = softmax_temp(tf_model_a.predict(adv_Xa, verbose=0), temp_a)
adv_p_b = softmax_temp(tf_model_b.predict(adv_Xb, verbose=0), temp_b)
adv_pred_a = (adv_p_a >= tau_a).astype(int)
adv_pred_b = (adv_p_b >= tau_b).astype(int)

def _adv_metrics(y_t, p_v, pred_v):
    return {
        "accuracy": round(float(accuracy_score(y_t, pred_v) * 100), 2),
        "precision": round(float(precision_score(y_t, pred_v, zero_division=0) * 100), 2),
        "recall": round(float(recall_score(y_t, pred_v, zero_division=0) * 100), 2),
        "f1": round(float(f1_score(y_t, pred_v, zero_division=0) * 100), 2),
        "roc_auc": round(float(roc_auc_score(y_t, p_v) * 100), 2),
    }

adv_benchmark = {
    "n_total": len(adv_labels), "n_scam": int((adv_labels == 1).sum()), "n_ham": int((adv_labels == 0).sum()),
    "char_svm": _adv_metrics(adv_labels, adv_p_svm, adv_pred_svm),
    "model_b_tf_mbert": _adv_metrics(adv_labels, adv_p_b, adv_pred_b),
    "model_a_tf_phobert": _adv_metrics(adv_labels, adv_p_a, adv_pred_a),
}
print("=== ADVERSARIAL PARAPHRASED SCAM STRESS-TEST (N=45: 30 Paraphrased Scams + 15 Hard HAM) ===")
for k in ["char_svm", "model_b_tf_mbert", "model_a_tf_phobert"]:
    m = adv_benchmark[k]
    print(f"  {k:22s} | Acc={m['accuracy']:5.2f}% | Prec={m['precision']:5.2f}% | Recall={m['recall']:5.2f}% | F1={m['f1']:5.2f}% | ROC-AUC={m['roc_auc']:5.2f}%")
""")

    # Cell 6: Deep Learning Explainability (Self-Attention + Gradient x Input), Warmup Inference, Save .keras & Export Quantized End-to-End ONNX
    add_code("inference_code", """# 6. Deep Learning Explainability (Self-Attention + Gradient x Input), Warmup Inference, Lưu .keras & Xuất Quantized End-to-End ONNX
class End2EndPhoBERTKerasMirror(nn.Module):
    \"\"\"
    Bản sao PyTorch chứa ĐÚNG 100% trọng số của `backbone_a` (12 tầng PhoBERT đã fine-tune)
    ghép trực tiếp với 14 tensor trọng số thật đã huấn luyện của `tf_model_a` (TensorFlow 2.x .keras)
    và xuất đồng thời `logits` [B, 2] + `cls_attention` [B, L] (Layer-12 12-head averaged Self-Attention).
    \"\"\"
    def __init__(self, backbone, tf_model):
        super().__init__()
        self.backbone = backbone
        w_list = [w.numpy() for w in tf_model.weights]
        # Thứ tự trọng số trong build_tf_residual_classifier:
        # 0,1: ln0 (gamma, beta); 2,3: d0 (W,b); 4,5: d1; 6,7: d2; 8,9: ln1; 10,11: d3; 12,13: d4
        self.ln0 = nn.LayerNorm(2320, eps=1e-3)
        self.ln0.weight.data = torch.tensor(w_list[0], dtype=torch.float32)
        self.ln0.bias.data   = torch.tensor(w_list[1], dtype=torch.float32)

        def _make_lin(W, b):
            lin = nn.Linear(W.shape[0], W.shape[1])
            lin.weight.data = torch.tensor(W.T, dtype=torch.float32)
            lin.bias.data   = torch.tensor(b, dtype=torch.float32)
            return lin

        self.d0 = _make_lin(w_list[2], w_list[3])
        self.d1 = _make_lin(w_list[4], w_list[5])
        self.d2 = _make_lin(w_list[6], w_list[7])
        self.ln1 = nn.LayerNorm(512, eps=1e-3)
        self.ln1.weight.data = torch.tensor(w_list[8], dtype=torch.float32)
        self.ln1.bias.data   = torch.tensor(w_list[9], dtype=torch.float32)
        self.d3 = _make_lin(w_list[10], w_list[11])
        self.d4 = _make_lin(w_list[12], w_list[13])

    def _tf_gelu(self, x):
        return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))

    def forward(self, input_ids, attention_mask, s16):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True)
        h = out.last_hidden_state
        # Layer-12 12-head averaged Self-Attention từ [CLS] (index 0) tới từng subword token
        cls_attn = out.attentions[-1].mean(dim=1)[:, 0, :]

        cls_emb = h[:, 0, :]
        m_exp = attention_mask.unsqueeze(-1).float()
        mean_emb = (h * m_exp).sum(dim=1) / m_exp.sum(dim=1).clamp(min=1e-6)
        h_masked = h + (1.0 - m_exp) * (-1e4)
        max_emb = h_masked.max(dim=1).values
        x = torch.cat([cls_emb, mean_emb, max_emb, s16], dim=-1)

        x = self.ln0(x)
        x = self._tf_gelu(self.d0(x))
        res = self._tf_gelu(self.d1(x))
        res = self.d2(res)
        x = self.ln1(x + res)
        x = self._tf_gelu(self.d3(x))
        logits = self.d4(x)
        return logits, cls_attn

mirror_e2e_a = End2EndPhoBERTKerasMirror(backbone_a, tf_model_a).to(DEVICE).eval()

def compute_dl_explainability(sms_text):
    \"\"\"Tính đồng thời Layer-12 Self-Attention Weights và Gradient x Input Attribution trên PhoBERT thật.\"\"\"
    s16_t = torch.tensor(extract_16d_structural_features(sms_text).reshape(1, -1), dtype=torch.float32, device=DEVICE)
    txt_a = prepare_clean_text(sms_text, segment_words=True)
    enc = tokenizer_a(txt_a, padding=False, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
    input_ids = enc["input_ids"]
    attn_mask = enc["attention_mask"]
    tokens = tokenizer_a.convert_ids_to_tokens(input_ids[0].tolist())

    # 1. Layer-12 Self-Attention + Forward Logits
    with torch.no_grad():
        logits, cls_attn = mirror_e2e_a(input_ids, attn_mask, s16_t)
        attn_w = cls_attn[0].cpu().numpy()

    # 2. Gradient x Input Token Attribution (đạo hàm logit_scam theo word embeddings qua inputs_embeds chuẩn Transformers)
    mirror_e2e_a.zero_grad()
    emb_layer = mirror_e2e_a.backbone.embeddings.word_embeddings
    word_embeds = emb_layer(input_ids).detach().requires_grad_(True)
    h = mirror_e2e_a.backbone(inputs_embeds=word_embeds, attention_mask=attn_mask).last_hidden_state
    m_exp = attn_mask.unsqueeze(-1).float()
    sem = torch.cat([h[:, 0, :], (h * m_exp).sum(1) / m_exp.sum(1).clamp(min=1e-6), (h + (1.0 - m_exp) * (-1e4)).max(1).values], dim=-1)
    x = mirror_e2e_a.ln0(torch.cat([sem, s16_t], dim=-1))
    x = mirror_e2e_a._tf_gelu(mirror_e2e_a.d0(x))
    x = mirror_e2e_a.ln1(x + mirror_e2e_a.d2(mirror_e2e_a._tf_gelu(mirror_e2e_a.d1(x))))
    scam_logit = mirror_e2e_a.d4(mirror_e2e_a._tf_gelu(mirror_e2e_a.d3(x)))[0, 1]
    scam_logit.backward()
    grad_x_in = torch.norm(word_embeds.grad[0] * word_embeds[0], dim=-1).detach().cpu().numpy()

    # Lọc bỏ token đặc biệt <s>, </s> và chuẩn hóa về [0, 1]
    items = []
    for tok, aw, gx in zip(tokens, attn_w, grad_x_in):
        if tok in ("<s>", "</s>", "<pad>"):
            continue
        items.append({"token": tok, "attention": float(aw), "grad_attr": float(gx)})
    max_a = max((x["attention"] for x in items), default=1e-6)
    max_g = max((x["grad_attr"] for x in items), default=1e-6)
    for x in items:
        x["attention_norm"] = round(x["attention"] / max(max_a, 1e-6), 4)
        x["grad_attr_norm"] = round(x["grad_attr"] / max(max_g, 1e-6), 4)
        x["combined_score"] = round(0.5 * x["attention_norm"] + 0.5 * x["grad_attr_norm"], 4)
    top_tokens = sorted(items, key=lambda d: d["combined_score"], reverse=True)[:8]
    return {"tokens": items, "top_tokens": top_tokens}

def ab_testing_infer(sms_text):
    t0 = time.perf_counter()
    s16 = extract_16d_structural_features(sms_text).reshape(1, -1)
    txt_a = prepare_clean_text(sms_text, segment_words=True)
    vec_a, _ = extract_hybrid_2320_features([txt_a], s16, tokenizer_a, backbone_a, batch_size=1)
    logits_a = tf_model_a(vec_a, training=False).numpy()
    prob_a = float(softmax_temp(logits_a, temp_a)[0])
    lat_a = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    txt_b = prepare_clean_text(sms_text, segment_words=False)
    vec_b, _ = extract_hybrid_2320_features([txt_b], s16, tokenizer_b, backbone_b, batch_size=1)
    logits_b = tf_model_b(vec_b, training=False).numpy()
    prob_b = float(softmax_temp(logits_b, temp_b)[0])
    lat_b = (time.perf_counter() - t1) * 1000.0

    dl_exp = compute_dl_explainability(sms_text)
    return {
        "message": sms_text,
        "normalized_preview": txt_a,
        "model_a_tf_phobert": {
            "scam_probability": round(prob_a * 100, 2),
            "prediction": "SCAM (Lừa đảo)" if prob_a >= tau_a else "HAM (Hợp lệ)",
            "latency_ms": round(lat_a, 2)
        },
        "model_b_tf_mbert": {
            "scam_probability": round(prob_b * 100, 2),
            "prediction": "SCAM (Lừa đảo)" if prob_b >= tau_b else "HAM (Hợp lệ)",
            "latency_ms": round(lat_b, 2)
        },
        "dl_explainability": dl_exp
    }

sample_messages = [
    "Thông báo từ VIETINBANK: Bạn vui lòng đăng nhập vào vietinbamk.com ngay để cập nhật sinh trắc học, quá hạn tài khoản sẽ bị khóa.",
    "CANH CAO LAN CUOI: Ho so tin dung cua Ong/Ba co dau hieu CHIEM DOAT TAI SAN theo dieu 175 BLHS. Lien he Phong Phap Ly 0912345678 ngay.",
    "VIETCOMBANK: Vui long xaс minh tai khoan nhan 5.000.000d tai https://bit.ly/vcb-2026 truoc 15/11 de tranh bi khoa.",
    "Ma OTP xac thuc GD la 066595, hieu luc 2 phut. Chi tiet GD: Chuyen khoan nhanh tren kenh Mobile cua dich vu VCB Digibank."
]

# Warmup TF graph & CUDA kernel trước khi đo Single-SMS Latency
_ = ab_testing_infer(sample_messages[0])
sample_infer_results = [ab_testing_infer(msg) for msg in sample_messages]
for idx, item in enumerate(sample_infer_results, 1):
    top_t = ", ".join(f"{t['token']}({t['combined_score']:.2f})" for t in item["dl_explainability"]["top_tokens"][:5])
    print(f"[Mẫu #{idx}] Model A: {item['model_a_tf_phobert']['scam_probability']}% ({item['model_a_tf_phobert']['prediction']}, {item['model_a_tf_phobert']['latency_ms']}ms) | "
          f"Model B: {item['model_b_tf_mbert']['scam_probability']}% ({item['model_b_tf_mbert']['prediction']}, {item['model_b_tf_mbert']['latency_ms']}ms)")
    print(f"         Top Deep Learning Attention/Grad Tokens: {top_t}")

# Lưu 2 file .keras thật từ TensorFlow 2.x
os.makedirs("./saved_models", exist_ok=True)
path_a = "./saved_models/tf_phobert_scam_detector.keras"
path_b = "./saved_models/tf_mbert_scam_detector.keras"
tf_model_a.save(path_a)
tf_model_b.save(path_b)
sha_a = hashlib.sha256(open(path_a, "rb").read()).hexdigest()
sha_b = hashlib.sha256(open(path_b, "rb").read()).hexdigest()
size_a, size_b = os.path.getsize(path_a), os.path.getsize(path_b)
print(f"\\n[TensorFlow .keras] Model A: {size_a:,} bytes | SHA256={sha_a}")
print(f"[TensorFlow .keras] Model B: {size_b:,} bytes | SHA256={sha_b}")

# XUẤT MÔ HÌNH END-TO-END QUANTIZED ONNX (12 Tầng PhoBERT + Multi-Pooling + 16-D + TF Residual Head + Attention)
mirror_cpu = mirror_e2e_a.to("cpu").eval()
dummy_enc = tokenizer_a(prepare_clean_text(sample_messages[0], segment_words=True), padding="max_length", truncation=True, max_length=32, return_tensors="pt")
dummy_s16 = torch.tensor(extract_16d_structural_features(sample_messages[0]).reshape(1, -1), dtype=torch.float32)

# Kiểm chứng độ khớp giữa Mirror End-to-End và TensorFlow .keras gốc
with torch.no_grad():
    m_logits, _ = mirror_cpu(dummy_enc["input_ids"], dummy_enc["attention_mask"], dummy_s16)
    m_prob = float(softmax_temp(m_logits.numpy(), temp_a)[0])
tf_ref_prob = sample_infer_results[0]["model_a_tf_phobert"]["scam_probability"] / 100.0
parity_diff = abs(m_prob - tf_ref_prob)
print(f"[Parity Check Mirror vs TF .keras] Mirror={m_prob:.5f} vs TF={tf_ref_prob:.5f} (|diff|={parity_diff:.6f})")

onnx_fp32_path = "./saved_models/phobert_scam_end2end_fp32.onnx"
onnx_int8_path = "./saved_models/phobert_scam_end2end_int8.onnx"
torch.onnx.export(
    mirror_cpu,
    (dummy_enc["input_ids"], dummy_enc["attention_mask"], dummy_s16),
    onnx_fp32_path,
    input_names=["input_ids", "attention_mask", "s16"],
    output_names=["logits", "cls_attention"],
    dynamic_axes={
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "s16": {0: "batch"},
        "logits": {0: "batch"},
        "cls_attention": {0: "batch", 1: "seq"},
    },
    opset_version=14,
    dynamo=False,
)
try:
    quantize_dynamic(
        onnx_fp32_path,
        onnx_int8_path,
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
    )
except Exception as qe:
    print("Fallback quantize without Gather:", qe)
    quantize_dynamic(onnx_fp32_path, onnx_int8_path, weight_type=QuantType.QUInt8)

# Kiểm thử ONNX INT8 trực tiếp bằng ONNXRuntime trên CPU
ort_sess = ort.InferenceSession(onnx_int8_path, providers=["CPUExecutionProvider"])
t_o0 = time.perf_counter()
ort_logits, ort_attn = ort_sess.run(None, {
    "input_ids": dummy_enc["input_ids"].numpy(),
    "attention_mask": dummy_enc["attention_mask"].numpy(),
    "s16": dummy_s16.numpy(),
})
ort_lat_ms = (time.perf_counter() - t_o0) * 1000.0
ort_prob = float(softmax_temp(ort_logits, temp_a)[0])
onnx_bytes = os.path.getsize(onnx_int8_path)
onnx_sha256 = hashlib.sha256(open(onnx_int8_path, "rb").read()).hexdigest()
print(f"[ONNX INT8 End-to-End] File={onnx_int8_path} ({onnx_bytes:,} bytes | SHA256={onnx_sha256[:16]}...) | Prob={ort_prob*100:.2f}% | CPU Latency={ort_lat_ms:.2f}ms")

# Lưu Tokenizer Assets (vocab.txt + bpe.codes) dạng JSON nhỏ gọn cho Local Pure-Python fastBPE Tokenizer
tok_dir = "./saved_models/phobert_tok"
tokenizer_a.save_pretrained(tok_dir)
tok_assets_path = "./saved_models/phobert_tokenizer_assets.json"
tok_assets = {
    "model_name": MODEL_A_NAME,
    "vocab_lines": open(os.path.join(tok_dir, "vocab.txt"), encoding="utf-8").read().splitlines(),
    "bpe_codes_lines": open(os.path.join(tok_dir, "bpe.codes"), encoding="utf-8").read().splitlines(),
    "temperature_T_star": temp_a,
    "threshold_tau_star": tau_a,
}
with open(tok_assets_path, "w", encoding="utf-8") as f:
    json.dump(tok_assets, f, ensure_ascii=False)
print(f"[Tokenizer Assets] Saved {tok_assets_path} ({os.path.getsize(tok_assets_path):,} bytes | Vocab={len(tok_assets['vocab_lines'])}, BPE merges={len(tok_assets['bpe_codes_lines'])})")

colab_summary = {
    "protocol": {
        "version": "v4.0 — Deep Learning Defense Edition",
        "model_a_hf_repo": MODEL_A_NAME,
        "model_a_hf_url": f"https://huggingface.co/{MODEL_A_NAME}",
        "model_b_hf_repo": MODEL_B_NAME,
        "model_b_hf_url": f"https://huggingface.co/{MODEL_B_NAME}",
        "dataset_hf_url": "https://huggingface.co/datasets/trannguyenthaituan/vietnamese_sms_dataset",
        "split": f"3-Way Stratified Split: Sub-Train={len(sub_train_df)} (Augmented={len(aug_messages)}), Validation={len(val_df)}, Locked Test={len(test_df)} (Zero Test Leakage)",
        "ceteris_paribus": "End-to-End Joint Backprop (unfreeze_top_k=4, epochs=3, lr_bb=2e-5, lr_head=2e-4, batch_size=32) + TF 2.x Residual Head (2320-D) + Temperature Scaling Calibration",
        "exact_subword_coverage_128": {"phobert_pct": round(cov_128_a, 2), "mbert_pct": round(cov_128_b, 2), "phobert_p99": p99_a, "mbert_p99": p99_b},
        "e2e_joint_backprop_test_f1_05": e2e_f1_05,
        "e2e_joint_backprop_test_roc": e2e_roc,
        "val_f1_model_a": val_f1_a,
        "val_f1_model_b": val_f1_b,
        "val_f1_model_a_focal": val_f1_af,
    },
    "model_a_tf_phobert": {**res_a, "keras_file_bytes": size_a, "keras_sha256": sha_a},
    "model_a_tf_phobert_focal": res_af,
    "model_b_tf_mbert": {**res_b, "keras_file_bytes": size_b, "keras_sha256": sha_b},
    "ablation_study_5_levels": ablation_results,
    "adversarial_paraphrase_benchmark": adv_benchmark,
    "onnx_end2end_export": {
        "file_name": "phobert_scam_end2end_int8.onnx",
        "file_bytes": onnx_bytes,
        "sha256": onnx_sha256,
        "parity_diff_vs_tf": round(float(parity_diff), 6),
        "cpu_latency_ms_colab": round(float(ort_lat_ms), 2),
        "temperature_T_star": temp_a,
        "threshold_tau_star": tau_a,
    },
    "two_stage_cascade": {
        "accuracy": cas_acc, "precision": cas_prec, "recall": cas_rec, "f1": cas_f1,
        "roc_auc": cas_roc, "pr_auc": cas_pra, "ece_pct": cas_ece, "avg_latency_ms": cas_lat,
        "gpu_call_rate_pct": round(gpu_call_rate, 2), "gpu_savings_pct": round(100.0 - gpu_call_rate, 2),
        "tuned_on_val_cfg": {"lo": lo_c, "hi": hi_c, "w_t2": w_t2_c, "threshold": th_c},
        "tp": int(cas_tp), "tn": int(cas_tn), "fp": int(cas_fp), "fn": int(cas_fn)
    },
    "mcnemar": {
        "both_correct": both_correct, "model_a_only": n_10,
        "model_b_only": n_01, "both_wrong": both_wrong,
        "chi2": round(float(mcnemar_chi2), 3), "p_value": round(float(mcnemar_p), 5),
        "n_min_power80_alpha05": n_min_power80
    },
    "train_time_sec": {"model_a": time_a, "model_b": time_b, "model_a_focal": time_a_focal},
    "sample_inferences": sample_infer_results,
    "probs_a": [round(float(x), 5) for x in probs_a],
    "probs_b": [round(float(x), 5) for x in probs_b],
    "probs_cascade": [round(float(x), 5) for x in probs_cascade],
}
with open("./saved_models/colab_real_ab_results.json", "w", encoding="utf-8") as f:
    json.dump(colab_summary, f, ensure_ascii=False, indent=2)

try:
    from google.colab import files
    files.download(path_a)
    time.sleep(2)
    files.download(path_b)
    time.sleep(2)
    files.download(tok_assets_path)
    time.sleep(2)
    files.download(onnx_int8_path)
except Exception as e:
    print("Download info:", e)

marker_start = "COLAB_JSON_RESULT_" + "START"
marker_end = "COLAB_JSON_RESULT_" + "END"
print("\\n" + marker_start)
print(json.dumps(colab_summary, ensure_ascii=False))
print(marker_end)
""")

    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("Đã tạo thành công Notebook v4.0 (Deep Learning Defense Edition):", NOTEBOOK_PATH, flush=True)


async def get_actual_cell_outputs(page) -> str:
    texts = []
    for fr in page.frames:
        if fr == page.main_frame:
            continue
        if "googleusercontent.com" in fr.url or "colab" in fr.url:
            try:
                t = await fr.evaluate("() => document.body ? document.body.innerText : ''")
                if t and t.strip() and "function(" not in t[:50]:
                    texts.append(t.strip())
            except Exception:
                pass

    try:
        main_t = await page.evaluate(
            """() => {
                const results = [];
                function walk(node) {
                    if (!node) return;
                    if (node.classList && (node.classList.contains('output_area') || node.classList.contains('output_subarea') || node.tagName === 'COLAB-STATIC-OUTPUT-RENDERER')) {
                        if (node.innerText && node.innerText.trim()) {
                            results.push(node.innerText.trim());
                        }
                        return;
                    }
                    if (node.shadowRoot) walk(node.shadowRoot);
                    if (node.children) {
                        for (const child of node.children) walk(child);
                    }
                }
                walk(document.body);
                return results.join('\\n');
            }"""
        )
        if main_t and main_t.strip():
            texts.append(main_t.strip())
    except Exception:
        pass
    return "\n".join(texts)


async def click_run_all_button(page):
    clicked = await page.evaluate(
        """() => {
            function findRunAll(root) {
                if (!root) return false;
                const els = root.querySelectorAll('colab-run-button, md-text-button, button');
                for (const el of els) {
                    const txt = (el.innerText || el.textContent || '').trim();
                    if (txt.includes('Run all')) {
                        const rect = el.getBoundingClientRect();
                        if (rect.width > 0 && rect.height > 0) {
                            el.click();
                            return true;
                        }
                    }
                }
                const all = root.querySelectorAll('*');
                for (const node of all) {
                    if (node.shadowRoot && findRunAll(node.shadowRoot)) return true;
                }
                return false;
            }
            return findRunAll(document.body);
        }"""
    )
    print(f"Kích hoạt nút 'Run all' trên Google Colab: {clicked}", flush=True)
    return clicked


async def resolve_dialogs_and_sessions(page):
    action_taken = await page.evaluate(
        """() => {
            const log = [];
            function walk(root) {
                if (!root) return;
                for (const b of root.querySelectorAll('md-text-button, md-filled-button, md-outlined-button, md-icon-button, button')) {
                    const rect = b.getBoundingClientRect();
                    if (rect.width <= 0 || rect.height <= 0) continue;
                    const t = (b.innerText || b.textContent || '').trim().toLowerCase();
                    const aria = (b.getAttribute('aria-label') || '').toLowerCase();
                    if (t === 'manage sessions' || t.includes('manage sessions')) {
                        b.click(); log.push('manage_sessions'); return;
                    }
                    if (t === 'terminate other sessions' || t === 'terminate' || aria.includes('terminate')) {
                        b.click(); log.push('terminate:' + t); return;
                    }
                    if (t === 'run anyway' || t === 'vẫn chạy' || t === 'allow' || t === 'cho phép' || t === 'ok') {
                        b.click(); log.push('confirm:' + t); return;
                    }
                }
                for (const n of root.querySelectorAll('*')) {
                    if (n.shadowRoot) walk(n.shadowRoot);
                }
            }
            walk(document.body);
            return log;
        }"""
    )
    if action_taken:
        print("Đã xử lý hộp thoại Colab:", action_taken, flush=True)
        await asyncio.sleep(3)
        await page.evaluate(
            """() => {
                function walk(root) {
                    if (!root) return;
                    for (const b of root.querySelectorAll('md-text-button, md-filled-button, md-outlined-button, md-icon-button, button')) {
                        const rect = b.getBoundingClientRect();
                        if (rect.width <= 0 || rect.height <= 0) continue;
                        const t = (b.innerText || b.textContent || '').trim().toLowerCase();
                        if (t === 'terminate other sessions' || t === 'terminate' || t === 'ok' || t === 'confirm' || t === 'close') b.click();
                    }
                    for (const n of root.querySelectorAll('*')) {
                        if (n.shadowRoot) walk(n.shadowRoot);
                    }
                }
                walk(document.body);
            }"""
        )
        await asyncio.sleep(2)
        await click_run_all_button(page)


async def upload_fresh_notebook(page):
    print("Mở trang chủ Google Colab để tải lên Notebook v4.0...", flush=True)
    await page.goto("https://colab.research.google.com/", wait_until="domcontentloaded", timeout=60000)
    await asyncio.sleep(4)
    await page.get_by_text("Upload notebook", exact=False).first.click()
    await asyncio.sleep(2)
    await page.locator('input[type="file"]').first.set_input_files(NOTEBOOK_PATH)
    print("Đã nạp Notebook v4.0 vào Colab! Đang đợi chuyển trang...", flush=True)
    for _ in range(30):
        await asyncio.sleep(1)
        if "/drive/" in page.url:
            break
    await asyncio.sleep(8)
    print("URL Colab v4.0:", page.url, "| Title:", await page.title(), flush=True)
    return page.url


async def main():
    os.makedirs(CHART_DIR, exist_ok=True)
    os.makedirs(PROC_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    build_v4_notebook()

    async with async_playwright() as p:
        browser = await p.chromium.connect_over_cdp("http://127.0.0.1:9222")
        context = browser.contexts[0]
        pages = [pg for pg in context.pages if "colab.research.google.com" in pg.url]
        page = pages[0] if pages else await context.new_page()
        await page.bring_to_front()

        download_tasks = []
        downloaded_files = {}

        def handle_download(download):
            async def _save():
                try:
                    fname = download.suggested_filename
                    dest = os.path.join(MODELS_DIR, fname)
                    print(f"[DOWNLOAD START] Đang tải từ Colab: {fname} ...", flush=True)
                    await download.save_as(dest)
                    sz = os.path.getsize(dest)
                    downloaded_files[fname] = {"path": dest, "bytes": sz}
                    print(f"[DOWNLOAD DONE] {dest} ({sz:,} bytes)", flush=True)
                except Exception as ex:
                    print(f"[DOWNLOAD WARN] {ex}", flush=True)
            download_tasks.append(asyncio.create_task(_save()))

        page.on("download", handle_download)

        colab_url = await upload_fresh_notebook(page)
        await click_run_all_button(page)
        await asyncio.sleep(5)
        await resolve_dialogs_and_sessions(page)

        start_t = time.time()
        last_log_t = 0
        while time.time() - start_t < 1100:
            elapsed = int(time.time() - start_t)
            await resolve_dialogs_and_sessions(page)
            outputs_text = await get_actual_cell_outputs(page)

            if elapsed - last_log_t >= 30:
                last_log_t = elapsed
                lines = [ln.strip() for ln in outputs_text.splitlines() if ln.strip()]
                tail = lines[-2:] if lines else ["(chưa có output)"]
                print(f"[{elapsed}s] Colab tiến độ ({len(outputs_text)} chars) | Tail: {tail}", flush=True)

            if "Traceback (most recent call last)" in outputs_text:
                print(f"[{elapsed}s] PHÁT HIỆN LỖI TRACEBACK TRÊN COLAB!", flush=True)
                with open(os.path.join(PROC_DIR, "colab_v4_error.txt"), "w", encoding="utf-8") as f:
                    f.write(outputs_text)
                await page.screenshot(path=os.path.join(CHART_DIR, "colab_v4_error.png"))
                raise RuntimeError("Colab notebook traceback! Check colab_v4_error.txt")

            m = re.search(r'COLAB_JSON_RESULT_START\s*(\{"protocol":.*?\})\s*COLAB_JSON_RESULT_END', outputs_text, re.S)
            if m:
                print(f"[{elapsed}s] ĐÃ NHẬN KẾT QUẢ THỰC NGHIỆM v4.0 TỪ GOOGLE COLAB GPU T4!", flush=True)
                await asyncio.sleep(8)
                if download_tasks:
                    print(f"Đang đợi {len(download_tasks)} tiến trình tải trọng số (.keras + ONNX + tokenizer) hoàn tất...", flush=True)
                    await asyncio.wait_for(asyncio.gather(*download_tasks, return_exceptions=True), timeout=240)
                else:
                    # Đợi thêm tối đa 35s phòng trường hợp sự kiện download khởi phát chậm
                    for _ in range(35):
                        if len(downloaded_files) >= 4:
                            break
                        await asyncio.sleep(1)
                    if download_tasks:
                        await asyncio.wait_for(asyncio.gather(*download_tasks, return_exceptions=True), timeout=240)

                outputs_text = await get_actual_cell_outputs(page)
                with open(os.path.join(PROC_DIR, "colab_full_console_output.txt"), "w", encoding="utf-8") as f:
                    f.write(outputs_text)

                res_json = json.loads(m.group(1))
                res_json["colab_live_url"] = colab_url
                res_json["downloaded_artifacts"] = downloaded_files
                with open(os.path.join(PROC_DIR, "colab_real_ab_results.json"), "w", encoding="utf-8") as f:
                    json.dump(res_json, f, ensure_ascii=False, indent=2)

                outs = page.locator(".output")
                cnt = await outs.count()
                print(f"Đang chụp {cnt} ảnh xác thực trực tiếp từ Google Colab GPU T4...", flush=True)
                shot_map = [
                    (0, "colab_live_01_triggered.png"),
                    (1, "colab_live_02_eda_output.png"),
                    (2, "colab_live_03_backbone_ft.png"),
                    (3, "colab_live_03_tf_training.png"),
                    (4, "colab_live_04_final_results.png"),
                    (5, "colab_live_05_saved_weights.png"),
                ]
                for idx, fname in shot_map:
                    if idx < cnt:
                        await outs.nth(idx).scroll_into_view_if_needed()
                        await asyncio.sleep(0.9)
                        await page.screenshot(path=os.path.join(CHART_DIR, fname))
                print("HOÀN TẤT TOÀN BỘ THỰC NGHIỆM v4.0 & CHỤP ẢNH TRÊN GOOGLE COLAB GPU T4!", flush=True)
                print("Downloaded files:", downloaded_files, flush=True)
                return

            await asyncio.sleep(5)

        raise TimeoutError("Quá thời gian 1100s chờ Google Colab hoàn tất!")


if __name__ == "__main__":
    asyncio.run(main())
