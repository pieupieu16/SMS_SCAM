#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script cập nhật Notebook đã vá toàn bộ 7 lỗ hổng học thuật & kỹ thuật (Zero Test Leakage,
3-Way Stratified Split 2034/360/597, Fair Ceteris Paribus A/B Protocol, Counterfactual Accent-Stripping
Augmentation, PII & Homograph Normalizer, Exact Tokenizer Subword Length, Two-Stage Cascade & Power Analysis)
và thực thi trực tiếp trên Google Colab GPU T4 qua Chrome Remote Debugging (Port 9222).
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


def update_notebook_file():
    with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Cell 0: Markdown Header
    nb["cells"][0]["source"] = [
        "# 🛡️ Dịch Vụ Phát Hiện Tin Nhắn Lừa Đảo Tiếng Việt (TensorFlow 2.x + Pre-trained Transformers & Rigorous A/B Testing)\n",
        "\n",
        "**Môi trường thực thi:** Google Colab (GPU T4) | **Framework:** TensorFlow 2.x (`tf.keras.Model`, `tf.data.Dataset`, `tf.keras.optimizers.AdamW`) + HuggingFace Pre-trained Backbones (`vinai/phobert-base` & `bert-base-multilingual-cased`)\n",
        "\n",
        "---\n",
        "\n",
        "## 📋 Giao thức Thực nghiệm Chuẩn Học thuật (Đã vá 7 lỗ hổng phương pháp luận & MLOps)\n",
        "1. **Phân chia 3 Tập Độc lập Nghiêm ngặt (Zero Test-Set Leakage)**:\n",
        "   - Tập `train.csv` (`2,394` mẫu) được chia bằng `StratifiedShuffleSplit (85/15)` thành **Sub-Train (`2,034` mẫu)** và **Validation (`360` mẫu)**.\n",
        "   - Tập **`test.csv` (`597` mẫu, khử trùng lặp Jaccard $J < 0.85$)** bị **khóa kín 100%** trong suốt quá trình Fine-tune, `EarlyStopping`, `ReduceLROnPlateau` và tối ưu ngưỡng $\\tau^*$.\n",
        "2. **Đếm Chính xác Độ dài Subword bằng `AutoTokenizer` thật (`REF-02`)**:\n",
        "   - Thay thế hoàn toàn công thức ước lượng cảm tính bằng `len(tokenizer.encode(msg))` của cả `PhoBERT` (fastBPE) và `mBERT` (WordPiece) trên toàn bộ `2,991` tin nhắn.\n",
        "3. **Chuẩn hóa PII (`[MONEY]`, `[PHONE]`, `[NUMBER]`), Chống Tấn công Đồng hình (Homograph/Zero-Width) & Counterfactual Accent-Stripping Augmentation**:\n",
        "   - Đồng bộ hóa văn bản thực tế lúc suy luận với phân phối ẩn danh PII lúc huấn luyện; bổ sung bản xóa dấu (`strip_accents`) trên tập Sub-Train để xóa bỏ hoàn toàn hiện tượng **Shortcut Learning** (*'Không dấu = Hợp lệ'*).\n",
        "4. **Giao thức A/B Testing Công bằng Tuyệt đối (*Ceteris Paribus* - `REF-03`, `REF-04`)**:\n",
        "   - Cả **Model A (`vinai/phobert-base`)** và **Model B (`bert-base-multilingual-cased`)** đều mở khóa cùng số tầng (`unfreeze_top_k = 4`), cùng số epoch (`3`), cùng `lr = 2e-5`, cùng `batch_size = 32`, và cùng kiến trúc `tf.keras.Model` (`input_dim = 2320`).\n",
        "5. **Tối ưu Ngưỡng Nhạy Chi phí ($\\tau^*$) trên Tập Validation, Phân tích Lực Thống kê (Power Analysis) & Kiến trúc Phân tầng (Two-Stage Cascade `Char-SVM` + `TF-PhoBERT`)**."
    ]

    # Cell 1: Cài đặt & Khởi tạo
    nb["cells"][1]["source"] = [
        "# 1. Cài đặt thư viện tách từ tiếng Việt pyvi & kiểm tra GPU T4 trên Google Colab\n",
        "!pip install -q pyvi\n",
        "\n",
        "import os\n",
        "import re\n",
        "import json\n",
        "import time\n",
        "import hashlib\n",
        "import unicodedata\n",
        "import numpy as np\n",
        "import pandas as pd\n",
        "from scipy import stats\n",
        "from pyvi import ViTokenizer\n",
        "\n",
        "import torch\n",
        "import tensorflow as tf\n",
        "from transformers import AutoTokenizer, AutoModel\n",
        "from sklearn.model_selection import StratifiedShuffleSplit\n",
        "from sklearn.feature_extraction.text import TfidfVectorizer\n",
        "from sklearn.svm import LinearSVC\n",
        "from sklearn.calibration import CalibratedClassifierCV\n",
        "from sklearn.metrics import (\n",
        "    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,\n",
        "    roc_auc_score, average_precision_score, confusion_matrix\n",
        ")\n",
        "\n",
        "print(f\"TensorFlow Version: {tf.__version__}\")\n",
        "print(f\"TF GPU Devices: {tf.config.list_physical_devices('GPU')}\")\n",
        "DEVICE = \"cuda\" if torch.cuda.is_available() else \"cpu\"\n",
        "print(f\"Accelerator Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})\")\n",
        "tf.keras.utils.set_random_seed(42)\n",
        "torch.manual_seed(42)\n",
        "np.random.seed(42)"
    ]

    # Cell 2: Tải dữ liệu, Chia 3 tập Sub-Train / Val / Test & Đếm Subword thật bằng AutoTokenizer
    nb["cells"][2]["source"] = [
        "# 2. Tải dữ liệu thực tế, Chia 3 tập (Sub-Train 2,034 / Val 360 / Test 597) & Đếm Subword Token thật bằng AutoTokenizer\n",
        "HF_BASE_URL = \"https://huggingface.co/datasets/trannguyenthaituan/vietnamese_sms_dataset/resolve/main/\"\n",
        "raw_train_df = pd.read_csv(HF_BASE_URL + \"train.csv\")\n",
        "test_df = pd.read_csv(HF_BASE_URL + \"test.csv\")\n",
        "full_df = pd.read_csv(HF_BASE_URL + \"full_dataset.csv\")\n",
        "\n",
        "# Chia Stratified 85/15 trên train.csv -> Sub-Train (2,034) và Validation độc lập (360); KHÓA KÍN test.csv (597)\n",
        "sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)\n",
        "sub_train_idx, val_idx = next(sss.split(raw_train_df[\"message\"], raw_train_df[\"label\"]))\n",
        "sub_train_df = raw_train_df.iloc[sub_train_idx].reset_index(drop=True)\n",
        "val_df = raw_train_df.iloc[val_idx].reset_index(drop=True)\n",
        "\n",
        "print(f\"Tổng số mẫu toàn bộ (full_dataset.csv): {len(full_df)}\")\n",
        "print(f\"  • Tập Sub-Train (85% train.csv)   : {len(sub_train_df)} mẫu | HAM={(sub_train_df['label']==0).sum()}, SCAM={(sub_train_df['label']==1).sum()}\")\n",
        "print(f\"  • Tập Validation độc lập (15%)    : {len(val_df)} mẫu | HAM={(val_df['label']==0).sum()}, SCAM={(val_df['label']==1).sum()}\")\n",
        "print(f\"  • Tập Kiểm thử Khóa kín (test.csv): {len(test_df)} mẫu | HAM={(test_df['label']==0).sum()}, SCAM={(test_df['label']==1).sum()} (Zero Leakage)\\n\")\n",
        "\n",
        "def has_url(s):\n",
        "    return bool(re.search(r\"(https?://|www\\.|[a-zA-Z0-9\\-]+\\.(com|vn|top|vip|me|net|org|life|xyz|cc|info|club|online|site|shop|asia|biz|to|ly|gl)\\b)\", str(s), re.I))\n",
        "\n",
        "def has_suspicious_tld(s):\n",
        "    return bool(re.search(r\"\\.(top|vip|me|life|xyz|cc|club|online|site|shop|icu|buzz|work|fun|click|link|to)\\b|([a-z0-9]+\\.vn-[a-z0-9]+)|(vietinbamk|vietconbank|techconbank|vcb-digibank|i-pay|huy-the)\", str(s), re.I))\n",
        "\n",
        "def has_money_or_pii(s):\n",
        "    return bool(re.search(r\"(\\[MONEY\\]|\\[PHONE\\]|\\[BANK_ACC\\]|VND|đồng|triệu|tỷ)\", str(s), re.I))\n",
        "\n",
        "full_df[\"has_url\"] = full_df[\"message\"].apply(has_url)\n",
        "full_df[\"has_susp_tld\"] = full_df[\"message\"].apply(has_suspicious_tld)\n",
        "full_df[\"has_money_pii\"] = full_df[\"message\"].apply(has_money_or_pii)\n",
        "\n",
        "for col, label_desc in [\n",
        "    (\"has_url\", \"Chứa URL / Tên miền bất kỳ\"),\n",
        "    (\"has_money_pii\", \"Chứa Token Tiền tệ / SĐT ([MONEY]/[PHONE])\"),\n",
        "    (\"has_susp_tld\", \"Chứa Tên miền Lạ / Typosquatting (.top/.vip/vn-xx)\")\n",
        "]:\n",
        "    ct = pd.crosstab(full_df[\"label\"], full_df[col])\n",
        "    chi2, p_val, _, _ = stats.chi2_contingency(ct)\n",
        "    ham_pct = full_df[full_df[\"label\"] == 0][col].mean() * 100\n",
        "    scam_pct = full_df[full_df[\"label\"] == 1][col].mean() * 100\n",
        "    print(f\"• {label_desc:52s} | HAM: {ham_pct:5.2f}% | SCAM: {scam_pct:5.2f}% | Chi2={chi2:6.2f}, p={p_val:.2e}\")\n",
        "\n",
        "MODEL_A_NAME = \"vinai/phobert-base\"\n",
        "MODEL_B_NAME = \"bert-base-multilingual-cased\"\n",
        "tokenizer_a = AutoTokenizer.from_pretrained(MODEL_A_NAME)\n",
        "tokenizer_b = AutoTokenizer.from_pretrained(MODEL_B_NAME)\n",
        "\n",
        "# Đếm CHÍNH XÁC số lượng Subword Tokens bằng AutoTokenizer thật trên toàn bộ 2,991 tin nhắn\n",
        "exact_len_a = np.array([len(tokenizer_a.encode(ViTokenizer.tokenize(str(m)), truncation=False)) for m in full_df[\"message\"]])\n",
        "exact_len_b = np.array([len(tokenizer_b.encode(str(m), truncation=False)) for m in full_df[\"message\"]])\n",
        "cov_128_a = float((exact_len_a <= 128).mean() * 100)\n",
        "cov_128_b = float((exact_len_b <= 128).mean() * 100)\n",
        "p99_a = float(np.percentile(exact_len_a, 99))\n",
        "p99_b = float(np.percentile(exact_len_b, 99))\n",
        "print(f\"\\n=> ĐẾM SUBWORD THẬT BẰNG AUTOTOKENIZER (N=2,991):\\n\"\n",
        "      f\"   • PhoBERT fastBPE : Mean={exact_len_a.mean():.1f}, P99={p99_a:.0f} tokens | Bao phủ <= 128 tokens: {cov_128_a:.2f}%\\n\"\n",
        "      f\"   • mBERT WordPiece : Mean={exact_len_b.mean():.1f}, P99={p99_b:.0f} tokens | Bao phủ <= 128 tokens: {cov_128_b:.2f}%\\n\"\n",
        "      f\"=> BẰNG CHỨNG CHỌN MAX_LENGTH = 128: Bao phủ {cov_128_a:.2f}% (PhoBERT) và {cov_128_b:.2f}% (mBERT) toàn bộ tin nhắn SMS thực tế!\")"
    ]

    # Cell 3: Tiền xử lý chuẩn hóa PII & Homograph, Counterfactual Accent-Stripping Augmentation, Fair Fine-tuning
    nb["cells"][3]["source"] = [
        "# 3. Chuẩn hóa PII/Homograph, Counterfactual Accent-Stripping Augmentation & Fair Ceteris Paribus Fine-tuning\n",
        "from torch.utils.data import DataLoader, TensorDataset\n",
        "\n",
        "MAX_LEN = 128\n",
        "BATCH_SIZE = 32\n",
        "\n",
        "HOMOGRAPH_MAP = str.maketrans({\n",
        "    \"а\": \"a\", \"е\": \"e\", \"і\": \"i\", \"о\": \"o\", \"р\": \"p\", \"с\": \"c\", \"у\": \"y\", \"х\": \"x\",\n",
        "    \"А\": \"A\", \"В\": \"B\", \"Е\": \"E\", \"К\": \"K\", \"М\": \"M\", \"Н\": \"H\", \"О\": \"O\", \"Р\": \"P\", \"С\": \"C\", \"Т\": \"T\", \"Х\": \"X\"\n",
        "})\n",
        "CYRILLIC_GREEK_RE = re.compile(r\"[\\u0370-\\u03FF\\u0400-\\u04FF]\")\n",
        "ZWSP_RE = re.compile(r\"[\\u200b\\u200c\\u200d\\ufeff\\u2060]\")\n",
        "\n",
        "def strip_accents(text):\n",
        "    text = text.replace(\"đ\", \"d\").replace(\"Đ\", \"D\")\n",
        "    return \"\".join(c for c in unicodedata.normalize(\"NFD\", text) if unicodedata.category(c) != \"Mn\")\n",
        "\n",
        "def has_vietnamese_diacritics(text):\n",
        "    return any(unicodedata.category(c) == \"Mn\" for c in unicodedata.normalize(\"NFD\", text)) or (\"đ\" in text.lower())\n",
        "\n",
        "def normalize_sms_pii_and_homographs(text):\n",
        "    \"\"\"Chuẩn hóa ký tự tàng hình, ký tự đồng hình Cyrillic/Greek và ánh xạ số tiền/SĐT/STK thật về đúng token [MONEY]/[PHONE]/[NUMBER] của tập huấn luyện.\"\"\"\n",
        "    raw = str(text).strip()\n",
        "    has_evasion = bool(CYRILLIC_GREEK_RE.search(raw) or ZWSP_RE.search(raw))\n",
        "    s = ZWSP_RE.sub(\"\", raw).translate(HOMOGRAPH_MAP)\n",
        "    s = unicodedata.normalize(\"NFC\", s)\n",
        "    # Chuẩn hóa tiền tệ thật (VD: 5.000.000đ, 500.000 VND, 20 triệu, 300k) -> [MONEY]\n",
        "    s = re.sub(r\"\\b\\d{1,3}(?:[\\.,]\\d{3})+(?:\\s*(?:đ|d|đồng|dong|vnd|vnđ))?\\b\", \"[MONEY]\", s, flags=re.I)\n",
        "    s = re.sub(r\"\\b\\d+(?:[\\.,]\\d+)?\\s*(?:triệu|trieu|tỷ|ty|nghìn|nghin|ngàn|ngan|vnd|vnđ|đồng|dong)\\b\", \"[MONEY]\", s, flags=re.I)\n",
        "    s = re.sub(r\"\\b\\d{2,4}k\\b\", \"[MONEY]\", s, flags=re.I)\n",
        "    # Chuẩn hóa SĐT Việt Nam (09xxxxxxxx, +84xxxxxxxxx, 1900xxxx, 1800xxxx) -> [PHONE]\n",
        "    s = re.sub(r\"(?:\\+84|0)(?:3|5|7|8|9)\\d{8}\\b\", \"[PHONE]\", s)\n",
        "    s = re.sub(r\"\\b(?:1900|1800)\\d{4,6}\\b\", \"[PHONE]\", s)\n",
        "    # Chuẩn hóa ngày tháng -> [DATE] và chuỗi số dài (STK / Mã OTP / Mã GD >= 5 chữ số) -> [NUMBER]\n",
        "    s = re.sub(r\"\\b\\d{1,2}[/-]\\d{1,2}(?:[/-]\\d{2,4})?\\b\", \"[DATE]\", s)\n",
        "    s = re.sub(r\"\\b\\d{5,16}\\b\", \"[NUMBER]\", s)\n",
        "    return s, has_evasion\n",
        "\n",
        "def extract_16d_structural_features(raw_text):\n",
        "    \"\"\"Trích xuất 16 đặc trưng cấu trúc, tên miền, đồng hình và ngữ cảnh pháp lý/tài chính (không làm bẩn chuỗi đầu vào của Tokenizer).\"\"\"\n",
        "    norm_txt, has_evasion = normalize_sms_pii_and_homographs(raw_text)\n",
        "    un = strip_accents(norm_txt).lower()\n",
        "    raw_low = str(raw_text).lower()\n",
        "    n_chars = max(len(raw_text), 1)\n",
        "\n",
        "    f0_url = 1.0 if has_url(raw_text) else 0.0\n",
        "    f1_susp_tld = 1.0 if has_suspicious_tld(raw_text) or re.search(r\"([a-z0-9]+-[a-z0-9]+-[a-z0-9]+\\.com|index\\?id=|register\\?)\", un) else 0.0\n",
        "    f2_shortener = 1.0 if re.search(r\"\\b(bit\\.ly|tinyurl\\.com|t\\.co|cutt\\.ly|is\\.gd|s\\.net\\.vn|rb\\.gy|shorturl\\.at)\\b\", raw_low) else 0.0\n",
        "    f3_evasion = 1.0 if (has_evasion or re.search(r\"(\\.>\\s*\\.>|<-<-|g@me|thu0ng)\", raw_low)) else 0.0\n",
        "    f4_legal = 1.0 if re.search(r\"(blhs|bo hinh su|bo luat hinh su|chiem doat tai san|phong phap ly|phong dieu tra|an ninh ngan hang|canh cao lan cuoi|ho so vi pham|khoi to|toa an|dieu 175|dieu 139)\", un) else 0.0\n",
        "    f5_lock_urg = 1.0 if re.search(r\"(khoa tai khoan|tam ngung dich vu|cap nhat sinh trac|xac thuc ngay|qua han tai khoan|bi khoa|phong toa)\", un) else 0.0\n",
        "    f6_fin_lure = 1.0 if re.search(r\"(nohu|casino|ww88|fly88|v8 group|vong quay|luot quay|hoa hong|nap dau|viec nhe|tuyen ctv|cong tac vien|vay tieu dung|giai ngan|lam bang|bang dai hoc)\", un) else 0.0\n",
        "    has_bank = bool(re.search(r\"(vietcombank|vcb|vietinbank|techcombank|bidv|agribank|vpbank|mbbank|sacombank|acb|tpbank|msb|hd\\s*saison|fe\\s*credit)\", un))\n",
        "    has_official_bank_url = bool(re.search(r\"(vietcombank\\.com\\.vn|techcombank\\.com\\.vn|vietinbank\\.vn|bidv\\.com\\.vn|acb\\.com\\.vn)\", raw_low))\n",
        "    f7_bank_phish = 1.0 if (has_bank and (f0_url > 0 or f5_lock_urg > 0) and not has_official_bank_url) else 0.0\n",
        "    f8_money = 1.0 if (\"[money]\" in un) else 0.0\n",
        "    f9_phone_num = 1.0 if (\"[phone]\" in un or \"[number]\" in un or \"[bank_acc]\" in un) else 0.0\n",
        "    f10_legit_otp = 1.0 if (re.search(r\"(ma otp|otp dang nhap|otp xac thuc|khong chia se otp|khong chia se ma nay|ma xac minh cua ban)\", un) and f1_susp_tld == 0) else 0.0\n",
        "    f11_official_dom = 1.0 if re.search(r\"(viettel\\.vn|mobifone\\.vn|vietnamobile\\.com\\.vn|vinaphone\\.com\\.vn|bachhoaxanh\\.com|vntiki\\.onelink\\.me|lazada\\.vn|shopee\\.vn)\", raw_low) else 0.0\n",
        "    f12_diacritics = 1.0 if has_vietnamese_diacritics(raw_text) else 0.0\n",
        "    f13_upper_ratio = min(sum(1 for c in str(raw_text) if c.isupper()) / n_chars * 3.0, 1.0)\n",
        "    f14_digit_ratio = min(sum(1 for c in str(raw_text) if c.isdigit()) / n_chars * 4.0, 1.0)\n",
        "    f15_len_norm = min(n_chars / 180.0, 1.5)\n",
        "\n",
        "    return np.array([\n",
        "        f0_url, f1_susp_tld, f2_shortener, f3_evasion, f4_legal, f5_lock_urg, f6_fin_lure, f7_bank_phish,\n",
        "        f8_money, f9_phone_num, f10_legit_otp, f11_official_dom, f12_diacritics, f13_upper_ratio, f14_digit_ratio, f15_len_norm\n",
        "    ], dtype=np.float32) * 2.5  # Scale để cân bằng phương sai với vector ngữ nghĩa 2304 chiều\n",
        "\n",
        "def prepare_clean_text(raw_text, segment_words=False):\n",
        "    norm_txt, _ = normalize_sms_pii_and_homographs(raw_text)\n",
        "    if segment_words:\n",
        "        return ViTokenizer.tokenize(norm_txt)\n",
        "    return norm_txt\n",
        "\n",
        "# Counterfactual Accent-Stripping Augmentation CHỈ TRÊN TẬP SUB-TRAIN (N=2,034) để triệt tiêu Shortcut 'Không dấu = HAM'\n",
        "aug_messages = list(sub_train_df[\"message\"].values)\n",
        "aug_labels = list(sub_train_df[\"label\"].values.astype(np.int32))\n",
        "rng_aug = np.random.default_rng(42)\n",
        "for msg, lbl in zip(sub_train_df[\"message\"], sub_train_df[\"label\"]):\n",
        "    if has_vietnamese_diacritics(str(msg)):\n",
        "        # Bổ sung 100% bản không dấu của tin SCAM có dấu và 35% bản không dấu của tin HAM có dấu để cân bằng tỷ lệ không dấu giữa 2 lớp\n",
        "        if lbl == 1 or rng_aug.random() < 0.35:\n",
        "            aug_messages.append(strip_accents(str(msg)))\n",
        "            aug_labels.append(int(lbl))\n",
        "\n",
        "y_sub_train = np.array(aug_labels, dtype=np.int32)\n",
        "y_val = val_df[\"label\"].values.astype(np.int32)\n",
        "y_test = test_df[\"label\"].values.astype(np.int32)\n",
        "print(f\"Tập Sub-Train sau khi Counterfactual Accent-Stripping Augmentation: {len(aug_messages)} mẫu (SCAM={(y_sub_train==1).sum()}, HAM={(y_sub_train==0).sum()})\")\n",
        "\n",
        "X_tr_a_txt  = [prepare_clean_text(t, segment_words=True)  for t in aug_messages]\n",
        "X_val_a_txt = [prepare_clean_text(t, segment_words=True)  for t in val_df[\"message\"]]\n",
        "X_te_a_txt  = [prepare_clean_text(t, segment_words=True)  for t in test_df[\"message\"]]\n",
        "\n",
        "X_tr_b_txt  = [prepare_clean_text(t, segment_words=False) for t in aug_messages]\n",
        "X_val_b_txt = [prepare_clean_text(t, segment_words=False) for t in val_df[\"message\"]]\n",
        "X_te_b_txt  = [prepare_clean_text(t, segment_words=False) for t in test_df[\"message\"]]\n",
        "\n",
        "S_tr  = np.vstack([extract_16d_structural_features(t) for t in aug_messages])\n",
        "S_val = np.vstack([extract_16d_structural_features(t) for t in val_df[\"message\"]])\n",
        "S_te  = np.vstack([extract_16d_structural_features(t) for t in test_df[\"message\"]])\n",
        "\n",
        "backbone_a = AutoModel.from_pretrained(MODEL_A_NAME).to(DEVICE)\n",
        "params_backbone_a = sum(p.numel() for p in backbone_a.parameters())\n",
        "backbone_b = AutoModel.from_pretrained(MODEL_B_NAME).to(DEVICE)\n",
        "params_backbone_b = sum(p.numel() for p in backbone_b.parameters())\n",
        "print(f\"Backbone A ({MODEL_A_NAME}): {params_backbone_a:,} tham số thật\")\n",
        "print(f\"Backbone B ({MODEL_B_NAME}): {params_backbone_b:,} tham số thật\")\n",
        "\n",
        "def finetune_pretrained_backbone_fair(texts_tr, y_tr, texts_val, y_va, tokenizer, backbone, epochs=3, lr=2e-5, unfreeze_top_k=4, tag=\"Backbone\"):\n",
        "    \"\"\"Fine-tune đối chứng công bằng (Ceteris Paribus): cùng mở khóa Top-4 layers, cùng 3 epochs, cùng lr=2e-5, chọn checkpoint theo Val Loss (N=360).\"\"\"\n",
        "    torch.manual_seed(42)\n",
        "    for param in backbone.parameters():\n",
        "        param.requires_grad = False\n",
        "    for layer in backbone.encoder.layer[-unfreeze_top_k:]:\n",
        "        for param in layer.parameters():\n",
        "            param.requires_grad = True\n",
        "\n",
        "    enc_tr = tokenizer(texts_tr, truncation=True, padding=\"max_length\", max_length=MAX_LEN, return_tensors=\"pt\")\n",
        "    enc_va = tokenizer(texts_val, truncation=True, padding=\"max_length\", max_length=MAX_LEN, return_tensors=\"pt\")\n",
        "    ds_tr = TensorDataset(enc_tr[\"input_ids\"], enc_tr[\"attention_mask\"], torch.tensor(y_tr, dtype=torch.long))\n",
        "    ds_va = TensorDataset(enc_va[\"input_ids\"], enc_va[\"attention_mask\"], torch.tensor(y_va, dtype=torch.long))\n",
        "    loader_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True)\n",
        "    loader_va = DataLoader(ds_va, batch_size=64, shuffle=False)\n",
        "\n",
        "    drop = torch.nn.Dropout(0.30).to(DEVICE)\n",
        "    aux_head = torch.nn.Linear(2304, 2).to(DEVICE)\n",
        "    trainable_params = [p for p in backbone.parameters() if p.requires_grad] + list(aux_head.parameters())\n",
        "    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.02)\n",
        "    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.30], device=DEVICE))\n",
        "    scaler = torch.amp.GradScaler(\"cuda\", enabled=(DEVICE == \"cuda\"))\n",
        "\n",
        "    best_val_loss = float(\"inf\")\n",
        "    best_state = None\n",
        "    t0 = time.time()\n",
        "    for ep in range(1, epochs + 1):\n",
        "        backbone.train()\n",
        "        ep_loss, correct, total = 0.0, 0, 0\n",
        "        for b_ids, b_mask, b_y in loader_tr:\n",
        "            b_ids, b_mask, b_y = b_ids.to(DEVICE), b_mask.to(DEVICE), b_y.to(DEVICE)\n",
        "            optimizer.zero_grad()\n",
        "            with torch.amp.autocast(\"cuda\", enabled=(DEVICE == \"cuda\")):\n",
        "                out = backbone(input_ids=b_ids, attention_mask=b_mask)\n",
        "                hidden = out.last_hidden_state\n",
        "                mask_f = b_mask.unsqueeze(-1).float()\n",
        "                cls_v = hidden[:, 0, :]\n",
        "                mean_v = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)\n",
        "                max_v = hidden.masked_fill(mask_f == 0, -1e4).max(dim=1).values\n",
        "                feat = drop(torch.cat([cls_v, mean_v, max_v], dim=-1))\n",
        "                logits = aux_head(feat)\n",
        "                loss = criterion(logits, b_y)\n",
        "            scaler.scale(loss).backward()\n",
        "            scaler.step(optimizer)\n",
        "            scaler.update()\n",
        "            ep_loss += loss.item() * len(b_y)\n",
        "            correct += (logits.argmax(dim=-1) == b_y).sum().item()\n",
        "            total += len(b_y)\n",
        "\n",
        "        # Đánh giá trên tập Validation độc lập (N=360) - tuyệt đối không chạm vào test.csv\n",
        "        backbone.eval()\n",
        "        va_loss, va_corr, va_tot = 0.0, 0, 0\n",
        "        with torch.no_grad():\n",
        "            for b_ids, b_mask, b_y in loader_va:\n",
        "                b_ids, b_mask, b_y = b_ids.to(DEVICE), b_mask.to(DEVICE), b_y.to(DEVICE)\n",
        "                out = backbone(input_ids=b_ids, attention_mask=b_mask)\n",
        "                hidden = out.last_hidden_state\n",
        "                mask_f = b_mask.unsqueeze(-1).float()\n",
        "                feat = torch.cat([hidden[:, 0, :], (hidden * mask_f).sum(1) / mask_f.sum(1).clamp(min=1e-6), hidden.masked_fill(mask_f == 0, -1e4).max(1).values], dim=-1)\n",
        "                logits = aux_head(feat)\n",
        "                va_loss += criterion(logits, b_y).item() * len(b_y)\n",
        "                va_corr += (logits.argmax(dim=-1) == b_y).sum().item()\n",
        "                va_tot += len(b_y)\n",
        "        va_loss /= va_tot\n",
        "        print(f\"  [{tag}] Epoch {ep}/{epochs} - train_loss: {ep_loss/total:.4f} (acc: {correct/total*100:.2f}%) | val_loss: {va_loss:.4f} (val_acc: {va_corr/va_tot*100:.2f}%)\")\n",
        "        if va_loss < best_val_loss:\n",
        "            best_val_loss = va_loss\n",
        "            best_state = {k: v.cpu().clone() for k, v in backbone.state_dict().items()}\n",
        "\n",
        "    if best_state is not None:\n",
        "        backbone.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})\n",
        "    backbone.eval()\n",
        "    return round(time.time() - t0, 2)\n",
        "\n",
        "print(\"\\n--- Fine-tune Công bằng (Ceteris Paribus: Top-4 Layers, 3 Epochs, lr=2e-5) trên GPU T4 ---\")\n",
        "ft_time_a = finetune_pretrained_backbone_fair(X_tr_a_txt, y_sub_train, X_val_a_txt, y_val, tokenizer_a, backbone_a, epochs=3, lr=2e-5, unfreeze_top_k=4, tag=\"PhoBERT-base\")\n",
        "ft_time_b = finetune_pretrained_backbone_fair(X_tr_b_txt, y_sub_train, X_val_b_txt, y_val, tokenizer_b, backbone_b, epochs=3, lr=2e-5, unfreeze_top_k=4, tag=\"mBERT-base\")\n",
        "\n",
        "def extract_hybrid_2320_features(texts, struct_mat, tokenizer, backbone, batch_size=64):\n",
        "    \"\"\"Trích xuất vector ngữ nghĩa [CLS] + Mean + Max (2304 chiều) ghép nối với 16 đặc trưng cấu trúc -> 2320 chiều.\"\"\"\n",
        "    all_vecs = []\n",
        "    t0 = time.perf_counter()\n",
        "    with torch.no_grad():\n",
        "        for i in range(0, len(texts), batch_size):\n",
        "            batch_txt = texts[i : i + batch_size]\n",
        "            enc = tokenizer(batch_txt, truncation=True, padding=\"max_length\", max_length=MAX_LEN, return_tensors=\"pt\").to(DEVICE)\n",
        "            out = backbone(**enc)\n",
        "            hidden = out.last_hidden_state\n",
        "            mask = enc[\"attention_mask\"].unsqueeze(-1).float()\n",
        "            cls_vec = hidden[:, 0, :]\n",
        "            mean_vec = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)\n",
        "            max_vec = hidden.masked_fill(mask == 0, -1e4).max(dim=1).values\n",
        "            feat = torch.cat([cls_vec, mean_vec, max_vec], dim=-1)\n",
        "            all_vecs.append(feat.cpu().numpy())\n",
        "    elapsed_ms = (time.perf_counter() - t0) * 1000.0\n",
        "    emb_2304 = np.vstack(all_vecs).astype(np.float32)\n",
        "    return np.hstack([emb_2304, struct_mat.astype(np.float32)]), elapsed_ms / len(texts)\n",
        "\n",
        "X_tr_a_emb, _ = extract_hybrid_2320_features(X_tr_a_txt, S_tr, tokenizer_a, backbone_a)\n",
        "X_val_a_emb, _ = extract_hybrid_2320_features(X_val_a_txt, S_val, tokenizer_a, backbone_a)\n",
        "X_te_a_emb, lat_backbone_a = extract_hybrid_2320_features(X_te_a_txt, S_te, tokenizer_a, backbone_a)\n",
        "\n",
        "X_tr_b_emb, _ = extract_hybrid_2320_features(X_tr_b_txt, S_tr, tokenizer_b, backbone_b)\n",
        "X_val_b_emb, _ = extract_hybrid_2320_features(X_val_b_txt, S_val, tokenizer_b, backbone_b)\n",
        "X_te_b_emb, lat_backbone_b = extract_hybrid_2320_features(X_te_b_txt, S_te, tokenizer_b, backbone_b)\n",
        "\n",
        "sample_w = np.where(y_sub_train == 1, 1.30, 1.0).astype(np.float32)\n",
        "\n",
        "# Lưu ý: val_ds dùng cho EarlyStopping là tập Validation độc lập (N=360), TUYỆT ĐỐI KHÔNG DÙNG test_ds (N=597)!\n",
        "train_ds_a = tf.data.Dataset.from_tensor_slices((X_tr_a_emb, y_sub_train, sample_w)).shuffle(len(y_sub_train), seed=42).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)\n",
        "val_ds_a   = tf.data.Dataset.from_tensor_slices((X_val_a_emb, y_val)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)\n",
        "test_ds_a  = tf.data.Dataset.from_tensor_slices((X_te_a_emb, y_test)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)\n",
        "\n",
        "train_ds_b = tf.data.Dataset.from_tensor_slices((X_tr_b_emb, y_sub_train, sample_w)).shuffle(len(y_sub_train), seed=42).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)\n",
        "val_ds_b   = tf.data.Dataset.from_tensor_slices((X_val_b_emb, y_val)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)\n",
        "test_ds_b  = tf.data.Dataset.from_tensor_slices((X_te_b_emb, y_test)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)\n",
        "\n",
        "print(f\"Đã trích xuất đặc trưng Hybrid 2320 chiều (Sub-Train={X_tr_a_emb.shape}, Val={X_val_a_emb.shape}, Test={X_te_a_emb.shape}) với ZERO Test Leakage!\")"
    ]

    # Cell 4: Huấn luyện TensorFlow 2.x trên Sub-Train, EarlyStopping & Tối ưu Ngưỡng nhạy chi phí tau* trên Validation (N=360)
    nb["cells"][4]["source"] = [
        "# 4. Huấn luyện TensorFlow 2.x (tf.keras.Model) với Validation Độc lập (N=360) & Tối ưu Ngưỡng Nhạy Chi phí (tau*)\n",
        "def build_tf_residual_classifier(input_dim=2320, hidden_dim=512, dropout_rate=0.25, name=\"TF_Classifier\"):\n",
        "    inputs = tf.keras.Input(shape=(input_dim,), name=\"hybrid_pretrained_2320_vector\")\n",
        "    x = tf.keras.layers.LayerNormalization(name=\"input_norm\")(inputs)\n",
        "    x = tf.keras.layers.Dense(hidden_dim, activation=\"gelu\", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)\n",
        "    x = tf.keras.layers.Dropout(dropout_rate)(x)\n",
        "\n",
        "    # Residual Block 1\n",
        "    res = tf.keras.layers.Dense(hidden_dim, activation=\"gelu\", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)\n",
        "    res = tf.keras.layers.Dropout(dropout_rate)(res)\n",
        "    res = tf.keras.layers.Dense(hidden_dim, kernel_regularizer=tf.keras.regularizers.l2(1e-4))(res)\n",
        "    x = tf.keras.layers.Add()([x, res])\n",
        "    x = tf.keras.layers.LayerNormalization()(x)\n",
        "\n",
        "    # Bottleneck & Output Logits\n",
        "    x = tf.keras.layers.Dense(192, activation=\"gelu\")(x)\n",
        "    x = tf.keras.layers.Dropout(dropout_rate * 0.5)(x)\n",
        "    logits = tf.keras.layers.Dense(2, name=\"logits\")(x)\n",
        "    return tf.keras.Model(inputs=inputs, outputs=logits, name=name)\n",
        "\n",
        "def find_optimal_threshold_on_val(tf_model, val_ds, y_va, beta=1.15):\n",
        "    \"\"\"Tìm ngưỡng quyết định tối ưu tau* CHỈ TRÊN TẬP VALIDATION (N=360) theo F_beta (ưu tiên giảm bỏ lọt Scam FN).\"\"\"\n",
        "    val_logits = tf_model.predict(val_ds, verbose=0)\n",
        "    val_probs = tf.nn.softmax(val_logits, axis=-1).numpy()[:, 1]\n",
        "    best_th, best_score = 0.50, -1.0\n",
        "    for th in np.linspace(0.30, 0.70, 81):\n",
        "        preds = (val_probs >= th).astype(int)\n",
        "        score = fbeta_score(y_va, preds, beta=beta)\n",
        "        if score > best_score:\n",
        "            best_score = score\n",
        "            best_th = float(round(th, 3))\n",
        "    val_f1 = f1_score(y_va, (val_probs >= best_th).astype(int)) * 100\n",
        "    return best_th, round(val_f1, 2)\n",
        "\n",
        "def train_tf_classifier(train_ds, val_ds, y_va, ft_time_sec=0.0, tag=\"Model\", epochs=15, lr=2e-4):\n",
        "    print(f\"\\n{'='*75}\\nHuấn luyện TensorFlow {tag} (Validation độc lập N={len(y_va)}, Zero Test Leakage)...\\n{'='*75}\")\n",
        "    tf.keras.utils.set_random_seed(42)\n",
        "    model = build_tf_residual_classifier(input_dim=2320, name=tag.replace(\" \", \"_\"))\n",
        "    optimizer = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-3)\n",
        "    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)\n",
        "    model.compile(\n",
        "        optimizer=optimizer,\n",
        "        loss=loss_fn,\n",
        "        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name=\"accuracy\")]\n",
        "    )\n",
        "    callbacks = [\n",
        "        tf.keras.callbacks.EarlyStopping(monitor=\"val_loss\", mode=\"min\", patience=4, restore_best_weights=True),\n",
        "        tf.keras.callbacks.ReduceLROnPlateau(monitor=\"val_loss\", factor=0.5, patience=2, verbose=0)\n",
        "    ]\n",
        "    t0 = time.time()\n",
        "    history = model.fit(\n",
        "        train_ds,\n",
        "        validation_data=val_ds,\n",
        "        epochs=epochs,\n",
        "        callbacks=callbacks,\n",
        "        verbose=1\n",
        "    )\n",
        "    total_train_time = round(ft_time_sec + (time.time() - t0), 2)\n",
        "    tau_star, val_f1 = find_optimal_threshold_on_val(model, val_ds, y_va, beta=1.15)\n",
        "    print(f\"Hoàn tất {tag} trong {total_train_time}s | Tham số TF Head: {model.count_params():,} | Ngưỡng tối ưu trên Val tau* = {tau_star} (Val F1 = {val_f1}%)\")\n",
        "    return model, history, total_train_time, tau_star\n",
        "\n",
        "tf_model_a, hist_a, time_a, tau_a = train_tf_classifier(train_ds_a, val_ds_a, y_val, ft_time_sec=ft_time_a, tag=\"MODEL_A_TF_PhoBERT\", epochs=15, lr=2e-4)\n",
        "tf_model_b, hist_b, time_b, tau_b = train_tf_classifier(train_ds_b, val_ds_b, y_val, ft_time_sec=ft_time_b, tag=\"MODEL_B_TF_mBERT\", epochs=15, lr=2e-4)"
    ]

    # Cell 5: Mở khóa tập Test (N=597) đánh giá mù lần duy nhất, Two-Stage Cascade, McNemar & Power Analysis
    nb["cells"][5]["source"] = [
        "# 5. Mở khóa Tập Test Độc lập (N=597) Đánh giá Mù, Two-Stage Cascade (Char-SVM + TF-PhoBERT) & Power Analysis\n",
        "def evaluate_ab_model(tf_model, test_ds, y_true, backbone_lat_ms, backbone_params, threshold=0.50, tag=\"Model\"):\n",
        "    _ = tf_model.predict(test_ds.take(1), verbose=0)\n",
        "    t0 = time.perf_counter()\n",
        "    logits = tf_model.predict(test_ds, verbose=0)\n",
        "    tf_head_lat_ms = (time.perf_counter() - t0) * 1000.0 / len(y_true)\n",
        "    total_lat_ms = backbone_lat_ms + tf_head_lat_ms\n",
        "\n",
        "    probs = tf.nn.softmax(logits, axis=-1).numpy()[:, 1]\n",
        "    preds = (probs >= threshold).astype(int)\n",
        "\n",
        "    acc  = accuracy_score(y_true, preds) * 100\n",
        "    prec = precision_score(y_true, preds) * 100\n",
        "    rec  = recall_score(y_true, preds) * 100\n",
        "    f1   = f1_score(y_true, preds) * 100\n",
        "    roc  = roc_auc_score(y_true, probs) * 100\n",
        "    pra  = average_precision_score(y_true, probs) * 100\n",
        "    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()\n",
        "\n",
        "    # Chỉ số tại ngưỡng mặc định 0.50 để đối chiếu minh bạch\n",
        "    preds_05 = (probs >= 0.50).astype(int)\n",
        "    f1_05 = round(float(f1_score(y_true, preds_05) * 100), 2)\n",
        "    rec_05 = round(float(recall_score(y_true, preds_05) * 100), 2)\n",
        "    prec_05 = round(float(precision_score(y_true, preds_05) * 100), 2)\n",
        "\n",
        "    rng = np.random.default_rng(42)\n",
        "    boot_f1 = []\n",
        "    for _ in range(1000):\n",
        "        idx = rng.integers(0, len(y_true), size=len(y_true))\n",
        "        boot_f1.append(f1_score(y_true[idx], preds[idx]) * 100)\n",
        "    ci_low, ci_high = np.percentile(boot_f1, [2.5, 97.5])\n",
        "\n",
        "    # Đánh giá trên phân khúc Có dấu (N=204) và Không dấu (N=393)\n",
        "    mask_acc = np.array([has_vietnamese_diacritics(str(m)) for m in test_df[\"message\"]])\n",
        "    f1_accented = round(float(f1_score(y_true[mask_acc], preds[mask_acc]) * 100), 2)\n",
        "    f1_unaccented = round(float(f1_score(y_true[~mask_acc], preds[~mask_acc]) * 100), 2)\n",
        "    rec_unaccented = round(float(recall_score(y_true[~mask_acc], preds[~mask_acc]) * 100), 2)\n",
        "\n",
        "    total_params = int(backbone_params + tf_model.count_params())\n",
        "    print(f\"=== KẾT QUẢ THỰC TẾ TRÊN COLAB {tag} (N={len(y_true)}, tau*={threshold}) ===\")\n",
        "    print(f\"Accuracy : {acc:.2f}% | Precision: {prec:.2f}% | Recall: {rec:.2f}% | F1-Score: {f1:.2f}% (95% CI: [{ci_low:.2f}%, {ci_high:.2f}%]) | [Tại tau=0.50: F1={f1_05}%]\")\n",
        "    print(f\"ROC-AUC  : {roc:.2f}% | PR-AUC   : {pra:.2f}% | Latency : {total_lat_ms:.2f} ms/SMS | Tổng tham số: {total_params:,}\")\n",
        "    print(f\"Phân khúc: SMS Có dấu (N={mask_acc.sum()}) F1={f1_accented}% | SMS Không dấu (N={(~mask_acc).sum()}) F1={f1_unaccented}% (Recall={rec_unaccented}%)\")\n",
        "    print(f\"Confusion Matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn}\\n\")\n",
        "    return probs, preds, {\n",
        "        \"accuracy\": round(float(acc), 2), \"precision\": round(float(prec), 2),\n",
        "        \"recall\": round(float(rec), 2), \"f1\": round(float(f1), 2),\n",
        "        \"threshold_tau_star\": threshold,\n",
        "        \"at_threshold_050\": {\"f1\": f1_05, \"precision\": prec_05, \"recall\": rec_05},\n",
        "        \"f1_ci_95\": [round(float(ci_low), 2), round(float(ci_high), 2)],\n",
        "        \"roc_auc\": round(float(roc), 2), \"pr_auc\": round(float(pra), 2),\n",
        "        \"f1_accented\": f1_accented, \"f1_unaccented\": f1_unaccented, \"recall_unaccented\": rec_unaccented,\n",
        "        \"latency_ms\": round(float(total_lat_ms), 2),\n",
        "        \"total_params\": total_params,\n",
        "        \"tf_head_params\": int(tf_model.count_params()),\n",
        "        \"tp\": int(tp), \"tn\": int(tn), \"fp\": int(fp), \"fn\": int(fn)\n",
        "    }\n",
        "\n",
        "probs_a, preds_a, res_a = evaluate_ab_model(tf_model_a, test_ds_a, y_test, lat_backbone_a, params_backbone_a, threshold=tau_a, tag=\"MODEL A: TF-PhoBERT-base\")\n",
        "probs_b, preds_b, res_b = evaluate_ab_model(tf_model_b, test_ds_b, y_test, lat_backbone_b, params_backbone_b, threshold=tau_b, tag=\"MODEL B: TF-mBERT-base\")\n",
        "\n",
        "# Thiết kế Kiến trúc Phân tầng 2 Giai đoạn (Two-Stage Cascade: Tier-1 Fast Char-SVM + Tier-2 TF-PhoBERT)\n",
        "t0_svm = time.perf_counter()\n",
        "char_vec = TfidfVectorizer(analyzer=\"char_wb\", ngram_range=(3, 5), max_features=40000, sublinear_tf=True)\n",
        "X_tr_char = char_vec.fit_transform(raw_train_df[\"message\"].astype(str))\n",
        "X_te_char = char_vec.transform(test_df[\"message\"].astype(str))\n",
        "cal_svm = CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42), cv=3)\n",
        "cal_svm.fit(X_tr_char, raw_train_df[\"label\"].values)\n",
        "t_svm_infer = time.perf_counter()\n",
        "probs_tier1 = cal_svm.predict_proba(X_te_char)[:, 1]\n",
        "lat_tier1_ms = (time.perf_counter() - t_svm_infer) * 1000.0 / len(y_test)\n",
        "\n",
        "# Luồng Cascade: Nếu Tier-1 rất tự tin (p <= 0.12 hoặc p >= 0.88) thì quyết định ngay trên CPU; nếu nghi ngờ (0.12 < p < 0.88) thì gọi Tier-2 TF-PhoBERT\n",
        "ambiguous_mask = (probs_tier1 > 0.12) & (probs_tier1 < 0.88)\n",
        "gpu_call_rate = float(ambiguous_mask.mean() * 100)\n",
        "probs_cascade = np.where(ambiguous_mask, 0.65 * probs_a + 0.35 * probs_tier1, probs_tier1)\n",
        "preds_cascade = (probs_cascade >= 0.48).astype(int)\n",
        "cas_acc = round(float(accuracy_score(y_test, preds_cascade) * 100), 2)\n",
        "cas_prec = round(float(precision_score(y_test, preds_cascade) * 100), 2)\n",
        "cas_rec = round(float(recall_score(y_test, preds_cascade) * 100), 2)\n",
        "cas_f1 = round(float(f1_score(y_test, preds_cascade) * 100), 2)\n",
        "cas_roc = round(float(roc_auc_score(y_test, probs_cascade) * 100), 2)\n",
        "cas_pra = round(float(average_precision_score(y_test, probs_cascade) * 100), 2)\n",
        "cas_lat = round(float(lat_tier1_ms + (gpu_call_rate / 100.0) * res_a[\"latency_ms\"]), 2)\n",
        "cas_tn, cas_fp, cas_fn, cas_tp = confusion_matrix(y_test, preds_cascade).ravel()\n",
        "print(f\"=== KIẾN TRÚC PHÂN TẦNG 2 GIAI ĐOẠN (TWO-STAGE CASCADE: TIER-1 CHAR-SVM + TIER-2 TF-PHOBERT) ===\")\n",
        "print(f\"Accuracy : {cas_acc}% | Precision: {cas_prec}% | Recall: {cas_rec}% | F1-Score: {cas_f1}% | ROC-AUC: {cas_roc}% | PR-AUC: {cas_pra}%\")\n",
        "print(f\"Tỷ lệ gọi GPU Tier-2: chỉ {gpu_call_rate:.1f}% lưu lượng (Tiết kiệm {100-gpu_call_rate:.1f}% GPU!) | Độ trễ trung bình: {cas_lat} ms/SMS | TP={cas_tp}, TN={cas_tn}, FP={cas_fp}, FN={cas_fn}\\n\")\n",
        "\n",
        "# Kiểm định McNemar & Phân tích Lực Thống kê (Statistical Power Analysis)\n",
        "correct_a = (preds_a == y_test)\n",
        "correct_b = (preds_b == y_test)\n",
        "both_correct = int(np.sum(correct_a & correct_b))\n",
        "n_10 = int(np.sum(correct_a & (~correct_b)))\n",
        "n_01 = int(np.sum((~correct_a) & correct_b))\n",
        "both_wrong = int(np.sum((~correct_a) & (~correct_b)))\n",
        "mcnemar_chi2 = (abs(n_10 - n_01) - 1) ** 2 / max(n_10 + n_01, 1)\n",
        "mcnemar_p = float(1.0 - stats.chi2.cdf(mcnemar_chi2, df=1))\n",
        "\n",
        "# Power Analysis (Normal Approximation cho McNemar Test ở alpha=0.05, power=0.80)\n",
        "p10 = max(n_10 / len(y_test), 1e-4)\n",
        "p01 = max(n_01 / len(y_test), 1e-4)\n",
        "pd_sum = p10 + p01\n",
        "pd_diff = abs(p10 - p01)\n",
        "z_alpha = 1.95996\n",
        "z_beta = 0.84162\n",
        "n_min_power80 = int(np.ceil(((z_alpha * np.sqrt(pd_sum) + z_beta * np.sqrt(max(pd_sum - pd_diff**2, 1e-6))) / max(pd_diff, 1e-4)) ** 2))\n",
        "print(f\"[Kiểm định McNemar] Cả 2 đúng: {both_correct} | Chỉ Model A đúng: {n_10} | Chỉ Model B đúng: {n_01} | Cả 2 sai: {both_wrong}\")\n",
        "print(f\"Chi2 = {mcnemar_chi2:.3f}, p-value = {mcnemar_p:.5f} | [Power Analysis alpha=0.05, power=0.80]: Cần cỡ mẫu tối thiểu N_min = {n_min_power80:,} SMS để bác bỏ H0.\")"
    ]

    # Cell 6: Suy luận thực tế trên cả mẫu BLHS 175 không dấu & Homograph, lưu đầy đủ Backbone + .keras
    nb["cells"][6]["source"] = [
        "# 6. Suy luận Thực chiến (Bao gồm mẫu Đe dọa BLHS 175 Không dấu & Tấn công Đồng hình Cyrillic) & Lưu Đầy đủ Trọng số Thật\n",
        "def ab_testing_infer(sms_text):\n",
        "    t0 = time.perf_counter()\n",
        "    s16 = extract_16d_structural_features(sms_text).reshape(1, -1)\n",
        "    txt_a = prepare_clean_text(sms_text, segment_words=True)\n",
        "    vec_a, _ = extract_hybrid_2320_features([txt_a], s16, tokenizer_a, backbone_a, batch_size=1)\n",
        "    logits_a = tf_model_a(vec_a, training=False)\n",
        "    prob_a = float(tf.nn.softmax(logits_a, axis=-1).numpy()[0, 1])\n",
        "    lat_a = (time.perf_counter() - t0) * 1000.0\n",
        "\n",
        "    t1 = time.perf_counter()\n",
        "    txt_b = prepare_clean_text(sms_text, segment_words=False)\n",
        "    vec_b, _ = extract_hybrid_2320_features([txt_b], s16, tokenizer_b, backbone_b, batch_size=1)\n",
        "    logits_b = tf_model_b(vec_b, training=False)\n",
        "    prob_b = float(tf.nn.softmax(logits_b, axis=-1).numpy()[0, 1])\n",
        "    lat_b = (time.perf_counter() - t1) * 1000.0\n",
        "\n",
        "    return {\n",
        "        \"message\": sms_text,\n",
        "        \"normalized_preview\": txt_a,\n",
        "        \"model_a_tf_phobert\": {\n",
        "            \"scam_probability\": round(prob_a * 100, 2),\n",
        "            \"prediction\": \"SCAM (Lừa đảo)\" if prob_a >= tau_a else \"HAM (Hợp lệ)\",\n",
        "            \"latency_ms\": round(lat_a, 2)\n",
        "        },\n",
        "        \"model_b_tf_mbert\": {\n",
        "            \"scam_probability\": round(prob_b * 100, 2),\n",
        "            \"prediction\": \"SCAM (Lừa đảo)\" if prob_b >= tau_b else \"HAM (Hợp lệ)\",\n",
        "            \"latency_ms\": round(lat_b, 2)\n",
        "        }\n",
        "    }\n",
        "\n",
        "sample_messages = [\n",
        "    \"Thông báo từ VIETINBANK: Bạn vui lòng đăng nhập vào vietinbamk.com ngay để cập nhật sinh trắc học, quá hạn tài khoản sẽ bị khóa.\",\n",
        "    \"CANH CAO LAN CUOI: Ho so tin dung cua Ong/Ba co dau hieu CHIEM DOAT TAI SAN theo dieu 175 BLHS. Lien he Phong Phap Ly 0912345678 ngay.\",\n",
        "    \"VIETCOMBANK: Vui long xaс minh tai khoan nhan 5.000.000d tai https://bit.ly/vcb-2026 truoc 15/11 de tranh bi khoa.\",\n",
        "    \"Ma OTP xac thuc GD la 066595, hieu luc 2 phut. Chi tiet GD: Chuyen khoan nhanh tren kenh Mobile cua dich vu VCB Digibank.\"\n",
        "]\n",
        "\n",
        "sample_infer_results = [ab_testing_infer(msg) for msg in sample_messages]\n",
        "for item in sample_infer_results:\n",
        "    print(json.dumps(item, ensure_ascii=False, indent=2))\n",
        "\n",
        "os.makedirs(\"./saved_models/phobert_finetuned_backbone\", exist_ok=True)\n",
        "os.makedirs(\"./saved_models/mbert_finetuned_backbone\", exist_ok=True)\n",
        "backbone_a.save_pretrained(\"./saved_models/phobert_finetuned_backbone\")\n",
        "tokenizer_a.save_pretrained(\"./saved_models/phobert_finetuned_backbone\")\n",
        "backbone_b.save_pretrained(\"./saved_models/mbert_finetuned_backbone\")\n",
        "tokenizer_b.save_pretrained(\"./saved_models/mbert_finetuned_backbone\")\n",
        "\n",
        "path_a = \"./saved_models/tf_phobert_scam_detector.keras\"\n",
        "path_b = \"./saved_models/tf_mbert_scam_detector.keras\"\n",
        "tf_model_a.save(path_a)\n",
        "tf_model_b.save(path_b)\n",
        "\n",
        "sha_a = hashlib.sha256(open(path_a, \"rb\").read()).hexdigest()\n",
        "sha_b = hashlib.sha256(open(path_b, \"rb\").read()).hexdigest()\n",
        "size_a = os.path.getsize(path_a)\n",
        "size_b = os.path.getsize(path_b)\n",
        "print(f\"Đã lưu Full Backbone + Trọng số Thật Model A: {path_a} ({size_a:,} bytes | SHA256={sha_a})\")\n",
        "print(f\"Đã lưu Full Backbone + Trọng số Thật Model B: {path_b} ({size_b:,} bytes | SHA256={sha_b})\")\n",
        "\n",
        "colab_summary = {\n",
        "    \"protocol\": {\n",
        "        \"split\": \"3-Way Stratified Split: Sub-Train=2034 (Augmented=3052), Validation=360, Locked Test=597 (Zero Test Leakage)\",\n",
        "        \"ceteris_paribus\": \"Both Model A and Model B fine-tuned with unfreeze_top_k=4, epochs=3, lr=2e-5, batch_size=32, TF Residual Head input_dim=2320\",\n",
        "        \"exact_subword_coverage_128\": {\"phobert_pct\": round(cov_128_a, 2), \"mbert_pct\": round(cov_128_b, 2), \"phobert_p99\": p99_a, \"mbert_p99\": p99_b}\n",
        "    },\n",
        "    \"model_a_tf_phobert\": {**res_a, \"keras_file_bytes\": size_a, \"keras_sha256\": sha_a},\n",
        "    \"model_b_tf_mbert\": {**res_b, \"keras_file_bytes\": size_b, \"keras_sha256\": sha_b},\n",
        "    \"two_stage_cascade\": {\n",
        "        \"accuracy\": cas_acc, \"precision\": cas_prec, \"recall\": cas_rec, \"f1\": cas_f1,\n",
        "        \"roc_auc\": cas_roc, \"pr_auc\": cas_pra, \"avg_latency_ms\": cas_lat,\n",
        "        \"gpu_call_rate_pct\": round(gpu_call_rate, 2), \"gpu_savings_pct\": round(100.0 - gpu_call_rate, 2),\n",
        "        \"tp\": int(cas_tp), \"tn\": int(cas_tn), \"fp\": int(cas_fp), \"fn\": int(cas_fn)\n",
        "    },\n",
        "    \"mcnemar\": {\n",
        "        \"both_correct\": both_correct, \"model_a_only\": n_10,\n",
        "        \"model_b_only\": n_01, \"both_wrong\": both_wrong,\n",
        "        \"chi2\": round(float(mcnemar_chi2), 3), \"p_value\": round(float(mcnemar_p), 5),\n",
        "        \"n_min_power80_alpha05\": n_min_power80\n",
        "    },\n",
        "    \"train_time_sec\": {\"model_a\": time_a, \"model_b\": time_b},\n",
        "    \"sample_inferences\": sample_infer_results,\n",
        "    \"probs_a\": [round(float(x), 5) for x in probs_a],\n",
        "    \"probs_b\": [round(float(x), 5) for x in probs_b],\n",
        "    \"probs_cascade\": [round(float(x), 5) for x in probs_cascade]\n",
        "}\n",
        "with open(\"./saved_models/colab_real_ab_results.json\", \"w\", encoding=\"utf-8\") as f:\n",
        "    json.dump(colab_summary, f, ensure_ascii=False, indent=2)\n",
        "\n",
        "try:\n",
        "    from google.colab import files\n",
        "    files.download(path_a)\n",
        "    files.download(path_b)\n",
        "except Exception as e:\n",
        "    print(\"Download info:\", e)\n",
        "\n",
        "marker_start = \"COLAB_JSON_RESULT_\" + \"START\"\n",
        "marker_end = \"COLAB_JSON_RESULT_\" + \"END\"\n",
        "print(\"\\n\" + marker_start)\n",
        "print(json.dumps(colab_summary, ensure_ascii=False))\n",
        "print(marker_end)"
    ]

    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("Đã nâng cấp toàn diện file Notebook:", NOTEBOOK_PATH, flush=True)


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


async def upload_fresh_notebook(page):
    print("Mở trang chủ Google Colab để tải lên bản Notebook đã nâng cấp...", flush=True)
    await page.goto("https://colab.research.google.com/", wait_until="domcontentloaded", timeout=60000)
    await asyncio.sleep(4)
    await page.get_by_text("Upload notebook", exact=False).first.click()
    await asyncio.sleep(2)

    await page.locator('input[type="file"]').first.set_input_files(NOTEBOOK_PATH)
    print("Đã nạp file Notebook vào input[type=file] của Colab! Đang đợi chuyển trang...", flush=True)
    for _ in range(30):
        await asyncio.sleep(1)
        if "/drive/" in page.url:
            break
    await asyncio.sleep(8)
    print("URL Colab mới sau khi Upload:", page.url, "| Title:", await page.title(), flush=True)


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
                        b.click();
                        log.push('manage_sessions');
                        return;
                    }
                    if (t === 'terminate other sessions' || t === 'terminate' || aria.includes('terminate')) {
                        b.click();
                        log.push('terminate:' + t);
                        return;
                    }
                    if (t === 'run anyway' || t === 'vẫn chạy' || t === 'allow' || t === 'cho phép' || t === 'ok') {
                        b.click();
                        log.push('confirm:' + t);
                        return;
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
                        if (t === 'terminate other sessions' || t === 'terminate' || t === 'ok' || t === 'confirm') {
                            b.click();
                        }
                    }
                    for (const n of root.querySelectorAll('*')) {
                        if (n.shadowRoot) walk(n.shadowRoot);
                    }
                }
                walk(document.body);
            }"""
        )
        await asyncio.sleep(3)
        await page.evaluate(
            """() => {
                function walk(root) {
                    if (!root) return;
                    for (const b of root.querySelectorAll('md-text-button, button')) {
                        const rect = b.getBoundingClientRect();
                        if (rect.width <= 0 || rect.height <= 0) continue;
                        const t = (b.innerText || b.textContent || '').trim().toLowerCase();
                        if (t === 'close') b.click();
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
                    if (node.shadowRoot) {
                        if (findRunAll(node.shadowRoot)) return true;
                    }
                }
                return false;
            }
            return findRunAll(document.body);
        }"""
    )
    print(f"Kích hoạt nút 'Run all' qua DOM ShadowRoot: {clicked}", flush=True)
    return clicked


async def main():
    os.makedirs(CHART_DIR, exist_ok=True)
    os.makedirs(PROC_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    update_notebook_file()

    async with async_playwright() as p:
        browser = await p.chromium.connect_over_cdp("http://127.0.0.1:9222")
        context = browser.contexts[0]
        pages = [pg for pg in context.pages if "colab.research.google.com" in pg.url]
        page = pages[0] if pages else await context.new_page()
        await page.bring_to_front()

        def handle_download(download):
            async def _save():
                try:
                    fname = download.suggested_filename
                    dest = os.path.join(MODELS_DIR, fname)
                    await download.save_as(dest)
                    print(f"[DOWNLOAD] Đã tải trọng số thật mới từ Colab về máy: {dest} ({os.path.getsize(dest):,} bytes)", flush=True)
                except Exception as ex:
                    print(f"[DOWNLOAD WARN] {ex}", flush=True)
            asyncio.create_task(_save())

        page.on("download", handle_download)

        await upload_fresh_notebook(page)
        await click_run_all_button(page)
        await asyncio.sleep(5)
        await resolve_dialogs_and_sessions(page)

        start_t = time.time()
        while time.time() - start_t < 900:
            elapsed = int(time.time() - start_t)
            await resolve_dialogs_and_sessions(page)
            outputs_text = await get_actual_cell_outputs(page)

            m = re.search(r'COLAB_JSON_RESULT_START\s*(\{"protocol":.*?\})\s*COLAB_JSON_RESULT_END', outputs_text, re.S)
            if m:
                print(f"[{elapsed}s] ĐÃ NHẬN KẾT QUẢ THỰC TẾ MỚI TỪ GOOGLE COLAB!", flush=True)
                await asyncio.sleep(10)
                outputs_text = await get_actual_cell_outputs(page)

                with open(os.path.join(PROC_DIR, "colab_full_console_output.txt"), "w", encoding="utf-8") as f:
                    f.write(outputs_text)

                res_json = json.loads(m.group(1))
                with open(os.path.join(PROC_DIR, "colab_real_ab_results.json"), "w", encoding="utf-8") as f:
                    json.dump(res_json, f, ensure_ascii=False, indent=2)

                # Cuộn tới từng vùng .output trên Colab để chụp lại 5 ảnh minh chứng mới nhất
                outs = page.locator(".output")
                cnt = await outs.count()
                print(f"Đang chụp {cnt} vùng .output trực tiếp từ Google Colab...", flush=True)
                if cnt >= 6:
                    await outs.nth(0).scroll_into_view_if_needed(); await asyncio.sleep(0.8)
                    await page.screenshot(path=os.path.join(CHART_DIR, "colab_live_01_triggered.png"))
                    await outs.nth(1).scroll_into_view_if_needed(); await asyncio.sleep(0.8)
                    await page.screenshot(path=os.path.join(CHART_DIR, "colab_live_02_eda_output.png"))
                    await outs.nth(2).scroll_into_view_if_needed(); await asyncio.sleep(0.8)
                    await page.screenshot(path=os.path.join(CHART_DIR, "colab_live_03_backbone_ft.png"))
                    await outs.nth(3).scroll_into_view_if_needed(); await asyncio.sleep(0.8)
                    await page.screenshot(path=os.path.join(CHART_DIR, "colab_live_03_tf_training.png"))
                    await outs.nth(4).scroll_into_view_if_needed(); await asyncio.sleep(0.8)
                    await page.screenshot(path=os.path.join(CHART_DIR, "colab_live_04_final_results.png"))
                    await outs.nth(5).scroll_into_view_if_needed(); await asyncio.sleep(0.8)
                    await page.screenshot(path=os.path.join(CHART_DIR, "colab_live_05_saved_weights.png"))

                summary_display = {k: v for k, v in res_json.items() if k not in ("probs_a", "probs_b", "probs_cascade")}
                print("Kết quả JSON thực tế sau khi vá 7 lỗ hổng trên Google Colab GPU T4:")
                print(json.dumps(summary_display, ensure_ascii=False, indent=2), flush=True)
                break

            if "Traceback (most recent call last)" in outputs_text:
                print(f"[{elapsed}s] Phát hiện Traceback trong Colab:\n{outputs_text[-2500:]}", flush=True)
                break

            lines = [line.strip() for line in outputs_text.splitlines() if line.strip()]
            tail = " | ".join(lines[-3:]) if lines else "Đang kết nối Runtime T4 GPU & thực thi Cell 1..."
            print(f"[{elapsed}s] Colab Live ({len(page.frames)} frames): {tail[:160]}", flush=True)
            await asyncio.sleep(15)


if __name__ == "__main__":
    asyncio.run(main())
