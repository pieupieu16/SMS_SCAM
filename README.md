# 🛡️ VN-ScamGuard AI — Dịch vụ Phát hiện Tin nhắn Lừa đảo Tiếng Việt & Dashboard A/B Testing

Hệ thống phát hiện tin nhắn lừa đảo tiếng Việt được xây dựng theo phương pháp luận **Evidence-First (Đưa ra bằng chứng thực nghiệm và số liệu thống kê trước khi đề xuất phương pháp)**, kết hợp huấn luyện **Pre-trained Transformer trên TensorFlow 2.x (Google Colab)** và **Dịch vụ API / Dashboard So sánh A/B Testing thời gian thực**.

---

## 🚀 Khởi chạy nhanh Dịch vụ & Dashboard A/B Testing
Dịch vụ FastAPI và giao diện Web Dashboard đang chạy trực tiếp tại cổng `8000`:
```bash
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
- **Web Dashboard trực quan**: `http://localhost:8000`
- **API Suy luận A/B Testing**: `POST http://localhost:8000/api/ab-predict`
- **API Số liệu Thống kê & Benchmark**: `GET http://localhost:8000/api/summary`
- **API Trình duyệt 597 mẫu Test (`test.csv`)**: `GET http://localhost:8000/api/test-samples`
- **API Kho Tài liệu & Minh chứng**: `GET http://localhost:8000/api/references`

---

## 📂 Cấu trúc Dự án & Lưu trữ Tài liệu Minh chứng

- [docs/DANH_MUC_TAI_LIEU_VA_BANG_CHUNG.md](file:///home/quan/ccltai/docs/DANH_MUC_TAI_LIEU_VA_BANG_CHUNG.md): **Bảng tổng hợp toàn bộ tài liệu sử dụng & ghi rõ từng tài liệu làm bằng chứng cho vấn đề gì.**
- `docs/references/`: Lưu trữ toàn văn 5 tài liệu gốc:
  1. [REF_01_AIS_NCA_Vietnam_Scam_Report_2024_2025.md](file:///home/quan/ccltai/docs/references/REF_01_AIS_NCA_Vietnam_Scam_Report_2024_2025.md): Thống kê của Cục ATTT (Bộ TT&TT), Cục A05 (Bộ Công an) & NCA 2024–2025.
  2. [REF_02_Tuan2026_Vietnamese_SMS_Phishing_Dataset_IEEE.md](file:///home/quan/ccltai/docs/references/REF_02_Tuan2026_Vietnamese_SMS_Phishing_Dataset_IEEE.md): Tài liệu Bộ dữ liệu 2,991 SMS thực tế & Benchmark (IEEE Access 2026, `IRB-2026-NLP-0428`, phối hợp *Team Chống Lừa Đảo* 50,000 URLs).
  3. [REF_03_Nguyen2020_PhoBERT_EMNLP_Findings.md](file:///home/quan/ccltai/docs/references/REF_03_Nguyen2020_PhoBERT_EMNLP_Findings.md): Bài báo gốc **PhoBERT** (*EMNLP Findings 2020*) — Bằng chứng chọn **Model A (`vinai/phobert-base`)**.
  4. [REF_04_Conneau2020_XLMR_Devlin2019_mBERT.md](file:///home/quan/ccltai/docs/references/REF_04_Conneau2020_XLMR_Devlin2019_mBERT.md): Bài báo gốc **mBERT** (*NAACL 2019*) & **XLM-R** (*ACL 2020*) — Bằng chứng chọn **Model B (`bert-base-multilingual-cased`)** làm đối trọng A/B Testing.
  5. [REF_05_PTH1993_ISJ_Vietnamese_SMS_Filtering_Benchmarks.md](file:///home/quan/ccltai/docs/references/REF_05_PTH1993_ISJ_Vietnamese_SMS_Filtering_Benchmarks.md): Các nghiên cứu lọc SMS tiếng Việt & Kiểm định thống kê **McNemar's Test** (*Dietterich, MIT Press 1998*).
- `evidence_charts/`: Bộ ảnh chụp xác thực trực tiếp từ **Google Colab GPU T4** (`colab_live_02_eda_output.png` → `colab_live_05_saved_weights.png`), ảnh chụp **Terminal xác thực** (`terminal_live_verification.png`) và 4 biểu đồ tổng hợp đồng bộ 100% từ JSON thực nghiệm.
- `data/processed/saved_models/`: Trọng số thật TensorFlow 2.x tải trực tiếp từ Google Colab (`tf_phobert_scam_detector.keras` — `21.78 MB`, SHA256 `5ce21477...` và `tf_mbert_scam_detector.keras` — `21.78 MB`, SHA256 `462bed0b...`).
- [notebooks/VN_Scam_SMS_Detection_TF_Colab_AB_Testing.ipynb](file:///home/quan/ccltai/notebooks/VN_Scam_SMS_Detection_TF_Colab_AB_Testing.ipynb): Notebook Google Colab đã chạy thực tế trên GPU T4 (Fine-tune Pre-trained Backbones `vinai/phobert-base` & `bert-base-multilingual-cased` + TensorFlow 2.x `tf.keras.Model`, `tf.data.Dataset`, `tf.keras.optimizers.AdamW`).
- [scripts/eval_classical_baselines.py](file:///home/quan/ccltai/scripts/eval_classical_baselines.py) & [scripts/run_experiments_and_generate_evidence.py](file:///home/quan/ccltai/scripts/run_experiments_and_generate_evidence.py): Script đánh giá thực tế các baseline cổ điển trên cùng `test.csv (N=597)` và đồng bộ dữ liệu thực nghiệm với Google Colab.
- [app/main.py](file:///home/quan/ccltai/app/main.py) & [app/static/index.html](file:///home/quan/ccltai/app/static/index.html): Dịch vụ Backend FastAPI & Giao diện Web Dashboard A/B Testing.
# SMS_SCAM
# SMS_SCAM
