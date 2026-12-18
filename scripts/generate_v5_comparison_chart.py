#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tạo Biểu đồ Bằng chứng #6: So sánh trực diện v4.0 vs v5.0 (4 Trụ cột Tối ưu hóa Học Sâu)
từ số liệu thực 100% trong `data/processed/colab_v5_optimized_results.json`.
"""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROC_DIR = "/home/quan/ccltai/data/processed"
CHART_DIR = "/home/quan/ccltai/evidence_charts"
ART_DIR = "/home/quan/.gemini/antigravity/brain/d7c3c450-aa8c-4b8e-9211-a3a15278973b"

with open(os.path.join(PROC_DIR, "colab_v5_optimized_results.json"), encoding="utf-8") as f:
    d = json.load(f)

v4 = d["v4_baseline_reference"]
inc = d["incremental_pillar_ablation"]
m_a = d["v5_model_a_phobert"]
m_b = d["v5_model_b_mbert"]
m_e = d["v5_deep_ensemble_ab"]
m_c = d["v5_calibrated_cascade"]

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9

fig, axes = plt.subplots(2, 2, figsize=(16, 11.2), dpi=160)
fig.patch.set_facecolor("#F8FAFC")
fig.suptitle(
    "BẰNG CHỨNG TỐI ƯU HÓA 4 TRỤ CỘT HỌC SÂU: v4.0 (CŨ) vs. v5.0 (SAU TỐI ƯU)\n"
    "Thực nghiệm Google Colab GPU Tesla T4 — Zero Test Leakage trên Locked Test (N = 597)",
    fontsize=14.5, fontweight="bold", color="#0F172A", y=0.98
)

# ------------------------------------------------------------------
# Panel A: Tăng trưởng F1 tổng thể (v4.0 vs v5.0)
# ------------------------------------------------------------------
ax = axes[0, 0]
ax.set_facecolor("#FFFFFF")
labels = ["Model A\n(PhoBERT)", "Model B\n(mBERT)", "Calibrated\nCascade", "Deep Ensemble\n(A + B)"]
f1_v4 = [v4["model_a"]["f1"], v4["model_b"]["f1"], v4["cascade"]["f1"], 0.0]
f1_v5 = [m_a["f1"], m_b["f1"], m_c["f1"], m_e["f1"]]
x = np.arange(len(labels))
w = 0.36
b1 = ax.bar(x[:3] - w/2, f1_v4[:3], width=w, color="#94A3B8", label="v4.0 (Trước tối ưu)")
b2 = ax.bar(x[:3] + w/2, f1_v5[:3], width=w, color="#2563EB", label="v5.0 (Sau 4 trụ cột)")
b3 = ax.bar(x[3], f1_v5[3], width=w, color="#0D9488", label="v5.0 Deep Ensemble (Mới)")

for rect, val in zip(b1, f1_v4[:3]):
    ax.text(rect.get_x() + rect.get_width()/2, val + 0.35, f"{val:.2f}%", ha="center", va="bottom", fontsize=9, color="#475569", fontweight="bold")
for i, (rect, val) in enumerate(zip(b2, f1_v5[:3])):
    delta = val - f1_v4[i]
    ax.text(rect.get_x() + rect.get_width()/2, val + 0.35, f"{val:.2f}%\n({delta:+.2f}%)", ha="center", va="bottom", fontsize=8.8, color="#1D4ED8", fontweight="bold")
ax.text(b3[0].get_x() + b3[0].get_width()/2, f1_v5[3] + 0.35, f"{f1_v5[3]:.2f}%", ha="center", va="bottom", fontsize=9, color="#0F766E", fontweight="bold")

ax.set_ylim(78, 96.5)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
ax.set_ylabel("F1-Score trên Locked Test (%)", fontsize=10, fontweight="bold")
ax.set_title("A. So sánh Trực diện F1-Score: v4.0 vs. v5.0 (Locked Test N=597)", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.legend(loc="lower right", fontsize=8.8, frameon=True)

# ------------------------------------------------------------------
# Panel B: Tăng trưởng từng Trụ cột (Incremental Pillar Ablation - Model A)
# ------------------------------------------------------------------
ax = axes[0, 1]
ax.set_facecolor("#FFFFFF")
step_labels = [
    "v4.0\nBaseline",
    "+P1\nData-Centric\n(16-D)",
    "+P1+P3\n+24-D Domain\nIntel.",
    "+P1+P3+P4\n+LoRA+LLRD\n+R-Drop",
    "Full v5.0\n+P2: 5-Fold\nOOF (A)",
]
s_f1 = [v4["model_a"]["f1"], inc[0]["f1"], inc[1]["f1"], inc[2]["f1"], m_a["f1"]]
s_adv = [v4["model_a"]["adv_f1"], inc[0]["adv_f1"], inc[1]["adv_f1"], inc[2]["adv_f1"], m_a["adv_f1"]]
s_prec = [v4["model_a"]["precision"], inc[0]["precision"], inc[1]["precision"], inc[2]["precision"], m_a["precision"]]
xs = np.arange(len(step_labels))

ax.plot(xs, s_f1, marker="o", linewidth=2.6, markersize=8, color="#2563EB", label="Locked Test F1 (N=597)")
ax.plot(xs, s_adv, marker="s", linewidth=2.2, markersize=7, linestyle="--", color="#D97706", label="Adversarial Paraphrase F1 (N=45)")
ax.plot(xs, s_prec, marker="^", linewidth=2.0, markersize=7, linestyle=":", color="#059669", label="Locked Test Precision")

for i, (f1v, advv) in enumerate(zip(s_f1, s_adv)):
    ax.annotate(f"{f1v:.2f}%", (xs[i], f1v), textcoords="offset points", xytext=(0, -16 if i == 1 else 8), ha="center", fontsize=8.8, fontweight="bold", color="#1D4ED8")
    ax.annotate(f"{advv:.2f}%", (xs[i], advv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#B45309")

ax.set_ylim(70, 101)
ax.set_xticks(xs)
ax.set_xticklabels(step_labels, fontsize=8.5, fontweight="bold")
ax.set_ylabel("Phần trăm (%)", fontsize=10, fontweight="bold")
ax.set_title("B. Đóng góp Tăng dần của 4 Trụ cột (Model A PhoBERT, LoRA -98.96% BB Params)", fontsize=10.8, fontweight="bold", color="#0F172A", pad=10)
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(loc="lower right", fontsize=8.5, frameon=True)

# ------------------------------------------------------------------
# Panel C: Chống Overfitting (Val-Test Gap) & Calibration Error (ECE) — Càng thấp càng tốt
# ------------------------------------------------------------------
ax = axes[1, 0]
ax.set_facecolor("#FFFFFF")
cats = ["Val-Test Gap\nModel A", "Val-Test Gap\nModel B", "ECE Calib.\nModel A", "ECE Calib.\nModel B", "ECE Calib.\nCascade"]
old_vals = [v4["model_a"]["val_test_gap"], v4["model_b"]["val_test_gap"], v4["model_a"]["ece_pct"], v4["model_b"]["ece_pct"], v4["cascade"]["ece_pct"]]
new_vals = [m_a["val_test_gap"], m_b["val_test_gap"], m_a["ece_pct"], m_b["ece_pct"], m_c["ece_pct"]]
xc = np.arange(len(cats))
r1 = ax.bar(xc - w/2, old_vals, width=w, color="#F87171", label="v4.0 (Cũ — Quá khớp / ECE cao)")
r2 = ax.bar(xc + w/2, new_vals, width=w, color="#10B981", label="v5.0 (Mới — Giảm rõ rệt)")

for rect, val in zip(r1, old_vals):
    ax.text(rect.get_x() + rect.get_width()/2, val + 0.25, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.5, color="#B91C1C", fontweight="bold")
for i, (rect, val) in enumerate(zip(r2, new_vals)):
    diff = val - old_vals[i]
    ax.text(rect.get_x() + rect.get_width()/2, val + 0.25, f"{val:.2f}%\n({diff:+.2f}%)", ha="center", va="bottom", fontsize=8.3, color="#047857", fontweight="bold")

ax.set_ylim(0, 12.6)
ax.set_xticks(xc)
ax.set_xticklabels(cats, fontsize=8.8, fontweight="bold")
ax.set_ylabel("Sai số / Khoảng cách (% — Càng thấp càng tốt)", fontsize=9.5, fontweight="bold")
ax.set_title("C. Hiệu quả Chống Quá khớp (Val-Test Gap) & Hiệu chỉnh Xác suất (ECE)", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.legend(loc="upper right", fontsize=8.6, frameon=True)

# ------------------------------------------------------------------
# Panel D: Giảm mạnh Báo động giả (FP) & Bỏ lọt (FN) trên Locked Test (N=597)
# ------------------------------------------------------------------
ax = axes[1, 1]
ax.set_facecolor("#FFFFFF")
err_models = ["Model A\nv4.0", "Model A\nv5.0", "Model B\nv4.0", "Model B\nv5.0", "Cascade\nv4.0", "Cascade\nv5.0"]
fps = [v4["model_a"]["fp"], m_a["fp"], v4["model_b"]["fp"], m_b["fp"], v4["cascade"]["fp"], m_c["fp"]]
fns = [v4["model_a"]["fn"], m_a["fn"], v4["model_b"]["fn"], m_b["fn"], v4["cascade"]["fn"], m_c["fn"]]
xe = np.arange(len(err_models))

p_fp = ax.bar(xe, fps, width=0.52, color=["#FCA5A5", "#3B82F6", "#FCA5A5", "#3B82F6", "#FCA5A5", "#0D9488"], label="False Positive (Báo động giả HAM)")
p_fn = ax.bar(xe, fns, width=0.52, bottom=fps, color=["#DC2626", "#1E3A8A", "#DC2626", "#1E3A8A", "#DC2626", "#115E59"], label="False Negative (Bỏ lọt SCAM)")

for i, (fp, fn) in enumerate(zip(fps, fns)):
    tot = fp + fn
    ax.text(xe[i], fp / 2, f"FP:{fp}", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
    ax.text(xe[i], fp + fn / 2, f"FN:{fn}", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")
    ax.text(xe[i], tot + 0.8, f"Tổng: {tot}", ha="center", va="bottom", fontsize=9, color="#0F172A", fontweight="bold")

ax.set_ylim(0, 56)
ax.set_xticks(xe)
ax.set_xticklabels(err_models, fontsize=9, fontweight="bold")
ax.set_ylabel("Số lượng mẫu dự đoán sai (N=597)", fontsize=9.8, fontweight="bold")
ax.set_title("D. Cắt giảm Tổng Lỗi (FP + FN) & Bảo toàn 83.42% Tiết kiệm GPU (1.37 ms)", fontsize=10.8, fontweight="bold", color="#0F172A", pad=10)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.legend(loc="upper right", fontsize=8.5, frameon=True)

plt.tight_layout(rect=[0, 0.01, 1, 0.94])
out_path = os.path.join(CHART_DIR, "06_bang_chung_toi_uu_hoa_v4_vs_v5.png")
plt.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
plt.close()

# Copy all v5 screenshots + Chart #6 to Artifact Directory
for fname in [
    "06_bang_chung_toi_uu_hoa_v4_vs_v5.png",
    "colab_v5_01_data_24d.png",
    "colab_v5_02_5fold_lora_rdrop.png",
    "colab_v5_03_compare_v4_vs_v5.png",
    "colab_v5_04_weights_onnx_v5.png",
]:
    src = os.path.join(CHART_DIR, fname)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(ART_DIR, fname))

print("Đã tạo & đồng bộ Biểu đồ #6:", out_path)
