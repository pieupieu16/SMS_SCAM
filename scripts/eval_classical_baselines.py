#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đánh giá THỰC TẾ các baseline cổ điển trên cùng tập test.csv (N=597) mà Model A/B dùng trên Colab.
Train trên train.csv (2,394). Kết quả lưu vào data/processed/classical_baselines_test597.json
"""
import csv, json, os, re
from collections import Counter
import numpy as np
import torch
import torch.nn as nn

RAW = "/home/quan/ccltai/data/raw"
OUT = "/home/quan/ccltai/data/processed/classical_baselines_test597.json"


def load(fn):
    with open(os.path.join(RAW, fn), encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return [r["message"].lower() for r in rows], np.array([int(r["label"]) for r in rows])


Xtr_t, ytr = load("train.csv")
Xte_t, yte = load("test.csv")


def tfidf(tok_fn, max_feat):
    tr_tok = [tok_fn(t) for t in Xtr_t]
    te_tok = [tok_fn(t) for t in Xte_t]
    df = Counter()
    for toks in tr_tok:
        df.update(set(toks))
    vocab = {w: i for i, (w, c) in enumerate([x for x in df.most_common(max_feat) if x[1] >= 2])}
    n = len(tr_tok)
    idf = np.zeros(len(vocab), dtype=np.float32)
    for w, i in vocab.items():
        idf[i] = np.log((1 + n) / (1 + df[w])) + 1

    def vec(tok_lists):
        M = np.zeros((len(tok_lists), len(vocab)), dtype=np.float32)
        for r, toks in enumerate(tok_lists):
            for w, c in Counter(t for t in toks if t in vocab).items():
                M[r, vocab[w]] = (1 + np.log(c)) * idf[vocab[w]]
            nr = np.linalg.norm(M[r])
            if nr > 0:
                M[r] /= nr
        return M

    return vec(tr_tok), vec(te_tok)


def metrics(pred):
    tp = int(((pred == 1) & (yte == 1)).sum()); tn = int(((pred == 0) & (yte == 0)).sum())
    fp = int(((pred == 1) & (yte == 0)).sum()); fn = int(((pred == 0) & (yte == 1)).sum())
    acc = (tp + tn) / len(yte) * 100
    p = tp / max(tp + fp, 1) * 100
    r = tp / max(tp + fn, 1) * 100
    f1 = 2 * p * r / max(p + r, 1e-9)
    return {"accuracy": round(acc, 2), "precision": round(p, 2), "recall": round(r, 2), "f1": round(f1, 2),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def linear_hinge(X, y, Xt, C=1.0, epochs=60, seed=42):
    """Linear SVM (squared hinge, L2) huấn luyện bằng full-batch gradient (PyTorch, CPU)."""
    torch.manual_seed(seed)
    Xt_ = torch.from_numpy(X); yt_ = torch.from_numpy((2 * y - 1).astype(np.float32))
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=epochs, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        m = torch.clamp(1 - yt_ * (Xt_ @ w + b), min=0)
        loss = 0.5 * (w @ w) + C * (m ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        return ((torch.from_numpy(Xt) @ w + b) > 0).int().numpy()


def logreg(X, y, Xt, C=10.0, epochs=100):
    Xt_ = torch.from_numpy(X); yt_ = torch.from_numpy(y.astype(np.float32))
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=epochs, line_search_fn="strong_wolfe")
    bce = nn.BCEWithLogitsLoss(reduction="sum")
    def closure():
        opt.zero_grad()
        loss = 0.5 * (w @ w) + C * bce(Xt_ @ w + b, yt_)
        loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        return ((torch.from_numpy(Xt) @ w + b) > 0).int().numpy()


def mlp(X, y, Xt, hidden=256, epochs=15, seed=42):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt_ = torch.from_numpy(X); yt_ = torch.from_numpy(y.astype(np.float32))
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        net.train()
        for i in range(0, len(X), 64):
            idx = perm[i:i + 64]
            opt.zero_grad(); lossf(net(Xt_[idx]).squeeze(-1), yt_[idx]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return (net(torch.from_numpy(Xt)).squeeze(-1) > 0).int().numpy()


def mnb(X, y, Xt, alpha=1.0):
    prior1 = y.mean()
    w1 = X[y == 1].sum(0) + alpha; w1 /= w1.sum()
    w0 = X[y == 0].sum(0) + alpha; w0 /= w0.sum()
    return ((Xt @ np.log(w1) + np.log(prior1)) > (Xt @ np.log(w0) + np.log(1 - prior1))).astype(int)


word_tok = lambda t: re.findall(r"\w+", t)
def char_tok(t):
    s = " " + re.sub(r"\s+", " ", t) + " "
    return [s[i:i + n] for n in (3, 4, 5) for i in range(len(s) - n + 1)]

Xw_tr, Xw_te = tfidf(word_tok, 20000)
Xc_tr, Xc_te = tfidf(char_tok, 40000)
print("Word vocab:", Xw_tr.shape[1], "| Char vocab:", Xc_tr.shape[1])

results = {
    "Multinomial Naive Bayes (Word TF-IDF)": metrics(mnb(Xw_tr, ytr, Xw_te)),
    "Logistic Regression (Word TF-IDF)": metrics(logreg(Xw_tr, ytr, Xw_te)),
    "Linear SVM (Word TF-IDF)": metrics(linear_hinge(Xw_tr, ytr, Xw_te)),
    "MLP (Word TF-IDF)": metrics(mlp(Xw_tr, ytr, Xw_te)),
    "Char (3-5 gram) Linear SVM": metrics(linear_hinge(Xc_tr, ytr, Xc_te)),
}
for k, v in results.items():
    print(f"{k:40s} Acc={v['accuracy']:6.2f}  P={v['precision']:6.2f}  R={v['recall']:6.2f}  F1={v['f1']:6.2f}")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump({"protocol": "train.csv (2,394) -> test.csv (597), cùng split với Colab A/B", "results": results},
              f, ensure_ascii=False, indent=2)
print("Saved:", OUT)
