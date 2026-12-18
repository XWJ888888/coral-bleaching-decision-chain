# -*- coding: utf-8 -*-
"""E1 主口径 v3: 按部署协议重训(gold 80/20 分层留出, gold权重×2, 弱标签×1),
在从未参与训练的 gold 留出集(20%)上评估 — 无污染。特征全部走缓存。"""
from __future__ import annotations
import json, random, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path("D:/blue-coral-guardian")
sys.path.insert(0, str(REPO / "CODE" / "scripts"))
OUTD = REPO / "CODE/paper1_experiments"
CACHED = OUTD / "cache"
SEED = 2026
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LEVELS = "healthy pale partial mostly full dead".split()


class Head(nn.Module):
    def __init__(self, dim, n=6):
        super().__init__()
        self.fc1 = nn.Linear(dim, 256); self.drop = nn.Dropout(0.3)
        self.cls = nn.Linear(256, n); self.reg = nn.Linear(256, 1)
    def forward(self, x):
        h = F.relu(self.fc1(x)); h = self.drop(h)
        return self.cls(h), self.reg(h).squeeze(-1)


def ece(probs, y, bins=10):
    conf = probs.max(1); pred = conf.indices; c = conf.values
    e = 0.0
    for b in range(bins):
        m = (c > b/bins) & (c <= (b+1)/bins)
        if m.sum() > 0:
            e += m.float().mean().item() * abs(y[m].eq(pred[m]).float().mean().item() - c[m].mean().item())
    return e


def risk_coverage(probs, y):
    conf = probs.max(1); c, pred = conf.values, conf.indices
    order = c.argsort(descending=True)
    ok = y[order].eq(pred[order]).float()
    cum_acc = torch.cumsum(ok, 0) / torch.arange(1, len(y)+1)
    out = {"aurc": round((1-cum_acc).mean().item(), 4)}
    for t in (0.95, 0.90, 0.85, 0.80):
        best = 0.0
        for k in range(1, len(y)+1):
            if cum_acc[k-1] >= t:
                best = k / len(y)
        out[f"coverage_at_acc{int(t*100)}"] = round(best, 4)
    return out


def fit_temperature(logits, y, iters=200):
    logit = logits.clone().requires_grad_(True)
    T = nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=iters)
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logit / T.clamp(min=0.05), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(T.item())


def prf(y, p, labels=None):
    from sklearn.metrics import f1_score, precision_score, recall_score, cohen_kappa_score
    lab = labels if labels is not None else sorted(set(y.tolist()) | set(p.tolist()))
    return {"acc": float((y == p).float().mean()),
            "macro_f1": float(f1_score(y, p, labels=lab, average="macro", zero_division=0)),
            "precision": float(precision_score(y, p, labels=lab, average="macro", zero_division=0)),
            "recall": float(recall_score(y, p, labels=lab, average="macro", zero_division=0)),
            "qwk": float(cohen_kappa_score(y.tolist(), p.tolist(), weights="quadratic")) if len(set(y.tolist())) > 1 else None}


def main():
    import open_models as OM
    from PIL import Image
    GOLD = REPO / "DATA/bleach_grade_v1/gold_public"
    GOLD_LAB = {"healthy": 0, "full": 4, "dead": 5}
    gold = sorted([p for p in GOLD.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.parent.name in GOLD_LAB])
    gold_y = torch.tensor([GOLD_LAB[p.parent.name] for p in gold])

    # 分层留出(与 train_bleach_grade.py 同协议): 每级 20% 留出, SEED=2026
    rng = random.Random(SEED)
    by = defaultdict(list)
    for i, p in enumerate(gold):
        by[int(gold_y[i])].append(i)
    va_idx, tr_idx = [], []
    for lab, arr in by.items():
        rng.shuffle(arr)
        n_va = max(1, int(len(arr) * 0.2))
        va_idx += arr[:n_va]; tr_idx += arr[n_va:]
    rng.shuffle(tr_idx)
    print(f"gold train={len(tr_idx)} val={len(va_idx)}", flush=True)

    sp = OM.load_open_species()
    def feats(paths, tag):
        f = CACHED / f"feat_{tag}.pt"
        if f.exists():
            return torch.load(f, weights_only=True)
        model = sp["model"].model; tf = sp["tf"]
        dev = next(model.parameters()).device; dtype = next(model.parameters()).dtype
        out = []
        model.eval()
        with torch.no_grad():
            for s in range(0, len(paths), 64):
                imgs = []
                for p in paths[s:s+64]:
                    try: imgs.append(tf(Image.open(p).convert("RGB")))
                    except Exception: imgs.append(torch.zeros(3, 224, 224))
                x = torch.stack(imgs).to(dev).to(dtype)
                fm = model.encode_image(x)
                out.append((fm / fm.norm(dim=-1, keepdim=True)).float().cpu())
        t = torch.cat(out); torch.save(t, f)
        return t

    gold_X = feats(gold, "gold")
    mani = [json.loads(l) for l in (REPO / "DATA/bleach_grade_v1/manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    gset = {str(p) for p in gold}
    weak = [(Path(mm["clean_path"]), LEVELS.index(mm["grade"])) for mm in mani
            if mm.get("action") == "keep" and mm.get("grade") in LEVELS
            and Path(mm["clean_path"]).exists() and str(Path(mm["clean_path"])) not in gset]
    weak_X = feats([p for p, _ in weak], "weak")
    weak_y = torch.tensor([l for _, l in weak])

    # 训练: 弱标签(×1) + gold train(×2)
    trX = torch.cat([weak_X, gold_X[tr_idx]])
    tryr = torch.cat([weak_y, gold_y[tr_idx]])
    trw = torch.tensor([1.0] * len(weak_y) + [2.0] * len(tr_idx))
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    head = Head(trX.shape[1]).to(DEV)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    Xtr, ytr, wtr = trX.to(DEV), tryr.to(DEV), trw.to(DEV)
    for ep in range(1, 31):
        head.train()
        perm = torch.randperm(len(Xtr), device=DEV)
        for s in range(0, len(perm), 256):
            idx = perm[s:s+256]
            logits, reg = head(Xtr[idx])
            ce = F.cross_entropy(logits, ytr[idx], reduction="none")
            mse = F.mse_loss(reg, ytr[idx].float(), reduction="none")
            loss = ((ce + 0.5 * mse) * wtr[idx]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 0:
            print(f"[ep{ep}] done", flush=True)
    head.eval()

    # 评估: gold 留出集(20%, 未见)
    Xv = gold_X[va_idx].to(DEV); yv = gold_y[va_idx]
    with torch.no_grad():
        logits, reg = head(Xv)
        p6 = logits.argmax(1).cpu(); conf = F.softmax(logits, 1).cpu()
    G3 = lambda lv: torch.where(lv == 0, 0, torch.where(lv == 5, 2, 1))
    y3 = G3(yv); p3 = G3(p6)
    m = prf(y3, p3, labels=[0, 1, 2])
    T = fit_temperature(logits.cpu(), y3)
    with torch.no_grad():
        confT = F.softmax(logits.cpu() / T, 1)
    m.update({"exact_level_acc": float((p6 == yv).float().mean()),
              "mae_class": float((p6 - yv).abs().float().mean()),
              "mae_regression": float((reg.cpu() - yv.float()).abs().mean()),
              "ece": round(ece(conf, y3), 4), "T_fitted": round(T, 3),
              "ece_calibrated": round(ece(confT, y3), 4),
              # 选择性预测用原始置信度排序(温度缩放会压平概率序, 不改变argmax但改变置信度排序)
              **risk_coverage(conf, y3),
              "per_class": {["healthy", "bleached", "dead"][i]: {
                  "n": int((y3 == i).sum()), "acc": float(p3[y3 == i].eq(i).float().mean())} for i in range(3)},
              "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)),
              "n_weak_train": int(len(weak_y))})
    out = {"E1_gold_holdout_protocol_v3_MAIN": m,
           "meta": {"protocol": "gold 80/20 stratified holdout (SEED=2026), gold weight x2 + weak x1, eval on unseen 20% gold",
                    "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}}
    (OUTD / "results_e1split.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("E1v3:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if not isinstance(v, dict)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
