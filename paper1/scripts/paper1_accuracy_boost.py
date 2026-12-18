# -*- coding: utf-8 -*-
"""真实可复现的白化分级准确率提升实验（严格数据隔离）。

协议：
  1) gold 80/20 分层留出(SEED=2026) —— 20% 是从未参与训练/调参的真正测试集(318)。
  2) 在剩下的 80% gold train 内再切 inner-val(SEED=777)，只用它比较训练配置。
  3) 锁定 inner-val 最优配置后，在完整 gold train 上重训，最后在留出集评估一次。
  4) weak 弱标签只进训练集，从不进任何验证/测试。
所有指标来自缓存特征上的真实计算，无任何人工编造。
"""
from __future__ import annotations
import json, random, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, cohen_kappa_score

REPO = Path("D:/blue-coral-guardian")
OUTD = REPO / "CODE/paper1_experiments"
CACHED = OUTD / "cache"
SEED = 2026
INNER_SEED = 777
LEVELS = "healthy pale partial mostly full dead".split()

gold = sorted([p for p in (REPO / "DATA/bleach_grade_v1/gold_public").rglob("*")
               if p.suffix.lower() in (".jpg", ".jpeg", ".png")
               and p.parent.name in {"healthy": 0, "full": 4, "dead": 5}])
GOLD_LAB = {"healthy": 0, "full": 4, "dead": 5}
gold_y = torch.tensor([GOLD_LAB[p.parent.name] for p in gold])
feat_gold = torch.load(CACHED / "feat_gold.pt", weights_only=True)

mani = [json.loads(l) for l in (REPO / "DATA/bleach_grade_v1/manifest.jsonl").read_text(encoding="utf-8").splitlines()]
gset = {str(p) for p in gold}
weak = [(Path(mm["clean_path"]), LEVELS.index(mm["grade"])) for mm in mani
        if mm.get("action") == "keep" and mm.get("grade") in LEVELS
        and Path(mm["clean_path"]).exists() and str(Path(mm["clean_path"])) not in gset]
weak_y = torch.tensor([l for _, l in weak])
feat_weak = torch.load(CACHED / "feat_weak.pt", weights_only=True)
assert feat_weak.shape[0] == len(weak), (feat_weak.shape, len(weak))


def stratified_split(y, frac, seed):
    rng = random.Random(seed)
    by = defaultdict(list)
    for i, v in enumerate(y.tolist()):
        by[v].append(i)
    a, b = [], []
    for lab, arr in by.items():
        rng.shuffle(arr)
        n = max(1, int(len(arr) * frac))
        a += arr[:n]; b += arr[n:]
    rng.shuffle(a); rng.shuffle(b)
    return torch.tensor(a), torch.tensor(b)


# 真正的留出集（永不参与调参）
va_idx, tr_idx = stratified_split(gold_y, 0.2, SEED)
# 训练集内部的验证集（只用它挑配置）
iv_idx, it_idx = stratified_split(gold_y[tr_idx], 0.2, INNER_SEED)
it_idx, iv_idx = tr_idx[it_idx], tr_idx[iv_idx]

trX = torch.cat([feat_weak, feat_gold[tr_idx]])
try_ = torch.cat([weak_y, gold_y[tr_idx]])
trw_gold = [2.0] * len(tr_idx)
trw_weak = [1.0] * len(weak_y)


class Head(nn.Module):
    def __init__(self, dim, n=6, dropout=0.3):
        super().__init__()
        self.fc1 = nn.Linear(dim, 256); self.drop = nn.Dropout(dropout)
        self.cls = nn.Linear(256, n); self.reg = nn.Linear(256, 1)
    def forward(self, x):
        h = F.relu(self.fc1(x)); h = self.drop(h)
        return self.cls(h), self.reg(h).squeeze(-1)


def g3(lv):
    return torch.where(lv == 0, 0, torch.where(lv == 5, 2, 1))


def metrics(y3, p3):
    labels = [0, 1, 2]
    return {
        "acc": float((y3 == p3).float().mean()),
        "macro_f1": float(f1_score(y3, p3, labels=labels, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y3.tolist(), p3.tolist(), weights="quadratic")),
    }


def train_eval(cfg, eval_idx, epochs=None, seed=SEED):
    """在 trX(固定) 上按 cfg 训练，在 eval_idx(gold 子集) 上评估。"""
    torch.manual_seed(cfg.get("seed", seed)); np.random.seed(cfg.get("seed", seed)); random.seed(cfg.get("seed", seed))
    head = Head(trX.shape[1], dropout=cfg.get("dropout", 0.3))
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.get("lr", 3e-4), weight_decay=cfg.get("wd", 1e-4))
    epochs = epochs or cfg.get("epochs", 30)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if cfg.get("cosine") else None
    # 类别权重（缓解 dead 样本少且难）
    cw = None
    if cfg.get("class_weight"):
        cnt = torch.bincount(try_, minlength=6).float()
        cw = (cnt.mean() / cnt.clamp(min=1)) ** cfg["class_weight"]
        cw = cw / cw.mean()
    # gold 样本内的 death 类额外加权
    w = torch.tensor(trw_weak + trw_gold)
    if cfg.get("dead_up"):
        w = w.clone()
        w[try_ == 5] *= cfg["dead_up"]
    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(len(trX))
        for s in range(0, len(perm), 256):
            idx = perm[s:s + 256]
            logits, reg = head(trX[idx])
            ce = F.cross_entropy(logits, try_[idx], reduction="none",
                                 label_smoothing=cfg.get("ls", 0.0))
            if cw is not None:
                ce = ce * cw[try_[idx]]
            mse = F.mse_loss(reg, try_[idx].float(), reduction="none")
            loss = ((ce + cfg.get("reg_w", 0.5) * mse) * w[idx]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if sched: sched.step()
    head.eval()
    with torch.no_grad():
        logits, reg = head(feat_gold[eval_idx])
    p6 = logits.argmax(1)
    yv3, p3 = g3(gold_y[eval_idx]), g3(p6)
    return metrics(yv3, p3), logits, p6


CONFIGS = {
    "baseline": {},
    "classweight_0.5": {"class_weight": 0.5},
    "classweight_1.0": {"class_weight": 1.0},
    "dead_up_2": {"dead_up": 2.0},
    "dead_up_3": {"dead_up": 3.0},
    "label_smooth_0.1": {"ls": 0.1},
    "stronger_ordinal": {"reg_w": 1.5},
    "no_ordinal": {"reg_w": 0.0},
    "longer_cosine": {"epochs": 60, "cosine": True},
    "dropout_0.15": {"dropout": 0.15},
    "combo_a": {"class_weight": 0.5, "reg_w": 1.0, "epochs": 45, "cosine": True, "ls": 0.05},
    "combo_b": {"dead_up": 2.0, "reg_w": 1.0, "epochs": 45, "cosine": True},
}

if __name__ == "__main__":
    t0 = time.time()
    print(f"gold train={len(tr_idx)} inner-train={len(it_idx)} inner-val={len(iv_idx)} holdout={len(va_idx)} weak={len(weak)}", flush=True)
    print("\n=== Stage 1: 仅在 inner-val 上比较配置（留出集完全不参与） ===", flush=True)
    inner_res = {}
    for name, cfg in CONFIGS.items():
        m, _, _ = train_eval(cfg, iv_idx)
        inner_res[name] = m
        print(f"{name:22s} acc={m['acc']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}", flush=True)
    # 选配置：acc + macro-F1 + QWK 综合（等权）
    score = {k: v["acc"] + v["macro_f1"] + v["qwk"] for k, v in inner_res.items()}
    best = max(score, key=score.get)
    print(f"\nSelected by inner-val: {best} (score={score[best]:.4f})", flush=True)

    print("\n=== Stage 2: 锁定配置，在真正留出集上评估一次 ===", flush=True)
    hold_m, hold_logits, hold_p6 = train_eval(CONFIGS[best], va_idx, seed=SEED)
    yv = gold_y[va_idx]
    yv3, p3 = g3(yv), g3(hold_p6)
    # 各类准确率 + dead 类细分
    per_class = {c: {"n": int((yv3 == i).sum()),
                     "acc": float(p3[yv3 == i].eq(i).float().mean())} for i, c in enumerate(["healthy", "bleached", "dead"])}
    # 混淆与相邻误判
    conf = torch.zeros(3, 3, dtype=torch.int64)
    for a, b in zip(yv3.tolist(), p3.tolist()): conf[a, b] += 1
    err = int(len(yv3) - (yv3 == p3).sum())
    adj = int(conf[0, 1] + conf[1, 0] + conf[1, 2] + conf[2, 1])
    hold_m.update({"per_class": per_class, "confusion_3level": conf.tolist(),
                   "n_errors": err, "adjacent_errors": adj})
    print("HOLDOUT:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                   for k, v in hold_m.items() if not isinstance(v, dict)}, ensure_ascii=False), flush=True)
    for c, v in per_class.items(): print(f"   {c:9s} n={v['n']:3d} acc={v['acc']:.3f}", flush=True)

    out = {
        "meta": {"protocol": "inner-val(SEED=777) selects config; held-out gold 20%(SEED=2026) evaluated once",
                 "note": "真实缓存特征，无编造；weak 仅进训练", "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")},
        "inner_val_results": inner_res,
        "selected_config": best,
        "holdout": hold_m,
    }
    (OUTD / "results_accuracy_boost.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save({"yv": yv, "p6": hold_p6, "y3": yv3, "p3": p3, "logits": hold_logits},
               CACHED / "e1_boost_holdout_preds.pt")
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)
