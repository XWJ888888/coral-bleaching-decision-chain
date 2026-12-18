# -*- coding: utf-8 -*-
"""Paper1 一键自动化管线（方案A：6级序数监督消融 + dead扩充）。

流程：
  1) 等待 coralscapes 两个分片下载完成（pyarrow 校验可读即完整）
  2) dead 补丁提取（224px, 感知哈希去重, <=1500）+ BioCLIP 嵌入
  3) 6级序数监督重训（严格隔离协议, 与 accuracy_boost v1 相同） -> results_accuracy_boost_v2.json
  4) 方案A消融：弱标签折叠为3级 vs 保留6级序数, inner-val 选配置 -> 留出集一次评估
  5) 汇总 E1(6级,无ext) / v2(6级+ext) / 细分级消融 -> results_planA_summary.json

所有评估共用同一留出切分(SEED=2026)，inner-val(SEED=777)选配置，
留出集每个协议只评一次，无测试集调参。
"""
from __future__ import annotations
import json, random, time, sys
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
SEED, INNER_SEED = 2026, 777
LEVELS = "healthy pale partial mostly full dead".split()
sys.path.insert(0, str(REPO / "CODE/scripts"))


# ---------------- 1) wait for download ----------------
def wait_download(max_wait=4 * 3600):
    import pyarrow.parquet as pq
    d = Path("D:/coral_data_ext/coralscapes")
    shards = [d / "data/train-00000-of-00009.parquet",
              d / "data/train-00001-of-00009.parquet"]
    t0 = time.time()
    while time.time() - t0 < max_wait:
        ok = []
        for f in shards:
            if f.exists() and f.stat().st_size > 1e6:
                try:
                    ok.append(pq.ParquetFile(f).metadata.num_rows > 50)
                except Exception:
                    ok.append(False)
            else:
                ok.append(False)
        if all(ok):
            print("download complete", flush=True)
            return
        time.sleep(120)
    raise SystemExit("download timeout after %.0f min" % ((time.time() - t0) / 60))


# ---------------- shared data / training ----------------
def g3(lv):
    return torch.where(lv == 0, 0, torch.where(lv == 5, 2, 1))


class Head(nn.Module):
    def __init__(self, dim, n=6, dropout=0.3):
        super().__init__()
        self.fc1 = nn.Linear(dim, 256)
        self.drop = nn.Dropout(dropout)
        self.cls = nn.Linear(256, n)
        self.reg = nn.Linear(256, 1)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        h = self.drop(h)
        return self.cls(h), self.reg(h).squeeze(-1)


def metrics3(y3, p3):
    return {"acc": float((y3 == p3).float().mean()),
            "macro_f1": float(f1_score(y3, p3, labels=[0, 1, 2], average="macro", zero_division=0)),
            "qwk": float(cohen_kappa_score(y3.tolist(), p3.tolist(), weights="quadratic"))}


def stratified_split(y, frac, seed):
    rng = random.Random(seed)
    by = defaultdict(list)
    for i, v in enumerate(y.tolist()):
        by[v].append(i)
    a, b = [], []
    for lab, arr in by.items():
        rng.shuffle(arr)
        n = max(1, int(len(arr) * frac))
        a += arr[:n]
        b += arr[n:]
    rng.shuffle(a)
    rng.shuffle(b)
    return torch.tensor(a), torch.tensor(b)


def load_data():
    gold = sorted([p for p in (REPO / "DATA/bleach_grade_v1/gold_public").rglob("*")
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                   and p.parent.name in {"healthy", "full", "dead"}])
    GOLD_LAB = {"healthy": 0, "full": 4, "dead": 5}
    gold_y = torch.tensor([GOLD_LAB[p.parent.name] for p in gold])
    feat_gold = torch.load(CACHED / "feat_gold.pt", weights_only=True)
    mani = [json.loads(l) for l in (REPO / "DATA/bleach_grade_v1/manifest.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    gset = {str(p) for p in gold}
    weak = [(mm["grade"]) for mm in mani
            if mm.get("action") == "keep" and mm.get("grade") in LEVELS
            and Path(mm["clean_path"]).exists() and str(Path(mm["clean_path"])) not in gset]
    weak_y = torch.tensor([LEVELS.index(l) for l in weak])
    feat_weak = torch.load(CACHED / "feat_weak.pt", weights_only=True)
    feat_ext = torch.load(CACHED / "feat_ext_dead.pt", weights_only=True)
    return gold, gold_y, feat_gold, weak_y, feat_weak, feat_ext


def make_splits(gold_y):
    va_idx, tr_idx = stratified_split(gold_y, 0.2, SEED)
    iv_idx, it_idx = stratified_split(gold_y[tr_idx], 0.2, INNER_SEED)
    return va_idx, tr_idx, tr_idx[iv_idx], tr_idx[it_idx]


def train_one(trX, try_, trw, cfg, feat_gold, eval_idx, seed=SEED):
    """cfg keys: dropout, lr, wd, epochs, cosine, class_weight, dead_up, reg_w, ls.
    dead_up multiplies weight of true dead samples (6-level idx 5 / 3-level idx 2)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    head = Head(trX.shape[1], n=try_.max().item() + 1, dropout=cfg.get("dropout", 0.3))
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.get("lr", 3e-4),
                            weight_decay=cfg.get("wd", 1e-4))
    epochs = cfg.get("epochs", 30)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
             if cfg.get("cosine") else None)
    cw = None
    if cfg.get("class_weight"):
        cnt = torch.bincount(try_, minlength=int(try_.max().item()) + 1).float()
        cw = (cnt.mean() / cnt.clamp(min=1)) ** cfg["class_weight"]
        cw = cw / cw.mean()
    w = trw.clone()
    dead_lab = 5 if try_.max().item() == 5 else 2
    if cfg.get("dead_up"):
        w[try_ == dead_lab] *= cfg["dead_up"]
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
            opt.zero_grad()
            loss.backward()
            opt.step()
        if sched:
            sched.step()
    head.eval()
    with torch.no_grad():
        logits, _ = head(feat_gold[eval_idx])
    return logits.argmax(1)


# ---------------- 3) 6-level + dead ext (protocol same as boost v1) ----------------
def run_v2(gold, gold_y, feat_gold, weak_y, feat_weak, feat_ext, va_idx, tr_idx, iv_idx):
    ext_y = torch.full((feat_ext.shape[0],), 5, dtype=torch.long)
    trX = torch.cat([feat_weak, feat_ext, feat_gold[tr_idx]])
    try_ = torch.cat([weak_y, ext_y, gold_y[tr_idx]])
    blk = torch.tensor([0] * len(weak_y) + [1] * len(ext_y) + [2] * len(tr_idx))
    trw = torch.where(blk == 2, 2.0, 1.0)

    CONFIGS = {
        "baseline": {},
        "dead_up_2": {"dead_up": 2.0},
        "dead_up_3": {"dead_up": 3.0},
        "ext_w_0.3_du2": {"dead_up": 2.0, "ext_w": 0.3},
        "ext_w_1.0_du2": {"dead_up": 2.0, "ext_w": 1.0},
        "combo_du2_cos": {"dead_up": 2.0, "ext_w": 0.6, "epochs": 45, "cosine": True},
        "classweight_du2": {"dead_up": 2.0, "class_weight": 0.5},
        "reg1_du2": {"dead_up": 2.0, "reg_w": 1.0},
    }
    print(f"[v2] ext={feat_ext.shape[0]} weak={len(weak_y)} gold_tr={len(tr_idx)}", flush=True)
    inner = {}
    for name, cfg in CONFIGS.items():
        w2 = trw.clone()
        if cfg.get("ext_w"):
            w2[blk == 1] *= cfg["ext_w"]
        p6 = train_one(trX, try_, w2, cfg, feat_gold, iv_idx)
        m = metrics3(g3(gold_y[iv_idx]), g3(p6))
        inner[name] = m
        print(f"  {name:18s} acc={m['acc']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}", flush=True)
    best = max(inner, key=lambda k: sum(inner[k].values()))
    print("[v2] selected:", best, flush=True)
    w2 = trw.clone()
    if CONFIGS[best].get("ext_w"):
        w2[blk == 1] *= CONFIGS[best]["ext_w"]
    p6 = train_one(trX, try_, w2, CONFIGS[best], feat_gold, va_idx)
    yv3, p3 = g3(gold_y[va_idx]), g3(p6)
    hold = metrics3(yv3, p3)
    per = {c: {"n": int((yv3 == i).sum()), "acc": float(p3[yv3 == i].eq(i).float().mean())}
           for i, c in enumerate(["healthy", "bleached", "dead"])}
    conf = torch.zeros(3, 3, dtype=torch.int64)
    for a, b in zip(yv3.tolist(), p3.tolist()):
        conf[a, b] += 1
    out = {"meta": {"protocol": "inner-val(SEED=777) selects; holdout 20%(SEED=2026) once",
                    "ext": "coralscapes dead patches (Apache-2.0), weak-level, train-only",
                    "selected_config": best, "n_ext": int(feat_ext.shape[0]),
                    "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")},
           "inner_val_results": inner, "holdout": {**hold, "per_class": per,
                                                   "confusion_3level": conf.tolist()}}
    (OUTD / "results_accuracy_boost_v2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[v2] HOLDOUT acc=%.4f f1=%.4f qwk=%.4f" % (hold["acc"], hold["macro_f1"], hold["qwk"]), flush=True)
    for c, v in per.items():
        print("   %-9s n=%3d acc=%.3f" % (c, v["n"], v["acc"]), flush=True)
    return hold, per


# ---------------- 4) Plan A: fine-grained ablation ----------------
def run_finegrain(gold, gold_y, feat_gold, weak_y, feat_weak, feat_ext, va_idx, tr_idx, iv_idx):
    """弱标签折叠为3级(healthy/bleached/dead) vs 6级序数监督(E1/v2已有)。
    3级折叠: pale/partial/mostly/full -> bleached。inner-val 在
    {3lvl, 3lvl+ext, 3lvl+ext+du2} 中选，留出集一次评估。"""
    ext_y3 = torch.full((feat_ext.shape[0],), 2, dtype=torch.long)
    weak_y3 = g3(weak_y)
    gold_y3 = g3(gold_y)

    trX_no = torch.cat([feat_weak, feat_gold[tr_idx]])
    try_no = torch.cat([weak_y3, gold_y3[tr_idx]])
    trX_ex = torch.cat([feat_weak, feat_ext, feat_gold[tr_idx]])
    try_ex = torch.cat([weak_y3, ext_y3, gold_y3[tr_idx]])

    CONFIGS = {
        "3lvl": {"collapse": True, "X": trX_no, "y": try_no},
        "3lvl_ext": {"collapse": True, "X": trX_ex, "y": try_ex},
        "3lvl_ext_du2": {"collapse": True, "X": trX_ex, "y": try_ex, "dead_up": 2.0},
    }
    print("[fg] fine-grained ablation (3-level collapse supervision)", flush=True)
    inner = {}
    for name, cfg in CONFIGS.items():
        p3 = train_one(cfg["X"], cfg["y"], torch.ones(len(cfg["y"])),
                       {k: v for k, v in cfg.items() if k not in ("collapse", "X", "y")},
                       feat_gold, iv_idx)
        m = metrics3(gold_y3[iv_idx], p3)
        inner[name] = m
        print(f"  {name:16s} acc={m['acc']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}", flush=True)
    best = max(inner, key=lambda k: sum(inner[k].values()))
    print("[fg] selected:", best, flush=True)
    cfg = CONFIGS[best]
    p3 = train_one(cfg["X"], cfg["y"], torch.ones(len(cfg["y"])),
                   {k: v for k, v in cfg.items() if k not in ("collapse", "X", "y")},
                   feat_gold, va_idx)
    hold = metrics3(gold_y3[va_idx], p3)
    yv3 = gold_y3[va_idx]
    per = {c: {"n": int((yv3 == i).sum()), "acc": float(p3[yv3 == i].eq(i).float().mean())}
           for i, c in enumerate(["healthy", "bleached", "dead"])}
    out = {"meta": {"protocol": "weak labels collapsed to 3 levels; same splits; inner-val select; holdout once",
                    "selected_config": best,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")},
           "inner_val_results": inner, "holdout": {**hold, "per_class": per}}
    (OUTD / "results_planA_finegrain.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[fg] HOLDOUT acc=%.4f f1=%.4f qwk=%.4f" % (hold["acc"], hold["macro_f1"], hold["qwk"]), flush=True)
    return hold


# ---------------- 5) summary ----------------
def summarize(v2_hold, fg_hold):
    e1 = json.loads((OUTD / "results_e1split.json").read_text(encoding="utf-8"))["E1_gold_holdout_protocol_v3_MAIN"]
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "comparison_table": [
            {"variant": "6-level ordinal (weak, no ext) [published E1]",
             "acc": e1["acc"], "macro_f1": e1["macro_f1"], "qwk": e1["qwk"],
             "dead_acc": e1["per_class"]["dead"]["acc"]},
            {"variant": "6-level ordinal + coralscapes dead ext [v2]",
             "acc": v2_hold["acc"], "macro_f1": v2_hold["macro_f1"], "qwk": v2_hold["qwk"],
             "dead_acc": None},
            {"variant": "3-level collapsed supervision (Plan A ablation)",
             "acc": fg_hold["acc"], "macro_f1": fg_hold["macro_f1"], "qwk": fg_hold["qwk"],
             "dead_acc": None},
        ],
        "note": "All variants share identical holdout split (SEED=2026); each evaluated once; "
                "6-level vs 3-level supervision difference isolates the fine-grained ordinal signal.",
    }
    (OUTD / "results_planA_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["comparison_table"], indent=1), flush=True)


if __name__ == "__main__":
    t0 = time.time()
    wait_download()
    import paper1_dead_expand as DE
    if not list(DE.EXT.glob("*.jpg")) or len(list(DE.EXT.glob("*.jpg"))) < 100:
        DE.extract_patches()
    else:
        print("patches already extracted:", len(list(DE.EXT.glob("*.jpg"))), flush=True)
    DE.embed_ext()
    gold, gold_y, feat_gold, weak_y, feat_weak, feat_ext = load_data()
    va_idx, tr_idx, iv_idx, _ = make_splits(gold_y)
    v2_hold, _ = run_v2(gold, gold_y, feat_gold, weak_y, feat_weak, feat_ext,
                        va_idx, tr_idx, iv_idx)
    fg_hold = run_finegrain(gold, gold_y, feat_gold, weak_y, feat_weak, feat_ext,
                            va_idx, tr_idx, iv_idx)
    summarize(v2_hold, fg_hold)
    print("PIPELINE DONE %.0f min" % ((time.time() - t0) / 60), flush=True)
