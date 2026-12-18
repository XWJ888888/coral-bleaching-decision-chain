# -*- coding: utf-8 -*-
"""dead 类扩充实验：coralscapes(Apache-2.0) 死亡珊瑚补丁 → 特征嵌入 → 严格隔离重训。

协议与 paper1_accuracy_boost.py 完全一致：
  1) gold 80/20 分层留出(SEED=2026)，20% 从未参与训练/调参；
  2) 训练池内切 inner-val(SEED=777) 选配置；
  3) 锁定配置后在留出集评估一次。
新增：coralscapes 语义掩膜中 dead 珊瑚像素裁出的 224px 补丁，仅作为
  weak 级 dead 样本加入训练池（标签为掩膜导出，非人工，标注 provenance 记录在案）。
"""
from __future__ import annotations
import io, json, random, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score, cohen_kappa_score

REPO = Path("D:/blue-coral-guardian")
OUTD = REPO / "CODE/paper1_experiments"
CACHED = OUTD / "cache"
EXT = REPO / "DATA/coral_health_ext/coralscapes/dead"
SEED, INNER_SEED = 2026, 777
LEVELS = "healthy pale partial mostly full dead".split()
# coralscapes dead-coral 类别（不含 dead clam 39）
DEAD_IDS = {3, 20, 23, 32, 37}
PATCH = 224
MIN_DEAD_FRAC = 0.15
MAX_PER_IMAGE = 6
MAX_TOTAL = 1500


# ---------------- Stage A: parquet → patches ----------------
def dhash(img, size=8):
    g = img.convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    return tuple((a[:, 1:] > a[:, :-1]).ravel().tolist())


def cell_bytes(cell):
    """HF parquet cell -> raw bytes (handles pa.Struct / dict / bytes)."""
    v = cell.as_py() if hasattr(cell, "as_py") else cell
    if isinstance(v, dict):
        v = v.get("bytes")
    return v


def extract_patches():
    import pyarrow.parquet as pq
    EXT.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in EXT.glob("*.jpg")}
    gold_dead = [p for p in (REPO / "DATA/bleach_grade_v1/gold_public/dead").glob("*")]
    seen = [dhash(Image.open(p)) for p in gold_dead]
    n_saved, n_dup, n_imgs = 0, 0, 0
    rng = random.Random(SEED)
    for shard in sorted(Path("D:/coral_data_ext/coralscapes/data").glob("train-*.parquet")):
        pf = pq.ParquetFile(shard)
        cols = [c for c in pf.schema_arrow.names if c in ("image", "segmentation", "mask", "label")]
        if "image" not in cols:
            print("schema:", pf.schema_arrow.names); return
        mask_col = next((c for c in ("segmentation", "mask", "label") if c in cols), None)
        for batch in pf.iter_batches(batch_size=8, columns=cols):
            for row in zip(*[batch.column(c) for c in cols]):
                n_imgs += 1
                raw = cell_bytes(row[cols.index("image")])
                try:
                    img = Image.open(io.BytesIO(raw)).convert("RGB")
                except Exception:
                    continue
                if mask_col is not None:
                    mraw = cell_bytes(row[cols.index(mask_col)])
                    try:
                        msk = Image.open(io.BytesIO(mraw))
                    except Exception:
                        continue
                    m = np.array(msk)
                    if m.ndim == 3:
                        continue
                    dead_mask = np.isin(m, list(DEAD_IDS))
                    tot = dead_mask.size
                    if dead_mask.sum() < MIN_DEAD_FRAC * PATCH * PATCH:
                        continue
                    ys, xs = np.where(dead_mask)
                    W, H = img.size
                    cand = rng.sample(range(len(ys)), min(len(ys), MAX_PER_IMAGE * 6))
                    got = 0
                    for ci in cand:
                        cy, cx = int(ys[ci]), int(xs[ci])
                        y0 = min(max(cy - PATCH // 2, 0), max(H - PATCH, 0))
                        x0 = min(max(cx - PATCH // 2, 0), max(W - PATCH, 0))
                        crop = img.crop((x0, y0, x0 + min(PATCH, W), y0 + min(PATCH, H)))
                        if crop.size != (PATCH, PATCH):
                            crop = crop.resize((PATCH, PATCH))
                        # 死亡像素占比达标才收
                        cm = dead_mask[y0:y0 + min(PATCH, H), x0:x0 + min(PATCH, W)]
                        if cm.mean() < MIN_DEAD_FRAC:
                            continue
                        h = dhash(crop)
                        if any(sum(a != b for a, b in zip(h, s)) <= 6 for s in seen):
                            n_dup += 1
                            continue
                        seen.append(h)
                        name = f"dead_coralsc_{shard.stem[-6:]}_{n_imgs}_{got}.jpg"
                        crop.save(EXT / name, quality=92)
                        n_saved += 1
                        got += 1
                        if n_saved >= MAX_TOTAL:
                            print(f"done: {n_saved} patches, {n_dup} dups, {n_imgs} imgs")
                            return
                        if got >= MAX_PER_IMAGE:
                            break
        print(f"shard {shard.name}: cum patches={n_saved} dups={n_dup}", flush=True)
    print(f"done: {n_saved} patches, {n_dup} dups, {n_imgs} imgs")


# ---------------- Stage B: embed ----------------
def embed_ext():
    import sys
    sys.path.insert(0, str(REPO / "CODE/scripts"))
    import open_models as OM
    sp = OM.load_open_species()
    paths = sorted(EXT.glob("*.jpg"))
    f = CACHED / "feat_ext_dead.pt"
    if f.exists():
        return torch.load(f, weights_only=True)
    model, tf = sp["model"].model, sp["tf"]
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    feats = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(paths), 64):
            imgs = []
            for p in paths[s:s + 64]:
                try:
                    imgs.append(tf(Image.open(p).convert("RGB")))
                except Exception:
                    imgs.append(torch.zeros(3, 224, 224))
            x = torch.stack(imgs).to(dev).to(dtype)
            fm = model.encode_image(x)
            fm = fm / fm.norm(dim=-1, keepdim=True)
            feats.append(fm.float().cpu())
    out = torch.cat(feats)
    torch.save(out, f)
    return out


# ---------------- Stage C: retrain (same protocol) ----------------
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
        a += arr[:n]; b += arr[n:]
    rng.shuffle(a); rng.shuffle(b)
    return torch.tensor(a), torch.tensor(b)


def run_training():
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
    feat_ext = torch.load(CACHED / "feat_ext_dead.pt", weights_only=True)
    ext_y = torch.full((feat_ext.shape[0],), 5, dtype=torch.long)

    va_idx, tr_idx = stratified_split(gold_y, 0.2, SEED)
    iv_idx, it_idx = stratified_split(gold_y[tr_idx], 0.2, INNER_SEED)
    it_idx, iv_idx = tr_idx[it_idx], tr_idx[iv_idx]

    trX = torch.cat([feat_weak, feat_ext, feat_gold[tr_idx]])
    try_ = torch.cat([weak_y, ext_y, gold_y[tr_idx]])
    blk = [0] * len(weak_y) + [1] * len(ext_y) + [2] * len(tr_idx)  # 0 weak,1 ext,2 gold
    blk = torch.tensor(blk)
    trw = torch.where(blk == 2, 2.0, 1.0)

    def train_eval(cfg, eval_idx, seed=SEED):
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        head = Head(trX.shape[1], dropout=cfg.get("dropout", 0.3))
        opt = torch.optim.AdamW(head.parameters(), lr=cfg.get("lr", 3e-4), weight_decay=cfg.get("wd", 1e-4))
        epochs = cfg.get("epochs", 30)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if cfg.get("cosine") else None
        cw = None
        if cfg.get("class_weight"):
            cnt = torch.bincount(try_, minlength=6).float()
            cw = (cnt.mean() / cnt.clamp(min=1)) ** cfg["class_weight"]
            cw = cw / cw.mean()
        w = trw.clone()
        if cfg.get("dead_up"):
            w[try_ == 5] *= cfg["dead_up"]
        # ext(dead) 弱来源样本降权，防掩膜噪声主导
        w[blk == 1] *= cfg.get("ext_w", 0.6)
        for ep in range(1, epochs + 1):
            head.train()
            perm = torch.randperm(len(trX))
            for s in range(0, len(perm), 256):
                idx = perm[s:s + 256]
                logits, reg = head(trX[idx])
                ce = F.cross_entropy(logits, try_[idx], reduction="none", label_smoothing=cfg.get("ls", 0.0))
                if cw is not None:
                    ce = ce * cw[try_[idx]]
                mse = F.mse_loss(reg, try_[idx].float(), reduction="none")
                loss = ((ce + cfg.get("reg_w", 0.5) * mse) * w[idx]).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            if sched: sched.step()
        head.eval()
        with torch.no_grad():
            logits, _ = head(feat_gold[eval_idx])
        p6 = logits.argmax(1)
        return metrics(g3(gold_y[eval_idx]), g3(p6)), p6

    CONFIGS = {
        "baseline": {},
        "dead_up_2": {"dead_up": 2.0},
        "dead_up_3": {"dead_up": 3.0},
        "ext_w_0.3_du2": {"dead_up": 2.0, "ext_w": 0.3},
        "ext_w_1.0_du2": {"dead_up": 2.0, "ext_w": 1.0},
        "combo_du2_cos": {"dead_up": 2.0, "ext_w": 0.6, "epochs": 45, "cosine": True},
        "combo_du2_45": {"dead_up": 2.0, "epochs": 45, "cosine": True},
        "classweight_du2": {"dead_up": 2.0, "class_weight": 0.5},
        "reg1_du2": {"dead_up": 2.0, "reg_w": 1.0},
    }
    print(f"ext dead patches={feat_ext.shape[0]} weak={len(weak_y)} gold_tr={len(tr_idx)} holdout={len(va_idx)}", flush=True)
    inner = {}
    for name, cfg in CONFIGS.items():
        m, _ = train_eval(cfg, iv_idx)
        inner[name] = m
        print(f"{name:18s} acc={m['acc']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}", flush=True)
    score = {k: v["acc"] + v["macro_f1"] + v["qwk"] for k, v in inner.items()}
    best = max(score, key=score.get)
    print("selected:", best, flush=True)
    hold_m, p6 = train_eval(CONFIGS[best], va_idx)
    yv = gold_y[va_idx]; yv3, p3 = g3(yv), g3(p6)
    per_class = {c: {"n": int((yv3 == i).sum()),
                     "acc": float(p3[yv3 == i].eq(i).float().mean())}
                 for i, c in enumerate(["healthy", "bleached", "dead"])}
    conf = torch.zeros(3, 3, dtype=torch.int64)
    for a, b in zip(yv3.tolist(), p3.tolist()):
        conf[a, b] += 1
    hold_m.update({"per_class": per_class, "confusion_3level": conf.tolist(),
                   "n_errors": int(len(yv3) - (yv3 == p3).sum())})
    out = {"meta": {"protocol": "inner-val(SEED=777) selects config; holdout 20%(SEED=2026) evaluated once",
                    "ext": "coralscapes dead patches (Apache-2.0), weak-level, train-only",
                    "selected_config": best, "n_ext": int(feat_ext.shape[0]),
                    "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")},
           "inner_val_results": inner, "holdout": hold_m}
    (OUTD / "results_accuracy_boost_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("HOLDOUT:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                   for k, v in hold_m.items() if not isinstance(v, dict)}, ensure_ascii=False))
    for c, v in per_class.items():
        print(f"   {c:9s} n={v['n']:3d} acc={v['acc']:.3f}", flush=True)


if __name__ == "__main__":
    import sys
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    if stage in ("extract", "all"):
        extract_patches()
    if stage in ("embed", "all"):
        embed_ext()
    if stage in ("train", "all"):
        run_training()
    print(f"DONE {time.time()-t0:.1f}s")
