"""E7 pilot (local GPU) — sim_x1 / fused_attn của model có "nghe" prompt hơn density không?

Mỗi ảnh chạy prompt đúng + prompt sai (random), lưu density-weighted sim/attn và số đếm sau gate
cho một lưới θ. Ra quyết định go/no-go cho notebook 05 (xem plan E7).
  - FSC-147-S v1 (196 ảnh): class sai = lượt T0 random của A4 (bỏ cặp đồng nghĩa)
  - val: N_VAL ảnh đầu, class sai = random từ pool class val (seed)

Chạy: T2I_REPO=<repo đã vá> PYTHONUTF8=1 <venv>/python scripts/e7_pilot.py
Ra: <T2I_CACHE>/e7_pilot/pilot_long.csv (chạy lại chỉ phân tích nếu CSV đã có)
"""
import json
import os
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
BAD_PAIRS = [("people", "folks"), ("rose", "flowers"), ("cakes", "cupcakes")]   # = scripts/a4_clean.py

# ---- config ----
CACHE_ROOT = Path(os.environ.get("T2I_CACHE", "D:/dev/school/cv++/t2i_local_cache"))
CKPT = CACHE_ROOT / "best_model_paper.pth"
IMG_DIR = CACHE_ROOT / "data" / "FSC" / "images_384_VarV2"
SUBSET_JSON = CACHE_ROOT / "T2ICount" / "asset" / "FSC-147-S-v1.json"
OUT = CACHE_ROOT / "e7_pilot"
SEED, CHUNK, N_VAL = 42, 1, 100
TH_SIM = [-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]     # gate: giữ density nơi sim > θ
TH_ATTN = [0.05, 0.1, 0.2, 0.3, 0.4]         # gate: giữ density nơi attn > θ


def jobs():
    """Danh sách (split, name, cls_true, gt, cls_neg)."""
    rows = []
    s = json.load(open(SUBSET_JSON))
    L = pd.read_csv(ROOT / "kaggle_outputs" / "04_A4" / "a4_long.csv")
    L = L[(L["split"] == "fsc147s_v1") & (L["template"] == "T0") & (L["neg_type"] == "random")]
    neg = dict(zip(L["name"].astype(str), L["cls_neg"]))
    bad = {frozenset(p) for p in BAD_PAIRS}
    for fn, v in s.items():
        n = fn.split(".")[0]
        if frozenset((v["class"], neg[n])) not in bad:
            rows.append(("fsc147s_v1", n, v["class"], float(v["count"]), neg[n]))
    bl = pd.read_csv(ROOT / "results" / "baseline" / "fsc_val.csv").head(N_VAL)
    pool = sorted(pd.read_csv(ROOT / "results" / "baseline" / "fsc_val.csv")["prompt"].unique())
    rng = random.Random(SEED)
    for n, c, g in zip(bl["name"].astype(str), bl["prompt"], bl["gt"]):
        rows.append(("fsc_val", n, c, float(g), rng.choice([p for p in pool if p != c])))
    return rows


def extract(names):
    miss = [n for n in names if not (IMG_DIR / f"{n}.jpg").exists()]
    if miss:
        with zipfile.ZipFile(CACHE_ROOT / "fsc147_images.zip") as z:
            for n in miss:
                (IMG_DIR / f"{n}.jpg").write_bytes(z.read(f"images_384_VarV2/{n}.jpg"))
        print("đã giải nén", len(miss), "ảnh")


def run(J):
    import torch
    import t2i_eval as E
    E.seed_all(SEED)
    model = E.load_model(str(CKPT))
    out = []
    for i, (split, n, c, g, cneg) in enumerate(J):
        x = E.TF(Image.open(IMG_DIR / f"{n}.jpg").convert("RGB")).unsqueeze(0).cuda()
        for kind, cls in [("pos", c), ("neg", cneg)]:
            cnt, den, sim, attn, _ = E.predict_maps(model, x, cls, E.make_mask(cls), chunk=CHUNK)
            assert den.shape == sim.shape == attn.shape, (den.shape, sim.shape, attn.shape)
            w = den.clamp(min=0)
            r = dict(split=split, name=n, cls_true=c, cls=cls, kind=kind, gt=g, pred=cnt,
                     wsim=float((w * sim).sum() / w.sum().clamp(min=1e-8)),
                     wattn=float((w * attn).sum() / w.sum().clamp(min=1e-8)),
                     sim_max=float(sim.max()), attn_mean=float(attn.mean()))
            r.update({f"g_sim_{t}": float((den * (sim > t)).sum()) for t in TH_SIM})
            r.update({f"g_attn_{t}": float((den * (attn > t)).sum()) for t in TH_ATTN})
            out.append(r)
        if i % 25 == 0:
            print(i, len(J), split, n, c, f"pos={out[-2]['pred']:.1f} neg={out[-1]['pred']:.1f}",
                  f"wsim {out[-2]['wsim']:.3f}/{out[-1]['wsim']:.3f}", flush=True)
    return pd.DataFrame(out)


def analyze(D):
    print("\n== AUROC (pos=1 vs neg=0) theo chỉ số mỗi ảnh ==")
    for split, d in D.groupby("split"):
        y = (d["kind"] == "pos").astype(int)
        print(split, {k: round(roc_auc_score(y, d[k]), 3) for k in ["pred", "wsim", "wattn", "sim_max", "attn_mean"]})
    print("\n== MAE prompt đúng sau gate (pos) và trung vị count prompt sai (neg) ==")
    cols = ["pred"] + [c for c in D.columns if c.startswith("g_")]
    for split, d in D.groupby("split"):
        p, q = d[d["kind"] == "pos"], d[d["kind"] == "neg"]
        T = pd.DataFrame({"MAE_pos": [(p[c] - p["gt"]).abs().mean() for c in cols],
                          "median_neg/pos": [np.median(q[c].values / np.clip(p[c].values, 1e-6, None)) for c in cols]},
                         index=cols)
        print(split, f"(n={len(p)})\n", T.round(3).to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "pilot_long.csv"
    if not f.exists():
        J = jobs()
        extract([j[1] for j in J])
        run(J).to_csv(f, index=False)
    analyze(pd.read_csv(f))
