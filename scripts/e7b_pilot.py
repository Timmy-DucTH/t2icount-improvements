"""E7b pilot (local GPU) — gate density bằng attention KHÔNG min-max theo cửa sổ.

Cùng tập ảnh / class sai với e7_pilot.py (S-v1 193 ảnh + 100 ảnh val, prompt đúng + random).
Hai kiểu attention: raw (xác suất cross-attention thô) và img (min-max trên TOÀN ảnh thay vì từng cửa sổ).
Ra: <T2I_CACHE>/e7_pilot/pilot_b_long.csv; in AUROC và MAE/tỉ lệ sau gate theo ngưỡng.

Chạy: T2I_REPO=<repo đã vá> PYTHONUTF8=1 <venv>/python scripts/e7b_pilot.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e7_pilot import CHUNK, CKPT, IMG_DIR, OUT, SEED, extract, jobs  # noqa: E402

TH_RAW = [0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05]
TH_IMG = [0.1, 0.2, 0.3, 0.4, 0.5]


def run(J):
    import t2i_eval as E
    E.seed_all(SEED)
    model = E.load_model(str(CKPT))
    out = []
    for i, (split, n, c, g, cneg) in enumerate(J):
        x = E.TF(Image.open(IMG_DIR / f"{n}.jpg").convert("RGB")).unsqueeze(0).cuda()
        for kind, cls in [("pos", c), ("neg", cneg)]:
            cnt, den, _, _, _, raw = E.predict_maps(model, x, cls, E.make_mask(cls), chunk=CHUNK, raw_attn=True)
            img = (raw - raw.min()) / (raw.max() - raw.min() + 1e-7)
            w = den.clamp(min=0); ws = w.sum().clamp(min=1e-8)
            r = dict(split=split, name=n, cls=cls, kind=kind, gt=g, pred=cnt, raw_max=float(raw.max()),
                     raw_mean=float(raw.mean()), wraw=float((w * raw).sum() / ws), wimg=float((w * img).sum() / ws))
            r.update({f"g_raw_{t}": float((den * (raw > t)).sum()) for t in TH_RAW})
            r.update({f"g_img_{t}": float((den * (img > t)).sum()) for t in TH_IMG})
            out.append(r)
        if i % 50 == 0:
            print(i, len(J), split, n, flush=True)
    return pd.DataFrame(out)


def analyze(D):
    print("\n== AUROC (pos=1 vs neg=0) ==")
    for split, d in D.groupby("split"):
        y = (d["kind"] == "pos").astype(int)
        print(split, {k: round(roc_auc_score(y, d[k].fillna(0)), 3) for k in ["pred", "raw_max", "raw_mean", "wraw", "wimg"]})
    cols = ["pred"] + [c for c in D.columns if c.startswith("g_")]
    for split, d in D.groupby("split"):
        p, q = d[d["kind"] == "pos"], d[d["kind"] == "neg"]
        T = pd.DataFrame({"MAE_pos": [(p[c] - p["gt"]).abs().mean() for c in cols],
                          "mean_neg": [q[c].mean() for c in cols],
                          "median_neg/pos": [np.median(q[c].values / np.clip(p[c].values, 1e-6, None)) for c in cols]},
                         index=cols)
        print(f"\n{split} (n={len(p)})\n", T.round(3).to_string())


if __name__ == "__main__":
    f = OUT / "pilot_b_long.csv"
    if not f.exists():
        J = jobs()
        extract([j[1] for j in J])
        run(J).to_csv(f, index=False)
    analyze(pd.read_csv(f))
