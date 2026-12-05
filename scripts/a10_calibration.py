"""A10 — Hiệu chỉnh số đếm hậu kỳ, khớp trên val, áp lên test (không cần GPU).

Hai cách: (1) nhân hệ số a cho ảnh pred > τ (a chọn trên val, lưới 1.00–1.60);
(2) isotonic regression log1p(pred) -> log1p(GT) khớp trên val.
Kiểm định Wilcoxon cặp |lỗi| với baseline trên test.

Chạy: python scripts/a10_calibration.py  -> results in ra màn hình + kaggle_outputs/a10_calibration.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
BL = ROOT / "results" / "baseline"
TAUS = [50, 100, 200, 300, 500]
A_GRID = np.round(np.arange(1.0, 1.601, 0.01), 2)

v, t = pd.read_csv(BL / "fsc_val.csv"), pd.read_csv(BL / "fsc_test.csv")


def score(p, g):
    e = p - g
    return float(np.abs(e).mean()), float(np.sqrt((e ** 2).mean()))


def pval(p, d):
    a, b = np.abs(p - d["gt"]), np.abs(d["pred"] - d["gt"])
    return float(wilcoxon(a, b).pvalue) if (a != b).any() else np.nan


rows = [dict(method="baseline", param="", val_MAE=score(v["pred"], v["gt"])[0],
             test_MAE=score(t["pred"], t["gt"])[0], test_RMSE=score(t["pred"], t["gt"])[1], p=np.nan)]
for tau in TAUS:
    mv = v["pred"] > tau
    a = min(A_GRID, key=lambda a: score(np.where(mv, v["pred"] * a, v["pred"]), v["gt"])[0])
    pv = np.where(mv, v["pred"] * a, v["pred"])
    pt = np.where(t["pred"] > tau, t["pred"] * a, t["pred"])
    rows.append(dict(method="scale", param=f"tau={tau}, a={a}", val_MAE=score(pv, v["gt"])[0],
                     test_MAE=score(pt, t["gt"])[0], test_RMSE=score(pt, t["gt"])[1], p=pval(pt, t)))
ir = IsotonicRegression(out_of_bounds="clip").fit(np.log1p(v["pred"].clip(lower=0)), np.log1p(v["gt"]))
pv = np.expm1(ir.predict(np.log1p(v["pred"].clip(lower=0))))
pt = np.expm1(ir.predict(np.log1p(t["pred"].clip(lower=0))))
rows.append(dict(method="isotonic", param="log1p", val_MAE=score(pv, v["gt"])[0],
                 test_MAE=score(pt, t["gt"])[0], test_RMSE=score(pt, t["gt"])[1], p=pval(pt, t)))
R = pd.DataFrame(rows)
R.to_csv(ROOT / "kaggle_outputs" / "a10_calibration.csv", index=False)
print(R.round(4).to_string())
