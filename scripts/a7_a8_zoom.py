"""A7 (gating zoom thông minh) + A8 (median đa tỉ lệ) — chọn quy tắc trên val, áp một lần lên test.

Dữ liệu (đều stride 384, chỉ ảnh pred0 > 50 có zoom):
  val : results/baseline/fsc_val.csv (pred0), kaggle_outputs/01_A1_A3/val_zoom{1.5,2.0}_dense.csv,
        kaggle_outputs/02_A2/val_T2.csv (cho tín hiệu bất đồng prompt)
  test: results/baseline/fsc_test.csv, kaggle_outputs/08_A7_A8_A13/test_zoom{1.5,2.0}_dense.csv,
        kaggle_outputs/02_A2/final_fsc_test.csv (T2)
Quy tắc (không dùng GT):
  E3-384 (tham chiếu): zoom ×s nếu pred0 > τ
  A7: zoom ×s nếu pred0 > τ VÀ d > δ, với d = log1p(T2) − log1p(T0) (T2 "thấy nhiều vật hơn" T0 -> ảnh có
      thể bị đếm thiếu -> phóng to); thêm chiều ngược (d < δ) để val tự chọn
  A8: nếu pred0 > τ thì lấy median (hoặc mean) của {pred0, zoom ×1.5, zoom ×2}
Chọn theo MAE val trong từng họ (A7, A8); test chỉ đọc cấu hình đã chọn.

Chạy: python scripts/a7_a8_zoom.py -> kaggle_outputs/08_A7_A8_A13/a7_a8_candidates.csv, a7_a8_compare.csv
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
BL, K01, K02 = ROOT / "results" / "baseline", ROOT / "kaggle_outputs" / "01_A1_A3", ROOT / "kaggle_outputs" / "02_A2"
K08 = ROOT / "kaggle_outputs" / "08_A7_A8_A13"
TAUS = [50, 100, 150, 200, 300]
DELTAS = [-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2]
SCALES = [1.5, 2.0]


def load(split):
    if split == "val":
        f0, z, t2 = BL / "fsc_val.csv", [K01 / f"val_zoom{s}_dense.csv" for s in SCALES], K02 / "val_T2.csv"
    else:
        f0, z, t2 = BL / "fsc_test.csv", [K08 / f"test_zoom{s}_dense.csv" for s in SCALES], K02 / "final_fsc_test.csv"
    d = pd.read_csv(f0)[["name", "gt", "pred"]].rename(columns={"pred": "p0"}).set_index("name")
    d["t2"] = pd.read_csv(t2).set_index("name")["pred"]
    for s, f in zip(SCALES, z):
        d[f"z{s}"] = pd.read_csv(f).set_index("name")["pred"]
    d["d"] = np.log1p(d["t2"].clip(lower=0)) - np.log1p(d["p0"].clip(lower=0))
    return d


def rules():
    R = [("baseline", lambda d: d["p0"])]
    for s, tau in itertools.product(SCALES, TAUS):
        R.append((f"E3-384: x{s}, tau={tau}", lambda d, s=s, tau=tau: d[f"z{s}"].where(d["p0"] > tau, d["p0"])))
    for s, tau, dl, sign in itertools.product(SCALES, TAUS, DELTAS, [">", "<"]):
        def f(d, s=s, tau=tau, dl=dl, sign=sign):
            cond = (d["p0"] > tau) & ((d["d"] > dl) if sign == ">" else (d["d"] < dl))
            return d[f"z{s}"].where(cond, d["p0"])
        R.append((f"A7: x{s}, tau={tau}, d{sign}{dl}", f))
    for tau, agg in itertools.product(TAUS, ["median", "mean"]):
        def g(d, tau=tau, agg=agg):
            m = d[["p0", "z1.5", "z2.0"]].agg(agg, axis=1)
            return m.where(d["p0"] > tau, d["p0"])
        R.append((f"A8: {agg}, tau={tau}", g))
    return R


def mae(p, d):
    return float((p - d["gt"]).abs().mean())


V = load("val")
R = rules()
C = pd.DataFrame([dict(rule=n, family=n.split(":")[0], MAE_val=mae(f(V), V)) for n, f in R])
have_test = all((K08 / f"test_zoom{s}_dense.csv").exists() for s in SCALES)
if have_test:
    T = load("test")
    C["MAE_test"] = [mae(f(T), T) for _, f in R]   # chỉ để tham khảo / vẽ hình, không dùng để chọn
K08.mkdir(parents=True, exist_ok=True)
C.to_csv(K08 / "a7_a8_candidates.csv", index=False)

fn = dict(R)
best = {fam: g.loc[g["MAE_val"].idxmin(), "rule"] for fam, g in C.groupby("family") if fam != "baseline"}
print("Chọn trên val:", best, "\n")
print(C.groupby("family").apply(lambda g: g.nsmallest(3, "MAE_val"), include_groups=False).round(3).to_string(), "\n")

if have_test:
    rows = []
    for fam, rule in best.items():
        for split, d in [("val", V), ("test", T)]:
            p = fn[rule](d)
            ea, eb = (p - d["gt"]).abs(), (d["p0"] - d["gt"]).abs()
            rows.append(dict(family=fam, rule=rule, split=split, n=len(d), MAE_base=eb.mean(), MAE_new=ea.mean(),
                             RMSE_base=float(np.sqrt(((d["p0"] - d["gt"]) ** 2).mean())),
                             RMSE_new=float(np.sqrt(((p - d["gt"]) ** 2).mean())),
                             n_changed=int((p != d["p0"]).sum()), n_better=int((ea < eb).sum()),
                             n_worse=int((ea > eb).sum()),
                             wilcoxon_p=float(wilcoxon(ea, eb).pvalue) if (ea != eb).any() else np.nan))
    P = pd.DataFrame(rows)
    P.to_csv(K08 / "a7_a8_compare.csv", index=False)
    print(P.round(4).to_string())
else:
    print("Chưa có test_zoom*_dense.csv (notebook 08) -> chỉ chọn trên val.")
