"""A6 — Độ bất đồng giữa các prompt template làm điểm bất định (phân tích, không cần GPU).

u = độ lệch giữa số đếm của các template, đo trên thang log1p (chuẩn hóa theo cỡ số đếm):
  - val : std của log1p(pred) qua T0..T4 ("u5"), và |log1p T0 − log1p T2| ("u2")
  - test: chỉ có T0 (baseline) và T2 (final notebook 02) -> chỉ "u2"
Đường risk–coverage: giữ lại x% ảnh có u nhỏ nhất, lỗi của T0 (baseline) trên phần giữ lại.
So với: oracle (bỏ ảnh lỗi lớn nhất trước), ngẫu nhiên, và "pred0 lớn" (ảnh đông lỗi tuyệt đối lớn —
đối chứng xem u có hơn gì việc chỉ nhìn cỡ số đếm). Lỗi đo bằng MAE và lỗi tương đối |e|/max(GT,1).
AURC = diện tích dưới đường (nhỏ hơn = tốt hơn).

Chạy: python scripts/a6_prompt_disagreement.py
Ra: kaggle_outputs/02_A2/a6_aurc.csv; docs/figures/e5_risk_coverage.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
BL = ROOT / "results" / "baseline"
K02 = ROOT / "kaggle_outputs" / "02_A2"
OUT = ROOT / "docs" / "figures"
SEED, N_RAND = 42, 200
COV = np.linspace(0.05, 1.0, 96)
BLUE, ORANGE, AQUA, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666", "#e5e5e5"


def load():
    v = pd.read_csv(BL / "fsc_val.csv")[["name", "gt", "pred"]].rename(columns={"pred": "T0"})
    for k in ["T1", "T2", "T3", "T4"]:
        v = v.merge(pd.read_csv(K02 / f"val_{k}.csv")[["name", "pred"]].rename(columns={"pred": k}), on="name")
    t = pd.read_csv(BL / "fsc_test.csv")[["name", "gt", "pred"]].rename(columns={"pred": "T0"})
    t = t.merge(pd.read_csv(K02 / "final_fsc_test.csv")[["name", "pred"]].rename(columns={"pred": "T2"}), on="name")
    lv = np.log1p(v[["T0", "T1", "T2", "T3", "T4"]].clip(lower=0))
    v["u5"] = lv.std(axis=1)
    for d in (v, t):
        d["u2"] = (np.log1p(d["T0"].clip(lower=0)) - np.log1p(d["T2"].clip(lower=0))).abs()
        d["abs_err"] = (d["T0"] - d["gt"]).abs()
        d["rel_err"] = d["abs_err"] / d["gt"].clip(lower=1)
    return v, t


def curve(err, score):
    """Lỗi trung bình khi giữ lại phần ảnh có score nhỏ nhất, theo COV."""
    e = err.values[np.argsort(score.values, kind="stable")]
    cm = np.cumsum(e) / np.arange(1, len(e) + 1)
    return cm[np.maximum(1, np.round(COV * len(e)).astype(int)) - 1]


def aurc(c):
    return float(np.trapezoid(c, COV) / (COV[-1] - COV[0]))


def rand_curve(err):
    rng = np.random.default_rng(SEED)
    return np.mean([curve(err, pd.Series(rng.random(len(err)))) for _ in range(N_RAND)], axis=0)


v, t = load()
rows, curves = [], {}
for split, d, scores in [("val", v, ["u5", "u2"]), ("test", t, ["u2"])]:
    for metric in ["abs_err", "rel_err"]:
        err = d[metric]
        cs = {s: curve(err, d[s]) for s in scores}
        cs["pred0 lớn"] = curve(err, d["T0"])
        cs["ngẫu nhiên"] = rand_curve(err)
        cs["oracle"] = curve(err, err)
        curves[(split, metric)] = cs
        for s, c in cs.items():
            rows.append(dict(split=split, metric=metric, score=s, AURC=aurc(c),
                             err_at_80=c[np.argmin(np.abs(COV - 0.8))], err_at_100=c[-1],
                             spearman_u_err=spearmanr(d[s], err).statistic if s in scores else np.nan))
A = pd.DataFrame(rows)
A.to_csv(K02 / "a6_aurc.csv", index=False)
print(A.round(3).to_string())

# ---- hình: test MAE + test lỗi tương đối (u2), val u5 ở bảng ----
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True})
style = {"u5": (BLUE, "-", "bất đồng T0–T4"), "u2": (BLUE, "-", "bất đồng T0–T2"),
         "pred0 lớn": (ORANGE, "-", "bỏ ảnh pred0 lớn trước"), "ngẫu nhiên": (GRAY, "--", "ngẫu nhiên"),
         "oracle": (AQUA, ":", "oracle (biết lỗi)")}
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, (split, metric, title) in zip(axs, [("val", "rel_err", "Val — lỗi tương đối, T0–T4"),
                                            ("test", "abs_err", "Test — MAE, T0–T2"),
                                            ("test", "rel_err", "Test — lỗi tương đối, T0–T2")]):
    for s, c in curves[(split, metric)].items():
        if split == "val" and s == "u2":
            continue
        col, ls, lab = style[s]
        ax.plot(COV * 100, c, color=col, ls=ls, lw=2, label=lab)
    ax.set(title=title, xlabel="Độ phủ (% ảnh giữ lại, bất định thấp trước)",
           ylabel="MAE baseline" if metric == "abs_err" else "Lỗi tương đối trung bình")
axs[0].legend(frameon=False, fontsize=8)
fig.suptitle("Risk–coverage: dùng độ bất đồng giữa các prompt để bỏ ảnh đáng ngờ", color=INK, y=1.02)
fig.tight_layout()
fig.savefig(OUT / "e5_risk_coverage.png", dpi=200, bbox_inches="tight")
print("saved e5_risk_coverage.png")
