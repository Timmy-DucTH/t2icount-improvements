"""A9 — Độ nhạy text theo khoảng cách ngữ nghĩa (mở rộng E6, không cần GPU).

Từ a4_long.csv (T0, bỏ cặp đồng nghĩa như a4_clean.py): tỉ lệ pred(prompt sai)/pred(prompt đúng) theo
cosine embedding text của cặp class (cột sim, cùng embedding model dùng để chọn near/far ở A4).
Ngưỡng "bắt đầu nhầm" = sim nhỏ nhất mà trung vị tỉ lệ ≥ 0.5 (nội suy tuyến tính giữa các bin),
CI 95% bằng bootstrap theo ảnh.
Kiểm tra độ bền: chỉ dùng lượt random (far gần như chỉ vài class nên dễ gây nhiễu).

Chạy: python scripts/a9_semantic_distance.py
Ra: kaggle_outputs/04_A4/a9_ratio_by_sim.csv, a9_threshold.csv; docs/figures/e6_ratio_vs_sim.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A4 = ROOT / "kaggle_outputs" / "04_A4"
OUT = ROOT / "docs" / "figures"
BAD_PAIRS = [("people", "folks"), ("rose", "flowers"), ("cakes", "cupcakes")]   # = scripts/a4_clean.py
EDGES = np.round(np.arange(0.075, 0.626, 0.05), 3)
MIN_N = 15          # bin ít hơn MIN_N cặp thì bỏ
N_BOOT, SEED = 1000, 42
BLUE, AQUA, INK, INK2, GRAY, GRID = "#257de0", "#00b894", "#191919", "#666666", "#9c9c9c", "#e5e5e5"


def binned(d):
    d = d.assign(bin=pd.cut(d["sim"], EDGES))
    g = d.groupby("bin", observed=True)["ratio"].agg(n="size", median="median",
                                                    q25=lambda x: x.quantile(.25), q75=lambda x: x.quantile(.75))
    g = g[g["n"] >= MIN_N].reset_index()
    g["sim_mid"] = [iv.mid for iv in g["bin"]]
    return g


def threshold(g, level=0.5):
    """sim đầu tiên mà trung vị tỉ lệ vượt level (nội suy tuyến tính); NaN nếu không cắt."""
    x, y = g["sim_mid"].values, g["median"].values
    for i in range(1, len(x)):
        if y[i - 1] < level <= y[i]:
            return x[i - 1] + (level - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1])
    return np.nan


def boot_ci(d):
    rng = np.random.default_rng(SEED)
    names = d["name"].unique()
    by = {n: g for n, g in d.groupby("name")}
    ts = [threshold(binned(pd.concat([by[n] for n in rng.choice(names, len(names))]))) for _ in range(N_BOOT)]
    ts = np.array(ts)
    return np.nanpercentile(ts, 2.5), np.nanpercentile(ts, 97.5), np.isnan(ts).mean()


L = pd.read_csv(A4 / "a4_long.csv")
L = L[L["template"] == "T0"]
bad = {frozenset(p) for p in BAD_PAIRS}
L = L[[frozenset((a, b)) not in bad for a, b in zip(L["cls_true"], L["cls_neg"])]].copy()
L["ratio"] = L["pred_neg"] / L["pred_pos"].clip(lower=1e-6)

rows, trs = [], []
for split in ["fsc_test", "fsc147s_v1"]:
    for sub, d in [("all", L[L["split"] == split]), ("random", L[(L["split"] == split) & (L["neg_type"] == "random")])]:
        g = binned(d)
        rows.append(g.assign(split=split, subset=sub))
        t = threshold(g)
        lo, hi, frac_nan = boot_ci(d) if not np.isnan(t) else (np.nan, np.nan, 1.0)
        trs.append(dict(split=split, subset=sub, n_pairs=len(d), sim_threshold=t, ci_lo=lo, ci_hi=hi,
                        boot_frac_no_cross=frac_nan))
R = pd.concat(rows)
R.drop(columns="bin").to_csv(A4 / "a9_ratio_by_sim.csv", index=False)
T = pd.DataFrame(trs)
T.to_csv(A4 / "a9_threshold.csv", index=False)
print(R.drop(columns="bin").round(3).to_string(), "\n")
print(T.round(3).to_string())

# ---- hình ----
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True})
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, (split, title) in zip(axs, [("fsc_test", "FSC-147 test"), ("fsc147s_v1", "FSC-147-S v1 (lọc cặp đồng nghĩa)")]):
    for sub, col, lab in [("all", BLUE, "near + random + far"), ("random", AQUA, "chỉ random")]:
        g = R[(R["split"] == split) & (R["subset"] == sub)]
        ax.plot(g["sim_mid"], g["median"], color=col, lw=2, marker="o", ms=6, label=lab)
        if sub == "all":
            ax.fill_between(g["sim_mid"], g["q25"], g["q75"], color=col, alpha=0.15, linewidth=0)
    ax.axhline(1, color=INK2, lw=1, ls="--")
    t = T[(T["split"] == split) & (T["subset"] == "all")].iloc[0]
    if t["boot_frac_no_cross"] < 0.05:   # S-v1: ngưỡng không ổn định (23% mẫu bootstrap không cắt 0.5) -> không vẽ
        ax.axvline(t["sim_threshold"], color=GRAY, lw=1)
        ax.annotate(f"trung vị = 0.5 tại cos ≈ {t['sim_threshold']:.2f}\n(CI 95% {t['ci_lo']:.2f}–{t['ci_hi']:.2f})",
                    (t["sim_threshold"], 0.5), xytext=(8, -30), textcoords="offset points", fontsize=8, color=INK)
    ax.set(title=title, xlabel="Cosine embedding text của (class đúng, class sai)", ylim=(-0.05, 1.6))
axs[0].set_ylabel("pred(sai) / pred(đúng), trung vị (dải = IQR)")
axs[0].legend(frameon=False, loc="upper left")
fig.suptitle("Class càng gần nghĩa càng bị đếm như class đúng; ở FSC-147-S thì gần như mọi class sai đều được đếm",
             color=INK, y=1.02)
fig.savefig(OUT / "e6_ratio_vs_sim.png", dpi=200, bbox_inches="tight")
print("saved e6_ratio_vs_sim.png")
