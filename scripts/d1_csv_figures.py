"""D1 — Hình vẽ từ CSV (không cần GPU). Lưu PNG vào docs/figures/.

Chạy: python scripts/d1_csv_figures.py
Cần: results/baseline/ (commit) và kaggle_outputs/ (local, tải từ Kaggle).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
BL = ROOT / "results" / "baseline"
K01 = ROOT / "kaggle_outputs" / "01_A1_A3"
K02 = ROOT / "kaggle_outputs" / "02_A2"
K04 = ROOT / "kaggle_outputs" / "04_A4"
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Bảng màu tham chiếu (dataviz skill, light mode)
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
GRAY, INK, INK2, GRID = "#9c9c9c", "#191919", "#666666", "#e5e5e5"
DIVERGING = LinearSegmentedColormap.from_list("bwr_soft", [BLUE, "#efefef", RED])

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 11,
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})

GT_BINS = [0, 20, 50, 100, 200, 500, np.inf]
GT_LABELS = ["0–20", "20–50", "50–100", "100–200", "200–500", ">500"]


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("saved", name)


def e0_scatter():
    d = pd.read_csv(BL / "fsc_test.csv")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(d["gt"], d["pred"].clip(lower=0.5), s=10, color=BLUE, alpha=0.5, linewidths=0)
    lim = [0.5, 5000]
    ax.plot(lim, lim, color=INK2, lw=1, ls="--", label="pred = GT")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim,
           xlabel="GT (log)", ylabel="Dự đoán (log, 0 vẽ ở 0.5)",
           title="Baseline T2ICount — FSC-147 test (1190 ảnh)")
    for name, txt in [(1123, "markers 1123"), (7171, "legos 7171"), (7042, "sheep 7042")]:
        r = d[d["name"] == name].iloc[0]
        ax.annotate(txt, (r["gt"], max(r["pred"], 0.5)), xytext=(6, 6),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.legend(loc="upper left", frameon=False)
    save(fig, "e0_scatter_test.png")


def e0_bias():
    rows = []
    for split, f in [("val", "fsc_val.csv"), ("test", "fsc_test.csv")]:
        d = pd.read_csv(BL / f)
        d["bin"] = pd.cut(d["gt"], GT_BINS, labels=GT_LABELS, include_lowest=True)  # nhóm (a, b] như README 5.2
        g = d.assign(err=d["pred"] - d["gt"]).groupby("bin", observed=False)["err"].agg(["mean", "size"])
        rows.append(g.assign(split=split))
    g = pd.concat(rows).reset_index()
    x = np.arange(len(GT_LABELS))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, (split, c) in enumerate([("val", BLUE), ("test", ORANGE)]):
        s = g[g["split"] == split]
        bars = ax.bar(x + (i - 0.5) * 0.38, s["mean"], 0.36, color=c, label=split)
        for b, v, n in zip(bars, s["mean"], s["size"]):
            if abs(v) > 30:
                ax.annotate(f"{v:+.0f}", (b.get_x() + b.get_width() / 2, v), ha="center",
                            va="top" if v < 0 else "bottom", fontsize=8, color=INK,
                            xytext=(0, -3 if v < 0 else 3), textcoords="offset points")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, GT_LABELS)
    ax.set(xlabel="Nhóm GT", ylabel="Bias trung bình (pred − GT)",
           title="Baseline: ảnh đông bị đếm thiếu có hệ thống")
    ax.legend(frameon=False)
    save(fig, "e0_bias_by_gt.png")


def e3_tau():
    c = pd.read_csv(K01 / "val_candidates.csv")
    s = c[c["base"] == "s384"]
    none = s[s["zoom_scale"].isna()]["MAE"].iloc[0]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for z, col in [(1.5, AQUA), (2.0, BLUE)]:
        t = s[s["zoom_scale"] == z].sort_values("tau")
        ax.plot(t["tau"], t["MAE"], color=col, lw=2, marker="o", ms=6, label=f"zoom ×{z}")
    ax.axhline(none, color=GRAY, lw=1.5, ls="--", label=f"không zoom ({none:.2f})")
    best = s.loc[s["MAE"].idxmin()]
    ax.annotate(f"chọn τ={best['tau']:.0f}: {best['MAE']:.2f}", (best["tau"], best["MAE"]),
                xytext=(0, 12), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set(xlabel="Ngưỡng τ (zoom khi pred0 > τ)", ylabel="MAE val",
           title="Adaptive zoom trên val (stride 384)")
    ax.legend(frameon=False)
    save(fig, "e3_tau_curve.png")


def e3_control():
    bl = pd.read_csv(BL / "fsc_val.csv")[["name", "pred"]].rename(columns={"pred": "pred0"})
    rows = []
    for lab, f in [("baseline", None), ("×1.5", "val_zoom1.5_control.csv"), ("×2", "val_zoom2.0_control.csv")]:
        d = pd.read_csv(K01 / "val_zoom2.0_control.csv")[["name", "gt"]].merge(bl, on="name")
        p = d["pred0"] if f is None else d[["name"]].merge(pd.read_csv(K01 / f), on="name")["pred"]
        rows.append((lab, (p - d["gt"]).abs().mean(), (p - d["gt"]).mean()))
    labs, mae, bias = zip(*rows)
    cols = [GRAY, AQUA, BLUE]
    fig, axs = plt.subplots(1, 2, figsize=(7, 3.2))
    for ax, v, t in [(axs[0], mae, "MAE"), (axs[1], bias, "Bias (pred − GT)")]:
        bars = ax.bar(labs, v, color=cols, width=0.6)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, color=INK, padding=2)
        ax.set_title(t)
    fig.suptitle("Đối chứng: phóng to 150 ảnh val thưa (pred0 ≤ 50) làm tệ hơn", color=INK, y=1.03)
    save(fig, "e3_control_sparse.png")


def e5_candidates():
    c = pd.read_csv(K02 / "val_candidates.csv").sort_values("MAE", ascending=False)
    lab = [t if a == "single" else f"{a}({t})" for t, a in zip(c["templates"], c["agg"])]
    cols = [GRAY if t == "T0" else (BLUE if a == "single" else AQUA) for t, a in zip(c["templates"], c["agg"])]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bars = ax.barh(lab, c["MAE"], color=cols, height=0.6)
    ax.bar_label(bars, fmt="%.2f", fontsize=8, color=INK, padding=2)
    ax.set_xlim(13, c["MAE"].max() + 0.6)
    ax.set(xlabel="MAE val (trục bắt đầu ở 13)", title="9 ứng viên prompt trên val (xám = baseline T0)")
    ax.grid(axis="y", visible=False)
    save(fig, "e5_candidates.png")


def e5_heatmap():
    d = pd.read_csv(K02 / "val_per_class.csv")
    ts = ["T1", "T2", "T3", "T4"]
    delta = d[ts].sub(d["T0"], axis=0)
    order = delta["T2"].sort_values().index
    m = delta.loc[order].values
    lim = np.nanpercentile(np.abs(m), 95)
    fig, ax = plt.subplots(figsize=(4.6, 8))
    im = ax.imshow(m, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(len(ts)), ts)
    ax.set_yticks(range(len(order)), [f"{p} ({n})" for p, n in zip(d.loc[order, "prompt"], d.loc[order, "n"])], fontsize=8)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, extend="both")
    cb.set_label("ΔMAE so với T0 (xanh = tốt hơn)")
    ax.set_title("ΔMAE theo class × template (val)")
    save(fig, "e5_class_template_heatmap.png")


def e2_flip():
    bl = pd.read_csv(BL / "fsc_val.csv")[["name", "pred"]]
    d = bl.merge(pd.read_csv(K01 / "val_flip.csv")[["name", "pred"]], on="name", suffixes=("_bl", "_flip"))
    rel = (d["pred_flip"] - d["pred_bl"]).abs() / d["pred_bl"].clip(lower=1)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(d["pred_bl"].clip(lower=0.5), d["pred_flip"].clip(lower=0.5), s=10, color=BLUE, alpha=0.5, linewidths=0)
    lim = [0.5, 3000]
    ax.plot(lim, lim, color=INK2, lw=1, ls="--", label="y = x")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Dự đoán baseline (log)",
           ylabel="Dự đoán TTA lật ngang (log)",
           title=f"Lật ngang gần như không đổi dự đoán (val, {len(d)} ảnh)")
    ax.text(0.97, 0.03, f"lệch tương đối trung vị {rel.median():.1%}", transform=ax.transAxes,
            ha="right", fontsize=8, color=INK)
    ax.legend(loc="upper left", frameon=False)
    save(fig, "e2_flip_scatter.png")


def e6_neg_types():
    """Tỉ lệ trung vị pred(prompt sai) / pred(prompt đúng); từ a4_metrics_clean.csv (scripts/a4_clean.py)."""
    m = pd.read_csv(K04 / "a4_metrics_clean.csv")
    runs = [("T0", "near", "near"), ("T0", "random", "random"), ("T0", "far", "far"), ("T2", "random", "T2 + random")]
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
    for ax, (split, title) in zip(axs, [("fsc_test", "FSC-147 test (1190 ảnh)"), ("fsc147s_v1", "FSC-147-S v1 (lọc cặp đồng nghĩa; near n=123)")]):
        d = m[m["split"] == split].set_index(["template", "neg_type"])
        v = [d.loc[(t, k), "median_ratio"] for t, k, _ in runs]
        bars = ax.bar([lab for _, _, lab in runs], v, color=[BLUE, BLUE, BLUE, AQUA], width=0.6)
        ax.bar_label(bars, labels=[f"{x:.2f}" for x in v], fontsize=8, color=INK, padding=2)
        ax.axhline(1, color=INK2, lw=1, ls="--")
        ax.set_title(title)
    axs[0].set_ylabel("Trung vị pred(sai) / pred(đúng)")
    fig.suptitle("Prompt sai class (đường đứt = đếm như prompt đúng): class gần nghĩa vẫn được đếm", color=INK, y=1.02)
    save(fig, "e6_neg_types.png")


def e7_theta_curve():
    """ΔMAE (%) so với baseline theo ngưỡng attn của gate E7, 4 tập; θ chọn trên val đánh dấu."""
    c = pd.read_csv(ROOT / "kaggle_outputs" / "05_E7" / "candidates.csv").set_index("cand")
    th = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for col, lab, colr in [("MAE", "val (chọn θ)", BLUE), ("MAE_fsc_test", "test", ORANGE),
                           ("MAE_fsc147s_v1", "FSC-147-S v1", AQUA), ("MAE_fsc147s_v2", "FSC-147-S v2", GRAY)]:
        y = [(c.loc[f"attn>{t}", col] / c.loc["baseline", col] - 1) * 100 for t in th]
        ax.plot(th, y, color=colr, lw=2, marker="o", ms=6, label=lab)
    ax.axhline(0, color=INK2, lw=1, ls="--")
    ax.axvline(0.15, color=GRAY, lw=1)
    ax.annotate("θ = 0.15 (MAE val thấp nhất)", (0.15, 60), xytext=(5, 0), textcoords="offset points", fontsize=8, color=INK)
    ax.set_ylim(-45, 70)
    ax.set(xlabel="Ngưỡng θ: chỉ cộng density nơi cross-attention > θ", ylabel="ΔMAE so với baseline (%)",
           title="E7: gate theo attention — θ lớn giúp FSC-147-S nhưng hại val/test")
    ax.legend(frameon=False, loc="lower left")
    save(fig, "e7_theta_curve.png")


if __name__ == "__main__":
    e0_scatter(); e0_bias(); e2_flip(); e3_tau(); e3_control(); e5_candidates(); e5_heatmap(); e6_neg_types()
    e7_theta_curve()
