"""A4 — Bỏ các cặp (class thật, class sai) thực chất không sai, rồi tính lại chỉ số + kiểm định.

Lý do: pool class sai của FSC-147-S v1 có từ đồng nghĩa / bao hàm (people↔folks, rose↔flowers,
cakes↔cupcakes) -> 73/196 ảnh ở lượt near được hỏi bằng prompt gần như đúng. Test không bị.
Định nghĩa chỉ số giống hệt ô 11 notebook 04.

Thêm (câu hỏi 4): ảnh FSC-147-S lấy từ FSC-147 nhưng gán class khác (thường số lượng nhỏ). Tương quan
số đếm prompt sai với số vật của class FSC-147 GỐC (vật chiếm ưu thế) -> model có đếm "vật nổi bật" không.

Chạy: python scripts/a4_clean.py  -> kaggle_outputs/04_A4/a4_metrics_clean.csv, a4_tests_clean.csv, a4_q4_orig.csv
"""
import json
import os
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr, wilcoxon

A4 = Path(__file__).resolve().parents[1] / "kaggle_outputs" / "04_A4"
ANN = Path(os.environ.get("T2I_CACHE", "D:/dev/school/cv++/t2i_local_cache")) / "data/FSC/FSC_147/annotation_FSC147_384.json"
BAD_PAIRS = [("people", "folks"), ("rose", "flowers"), ("cakes", "cupcakes")]


def metrics(g):
    return pd.Series(dict(
        n=len(g), mean_pos=g["pred_pos"].mean(), mean_neg=g["pred_neg"].mean(), median_neg=g["pred_neg"].median(),
        frac_neg_lt1=(g["pred_neg"] < 1).mean(),
        median_ratio=(g["pred_neg"] / g["pred_pos"].clip(lower=1e-6)).median(),
        frac_neg_lt_pos=(g["pred_neg"] < g["pred_pos"]).mean(),
        spearman_neg_gt=spearmanr(g["pred_neg"], g["gt"]).statistic,
        mean_sim=g["sim"].mean()))


L = pd.read_csv(A4 / "a4_long.csv")
bad = {frozenset(p) for p in BAD_PAIRS}
L["bad_pair"] = [frozenset((a, b)) in bad for a, b in zip(L["cls_true"], L["cls_neg"])]
print("số dòng bị bỏ:\n", L[L["bad_pair"]].groupby(["split", "template", "neg_type"]).size(), "\n")
C = L[~L["bad_pair"]]

M = C.groupby(["split", "template", "neg_type"])[list(C.columns)].apply(metrics).reset_index()
M.to_csv(A4 / "a4_metrics_clean.csv", index=False)
print(M.round(3).to_string(), "\n")

# Kiểm định cặp chỉ trên ảnh còn đủ cả hai lượt
P = C.pivot_table(index=["split", "name"], columns=["template", "neg_type"], values="pred_neg")
rows = []
for k in P.index.get_level_values("split").unique():
    for a, b, q in [(("T0", "near"), ("T0", "far"), "Q2 near vs far"),
                    (("T2", "random"), ("T0", "random"), "Q3 T2 vs T0")]:
        p = P.loc[k][[a, b]].dropna()
        x, y = p[a], p[b]
        rows.append(dict(split=k, test=q, n=len(p), mean_a=x.mean(), mean_b=y.mean(), median_diff=(x - y).median(),
                         frac_a_gt_b=(x > y).mean(), wilcoxon_p=wilcoxon(x, y).pvalue))
T = pd.DataFrame(rows)
T.to_csv(A4 / "a4_tests_clean.csv", index=False)
print(T.to_string())

# Câu hỏi 4 trên FSC-147-S v1: số đếm vs GT của S-v1 và vs số vật class FSC-147 gốc
ann = json.load(open(ANN))
S = C[C["split"] == "fsc147s_v1"].copy()
S["n_orig"] = [len(ann[f"{n}.jpg"]["points"]) for n in S["name"]]
q4 = [dict(template=t, neg_type=k, n=len(g),
           rho_neg_gt_s=spearmanr(g["pred_neg"], g["gt"]).statistic,
           rho_neg_n_orig=spearmanr(g["pred_neg"], g["n_orig"]).statistic,
           rho_pos_gt_s=spearmanr(g["pred_pos"], g["gt"]).statistic,
           rho_pos_n_orig=spearmanr(g["pred_pos"], g["n_orig"]).statistic)
      for (t, k), g in S.groupby(["template", "neg_type"])]
Q4 = pd.DataFrame(q4)
Q4.to_csv(A4 / "a4_q4_orig.csv", index=False)
print()
print(Q4.round(2).to_string())
