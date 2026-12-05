"""D1 — Density map của các ảnh tiêu biểu (chạy local, GPU, fp32 trừ lượt fp16).

Bước 1 (GPU): chạy model, lưu density map vào CACHE (.npz). Bước 2: vẽ PNG vào docs/figures/.
Chạy lại chỉ vẽ lại nếu .npz đã có (xóa CACHE để chạy lại model).

Chạy: T2I_REPO=<repo T2ICount đã vá> <venv>/python scripts/d1_density_maps.py
"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

# ---- config ----
CACHE_ROOT = Path(os.environ.get("T2I_CACHE", "D:/dev/school/cv++/t2i_local_cache"))
CKPT = CACHE_ROOT / "best_model_paper.pth"
DATA = CACHE_ROOT / "data" / "FSC"
CACHE = CACHE_ROOT / "d1_maps"
CHUNK = 1          # GPU 6 GB: chunk=1
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
T2 = "a photo of a number of {cls}"

# Mỗi lượt: (ảnh, class, nhãn, kwargs của predict, template, số đếm Kaggle để đối chiếu)
RUNS = {
    "phones_6894": ("6894", "phones", [
        ("T0, stride 384 (baseline)", dict(), None, 1.3897),
        ("T0, stride 192 (E1)", dict(stride=192), None, 65.6661),
        ("T2 'a number of', stride 384 (E5)", dict(), T2, 164.7592)]),
    "sheep_7639": ("7639", "sheep", [
        ("baseline", dict(), None, None),
        ("adaptive zoom ×2 (E3)", dict(scale=2.0), None, 55.4308)]),
    "apples_2219": ("2219", "apples", [
        ("baseline", dict(), None, None),
        ("adaptive zoom ×2 (E3)", dict(scale=2.0), None, 18.7173)]),
    "markers_1123": ("1123", "markers", [("baseline", dict(), None, None)]),
    "legos_7171": ("7171", "legos", [("baseline", dict(), None, None)]),
    "sheep_7042": ("7042", "sheep", [("baseline", dict(), None, None)]),
    "seagulls_190": ("190", "seagulls", [
        ("fp32", dict(), None, None),
        ("fp16 có vá (e)", dict(amp=True), None, 11.7229)]),
    # E6 (A4): kwargs "cls" = hỏi bằng class khác (class sai)
    "apples_6281": ("6281", "apples", [
        ("prompt đúng: apples", dict(), None, None),
        ("near: strawberries", dict(cls="strawberries"), None, 633.6725),
        ("far: stamps", dict(cls="stamps"), None, 0.0)]),
    "people_81": ("81", "people", [
        ("prompt đúng: people", dict(), None, None),
        ("far: eggs", dict(cls="eggs"), None, 498.9058)]),
}
BASELINE_CSV = ["fsc_val.csv", "fsc_test.csv", "fsc147s_v1.csv"]
# Ảnh của FSC-147-S: class và GT khác annotation FSC-147 gốc (6894: gốc đếm quân cờ, S-v1 đếm điện thoại)
SUBSET_JSON = Path(os.environ.get("T2I_REPO", CACHE_ROOT / "T2ICount")) / "asset" / "FSC-147-S-v1.json"
SUBSET_KEYS = {"phones_6894", "people_81"}

INK, INK2, ORANGE = "#191919", "#666666", "#f47230"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0f4a96", "#0e3d7e"])


def compute():
    """Chạy model cho các lượt chưa có trong CACHE; trả về dict name -> list[(label, count, den)]."""
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [k for k in RUNS if not (CACHE / f"{k}.npz").exists()]
    if todo:
        import torch
        import t2i_eval as E
        E.seed_all(SEED)
        model = E.load_model(str(CKPT))
        for k in todo:
            img_id, cls, runs = RUNS[k]
            img = E.TF(Image.open(DATA / "images_384_VarV2" / f"{img_id}.jpg").convert("RGB")).unsqueeze(0).cuda()
            out = {}
            for i, (lab, kw, tpl, _) in enumerate(runs):
                kw = dict(kw)
                c_ = kw.pop("cls", cls)
                prompt, mask = (c_, E.make_mask(c_)) if tpl is None else E.make_mask_template(tpl, c_)
                c, den, _ = E.predict(model, img, prompt, mask, chunk=CHUNK, **kw)
                out[f"den{i}"] = den[0, 0].cpu().numpy()
                out[f"cnt{i}"] = c
                print(f"{k:14s} {lab:36s} count={c:.4f}")
            np.savez_compressed(CACHE / f"{k}.npz", **out)
            torch.cuda.empty_cache()
    return {k: np.load(CACHE / f"{k}.npz") for k in RUNS}


def check(maps):
    """Đối chiếu số đếm local với CSV Kaggle (baseline + số ghi trong RUNS)."""
    bl = pd.concat([pd.read_csv(ROOT / "results" / "baseline" / f) for f in BASELINE_CSV])
    bl["name"] = bl["name"].astype(str)
    print(f"\n{'ảnh':14s} {'lượt':36s} {'local':>9s} {'kaggle':>9s} {'lệch':>7s}")
    for k, (img_id, _, runs) in RUNS.items():
        for i, (lab, _, _, ref) in enumerate(runs):
            if ref is None:
                ref = bl.loc[bl["name"] == img_id, "pred"].iloc[0]
            c = float(maps[k][f"cnt{i}"])
            print(f"{k:14s} {lab:36s} {c:9.2f} {ref:9.2f} {abs(c - ref):7.3f}")


def gt_points(img_id):
    ann = json.load(open(DATA / "FSC_147" / "annotation_FSC147_384.json"))
    return np.array(ann[f"{img_id}.jpg"]["points"])


def plot(keys, maps, fname, title):
    """Mỗi ảnh một hàng: ảnh gốc + điểm GT | density map từng lượt (cùng thang màu trong hàng)."""
    ncol = 1 + max(len(RUNS[k][2]) for k in keys)
    fig, axs = plt.subplots(len(keys), ncol, figsize=(3.6 * ncol, 2.5 * len(keys)), squeeze=False)
    for r, k in enumerate(keys):
        img_id, cls, runs = RUNS[k]
        im = np.asarray(Image.open(DATA / "images_384_VarV2" / f"{img_id}.jpg").convert("RGB"))
        axs[r, 0].imshow(im)
        if k in SUBSET_KEYS:   # không có điểm GT cho class mới -> chỉ ghi số
            gt = json.load(open(SUBSET_JSON))[f"{img_id}.jpg"]["count"]
            axs[r, 0].set_title(f"{cls} {img_id} — GT {gt} (FSC-147-S v1)", fontsize=9, color=INK)
        else:
            pts = gt_points(img_id)
            axs[r, 0].scatter(pts[:, 0], pts[:, 1], s=4, c=ORANGE, linewidths=0)
            axs[r, 0].set_title(f"{cls} {img_id} — GT {len(pts)} (điểm cam)", fontsize=9, color=INK)
        dens = [maps[k][f"den{i}"] for i in range(len(runs))]
        vmax = max(d.max() for d in dens)
        for i, (lab, kw, _, _) in enumerate(runs):
            d = dens[i]
            # Lượt zoom: density map lớn hơn ảnh gốc -> vẽ cùng khung hình
            axs[r, i + 1].imshow(d, cmap=SEQ, vmin=0, vmax=vmax, extent=(0, im.shape[1], im.shape[0], 0))
            axs[r, i + 1].set_title(f"{lab}\nđếm {float(maps[k][f'cnt{i}']):.1f}", fontsize=9, color=INK)
        for ax in axs[r]:
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        for ax in axs[r, len(runs) + 1:]:
            ax.axis("off")
    fig.tight_layout()
    fig.suptitle(title, color=INK, fontsize=11, y=1.0 + 0.12 / len(keys))
    fig.savefig(OUT / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", fname)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    maps = compute()
    check(maps)
    plot(["phones_6894"], maps, "e1_e5_phones_6894.png",
         "Phones 6894 (GT 1): stride 192 và prompt 'a number of' làm model đếm quân cờ thay vì điện thoại")
    plot(["sheep_7639", "apples_2219"], maps, "e3_zoom_examples.png",
         "Adaptive zoom ×2: tốt lên (sheep 7639) và tệ đi (apples 2219)")
    plot(["markers_1123", "legos_7171", "sheep_7042"], maps, "e0_failures.png",
         "Lỗi baseline: đếm thiếu ảnh rất đông, đếm nhầm vật thể, bỏ sót hoàn toàn")
    plot(["apples_6281", "people_81"], maps, "e6_wrong_prompt.png",
         "Prompt sai: class gần nghĩa vẫn được đếm; ảnh ít vật thì model đếm vật nổi bật (81: cà chua)")
    plot(["seagulls_190"], maps, "e4_seagulls_fp16.png",
         "Seagulls 190: fp16 có vá (e) cho density map như fp32")
