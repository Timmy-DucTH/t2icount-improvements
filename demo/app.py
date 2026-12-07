"""D4 — Demo Gradio cho T2ICount (đếm vật thể theo text): chạy cùng lúc baseline và các phương pháp đã thử
(E1, E2, E3, E5, E7) trên một ảnh, hiển thị density map + số đếm cạnh nhau để so sánh.

Chạy (local, GPU):
  T2I_REPO=<repo T2ICount đã vá> PYTHONUTF8=1 <venv>/python demo/app.py
Cần: gradio<6 (gradio 6 đòi huggingface-hub >= 1.0, xung đột transformers 4.57).
"""
import os
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t2i_eval as E  # noqa: E402

# ---- config ----
CACHE_ROOT = Path(os.environ.get("T2I_CACHE", "D:/dev/school/cv++/t2i_local_cache"))
CKPT = CACHE_ROOT / "best_model_paper.pth"
IMG_DIR = CACHE_ROOT / "data" / "FSC" / "images_384_VarV2"
HEIGHT = 384       # ảnh FSC-147 (images_384_VarV2) có chiều cao 384 -> đưa ảnh upload về cùng cỡ
CHUNK = 1          # GPU 6 GB
SEED = 42
# fp16 trên GPU < 8 GB: VRAM đỉnh 6.8 GB tràn sang RAM -> chậm (6 s/ảnh) và làm chậm luôn các lượt
# fp32 sau đó (đo 05/12 trên RTX 4050 6 GB). Chỉ cho bật fp16 khi GPU đủ lớn (T4 16 GB: nhanh 2.8×).
FP16_OK = torch.cuda.get_device_properties(0).total_memory >= 8e9
T2 = "a photo of a number of {cls}"
ZOOM_TAU = 200     # E3: cấu hình chọn trên val (notebook 01)
ATTN_TH = 0.15     # E7: ngưỡng chọn trên val (notebook 05)
# (ảnh, class, GT) — các ca đã phân tích ở D1; chỉ hiện ảnh có trong máy (ảnh dataset không commit).
# GT từ annotation FSC-147; phones 6894 là ca FSC-147-S (ảnh bàn cờ vây, hỏi "phones", GT 1).
EXAMPLES = [("190", "seagulls", 13), ("6894", "phones", 1), ("7171", "legos", 13), ("7639", "sheep", 20),
            ("2219", "apples", 356)]

SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#6aabf1", "#257de0", "#0f4a96", "#0e3d7e"])

E.seed_all(SEED)
MODEL = E.load_model(str(CKPT))


def overlay(img, den):
    """Phủ density map (chuẩn hóa theo max của chính nó) lên ảnh xám; vùng density ~0 giữ nguyên ảnh."""
    d = den / den.max() if den.max() > 0 else den
    d = np.asarray(Image.fromarray((d * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)) / 255.0
    base = np.asarray(img.convert("L").convert("RGB"), dtype=np.float32) / 255.0
    color = SEQ(d)[..., :3]
    a = np.clip(d * 1.5, 0, 1)[..., None] * 0.85
    return Image.fromarray((((1 - a) * base + a * color) * 255).astype(np.uint8))


# ---- các phương pháp: (tên, MAE test trong báo cáo, hàm) ; hàm(x, cls, amp, base) -> (count, den, prompt) ----
def m_base(x, cls, amp, base):
    return base


def m_stride(x, cls, amp, base):
    c, den, _ = E.predict(MODEL, x, cls, E.make_mask(cls), stride=192, chunk=CHUNK, amp=amp)
    return c, den, cls


def m_flip(x, cls, amp, base):
    c, den, _ = E.predict(MODEL, x, cls, E.make_mask(cls), chunk=CHUNK, amp=amp, flip=True)
    return c, den, cls


def m_zoom(x, cls, amp, base):
    scale = 2.0 if base[0] > ZOOM_TAU else 1.0
    c, den, _ = E.predict(MODEL, x, cls, E.make_mask(cls), stride=192, chunk=CHUNK, amp=amp, scale=scale)
    return c, den, f"{cls} (stride 192, zoom ×{scale:g})"


def m_t2(x, cls, amp, base):
    prompt, mask = E.make_mask_template(T2, cls)
    c, den, _ = E.predict(MODEL, x, prompt, mask, chunk=CHUNK, amp=amp)
    return c, den, prompt


def m_gate(x, cls, amp, base):
    _, den, _, attn, _ = E.predict_maps(MODEL, x, cls, E.make_mask(cls), chunk=CHUNK, amp=amp)
    den = den * (attn > ATTN_TH)
    return den.sum().item(), den, f"{cls} (density × [attn > {ATTN_TH}])"


METHODS = {
    "Baseline (T0, stride 384)": ("11.67", m_base),
    "E1: cửa sổ chồng lấn (stride 192)": ("≈ 11.66", m_stride),
    "E2: TTA lật ngang": ("— (chỉ đo val)", m_flip),
    f"E3: adaptive zoom ×2 khi baseline > {ZOOM_TAU} (+ stride 192)": ("11.57 (p = 0.13)", m_zoom),
    "E5: prompt T2 'a photo of a number of {cls}'": ("11.36 (p = 0.09)", m_t2),
    f"E7: gate density bằng attention > {ATTN_TH}": ("11.62 (p = 1e-9)", m_gate),
}


def compare(img, cls, gt, chosen, fp16):
    if img is None or not cls.strip():
        raise gr.Error("Cần ảnh và tên class.")
    if not chosen:
        raise gr.Error("Chọn ít nhất một phương pháp.")
    cls = cls.strip()
    img = img.convert("RGB")
    w, h = img.size
    img = img.resize((max(1, round(w * HEIGHT / h)), HEIGHT), Image.BICUBIC)
    x = E.TF(img).unsqueeze(0).cuda()
    amp = bool(fp16 and FP16_OK)
    has_gt = gt is not None and gt != ""
    gt = float(gt) if has_gt else None

    t = time.perf_counter()
    c0, den0, _ = E.predict(MODEL, x, cls, E.make_mask(cls), chunk=CHUNK, amp=amp)   # baseline, dùng lại cho E3
    base = (c0, den0, cls)
    base_sec = time.perf_counter() - t

    gallery, rows = [(img, f"Ảnh gốc{f' — GT {gt:g}' if has_gt else ''}")], []
    for name in METHODS:                       # giữ thứ tự cố định, chỉ chạy các phương pháp được chọn
        if name not in chosen:
            continue
        mae_test, fn = METHODS[name]
        t = time.perf_counter()
        c, den, prompt = fn(x, cls, amp, base)
        sec = base_sec if fn is m_base else time.perf_counter() - t
        err = f"{c - gt:+.1f}" if has_gt else "—"
        gallery.append((overlay(img, den[0, 0].cpu().numpy()),
                        f"{name}: {c:.1f}" + (f" (sai số {err})" if has_gt else "")))
        rows.append([name, prompt, round(c, 1), err, f"{sec:.2f}", mae_test])
    note = (f"{'fp16' if amp else 'fp32'} | ảnh đưa về cao {HEIGHT} px ({img.size[0]}×{img.size[1]}). "
            "Mỗi density map chuẩn hóa theo max của chính nó: so sánh **vị trí** vật được đếm; độ lớn xem ở số đếm.")
    return gallery, rows, note


with gr.Blocks(title="T2ICount demo") as demo:
    gr.Markdown("# T2ICount — đếm vật thể theo mô tả text: so sánh các phương pháp\n"
                "Nhập ảnh và tên class (tiếng Anh, số nhiều như FSC-147: `apples`, `sheep`). "
                "Mọi phương pháp được chọn chạy trên **cùng ảnh**, kết quả hiển thị cạnh nhau.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="pil", label="Ảnh", height=320)
            cls = gr.Textbox(label="Class", value="seagulls")
            gt = gr.Number(label="Số lượng thật (GT, không bắt buộc) — để tính sai số", value=None)
            chosen = gr.CheckboxGroup(list(METHODS), value=list(METHODS), label="Phương pháp")
            fp16 = gr.Checkbox(False, interactive=FP16_OK,
                               label="fp16 có vá (E4), nhanh 2.8× trên T4" + ("" if FP16_OK else " — tắt vì GPU < 8 GB"))
            btn = gr.Button("Đếm và so sánh", variant="primary")
        with gr.Column(scale=2):
            out_gal = gr.Gallery(label="Density map từng phương pháp (chú thích = số đếm)", columns=3,
                                 height="auto", object_fit="contain", preview=False)
            out_tab = gr.Dataframe(headers=["Phương pháp", "Prompt / cấu hình", "Số đếm", "Sai số (pred − GT)",
                                            "Thời gian (s)", "MAE test trong báo cáo"],
                                   label="Bảng so sánh", wrap=True, interactive=False)
            out_note = gr.Markdown()
    ex = [[str(IMG_DIR / f"{i}.jpg"), c, g] for i, c, g in EXAMPLES if (IMG_DIR / f"{i}.jpg").exists()]
    if ex:
        gr.Examples(ex, [inp, cls, gt], label="Ví dụ đã phân tích trong báo cáo")
    btn.click(compare, [inp, cls, gt, chosen, fp16], [out_gal, out_tab, out_note])

if __name__ == "__main__":
    demo.launch()
