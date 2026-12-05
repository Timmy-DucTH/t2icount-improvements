"""D4 — Demo Gradio cho T2ICount (đếm vật thể theo text) + các tùy chọn đã thử ở E1–E5.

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
TEMPLATES = {"T0: {cls} (baseline)": "{cls}", "T2: a photo of a number of {cls}": "a photo of a number of {cls}"}
# (ảnh, class) — các ca đã phân tích ở D1; chỉ hiện ảnh có trong máy (ảnh dataset không commit)
EXAMPLES = [("190", "seagulls"), ("6894", "phones"), ("7171", "legos"), ("7639", "sheep"), ("2219", "apples")]

SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#6aabf1", "#257de0", "#0f4a96", "#0e3d7e"])

E.seed_all(SEED)
MODEL = E.load_model(str(CKPT))


def overlay(img, den):
    """Phủ density map (chuẩn hóa theo max) lên ảnh xám; vùng density ~0 giữ nguyên ảnh."""
    d = den / den.max() if den.max() > 0 else den
    d = np.asarray(Image.fromarray((d * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)) / 255.0
    base = np.asarray(img.convert("L").convert("RGB"), dtype=np.float32) / 255.0
    color = SEQ(d)[..., :3]
    a = np.clip(d * 1.5, 0, 1)[..., None] * 0.85
    return Image.fromarray((((1 - a) * base + a * color) * 255).astype(np.uint8))


def count(img, cls, template, stride, scale, fp16):
    if img is None or not cls.strip():
        raise gr.Error("Cần ảnh và tên class.")
    cls = cls.strip()
    img = img.convert("RGB")
    w, h = img.size
    img = img.resize((max(1, round(w * HEIGHT / h)), HEIGHT), Image.BICUBIC)
    x = E.TF(img).unsqueeze(0).cuda()
    prompt, mask = E.make_mask_template(TEMPLATES[template], cls)
    t = time.perf_counter()
    c, den, _ = E.predict(MODEL, x, prompt, mask, stride=int(stride), chunk=CHUNK, amp=fp16, scale=float(scale))
    sec = time.perf_counter() - t
    info = f"prompt: \"{prompt}\" | stride {stride} | zoom ×{scale} | {'fp16' if fp16 else 'fp32'} | {sec:.2f} s"
    return f"{c:.1f}", overlay(img, den[0, 0].cpu().numpy()), info


with gr.Blocks(title="T2ICount demo") as demo:
    gr.Markdown("# T2ICount — đếm vật thể theo mô tả text\nNhập ảnh và tên class (tiếng Anh, số nhiều như FSC-147: `apples`, `sheep`).")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Ảnh")
            cls = gr.Textbox(label="Class", value="seagulls")
            with gr.Accordion("Tùy chọn (các hướng đã thử)", open=False):
                tpl = gr.Radio(list(TEMPLATES), value=list(TEMPLATES)[0], label="Prompt template (E5)")
                stride = gr.Radio(["384", "192"], value="384", label="Stride cửa sổ trượt (E1)")
                scale = gr.Radio(["1.0", "1.5", "2.0"], value="1.0", label="Phóng to ảnh (E3)")
                fp16 = gr.Checkbox(False, interactive=FP16_OK,
                                   label="fp16 có vá (E4), nhanh 2.8× trên T4" + ("" if FP16_OK else " — tắt vì GPU < 8 GB"))
            btn = gr.Button("Đếm", variant="primary")
        with gr.Column():
            out_c = gr.Textbox(label="Số đếm")
            out_img = gr.Image(label="Density map")
            out_info = gr.Textbox(label="Chi tiết")
    ex = [[str(IMG_DIR / f"{i}.jpg"), c] for i, c in EXAMPLES if (IMG_DIR / f"{i}.jpg").exists()]
    if ex:
        gr.Examples(ex, [inp, cls])
    btn.click(count, [inp, cls, tpl, stride, scale, fp16], [out_c, out_img, out_info])

if __name__ == "__main__":
    demo.launch()
