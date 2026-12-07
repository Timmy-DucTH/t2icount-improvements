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


# ---- hàm từng phương pháp: hàm(x, cls, amp, base) -> (count, den, prompt) ----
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


# ---- các phương pháp: tag -> (tên, cấu hình ngắn, MAE test trong báo cáo, hàm) ----
METHODS = {
    "Baseline": ("Checkpoint gốc", "T0, stride 384", "11.67", m_base),
    "E1": ("Cửa sổ chồng lấn", "stride 192", "≈ 11.66", m_stride),
    "E2": ("TTA lật ngang", "trung bình ảnh gốc + ảnh lật", "chỉ đo val", m_flip),
    "E3": ("Adaptive zoom", f"zoom ×2 khi baseline > {ZOOM_TAU}, stride 192", "11.57 (p = 0.13)", m_zoom),
    "E5": ("Prompt T2", "“a photo of a number of {cls}”", "11.36 (p = 0.09)", m_t2),
    "E7": ("Gate attention", f"density × [attn > {ATTN_TH}]", "11.62 (p = 1e-9)", m_gate),
}
LABELS = {f"{t} · {v[0]}": t for t, v in METHODS.items()}


def card_html(tag, state="idle", c=None, gt=None, prompt="", sec=None, best=False):
    """Khối thông tin dưới density map của một phương pháp."""
    name, conf, mae_test, _ = METHODS[tag]
    head = (f'<div class="m-head"><span class="m-tag">{tag}</span><span class="m-name">{name}</span>'
            + ('<span class="m-best">gần GT nhất</span>' if best else "") + "</div>")
    if state != "done":
        msg = "Chưa chạy" if state == "idle" else "Không chạy (đã bỏ chọn)"
        return f'<div class="m-info">{head}<div class="m-idle">{msg}</div><div class="m-conf">{conf}</div></div>'
    err = ""
    if gt is not None:
        rel = f" ({abs(c - gt) / gt:.0%})" if gt > 0 else ""
        err = f'<span class="m-err">sai số {c - gt:+.1f}{rel}</span>'
    return (f'<div class="m-info">{head}'
            f'<div class="m-count-row"><span class="m-count">{c:.1f}</span>{err}</div>'
            f'<dl class="m-meta"><dt>Prompt</dt><dd>{prompt}</dd><dt>Cấu hình</dt><dd>{conf}</dd>'
            f'<dt>Thời gian</dt><dd>{sec:.2f} s</dd><dt>MAE test</dt><dd>{mae_test}</dd></dl></div>')


def compare(img, cls, gt, chosen, fp16):
    if img is None or not cls.strip():
        raise gr.Error("Cần ảnh và tên class.")
    chosen = {LABELS[c] for c in chosen}
    if not chosen:
        raise gr.Error("Chọn ít nhất một phương pháp.")
    cls = cls.strip()
    img = img.convert("RGB")
    w, h = img.size
    img = img.resize((max(1, round(w * HEIGHT / h)), HEIGHT), Image.BICUBIC)
    x = E.TF(img).unsqueeze(0).cuda()
    amp = bool(fp16 and FP16_OK)
    try:
        gt = float(str(gt).strip()) if str(gt or "").strip() else None
    except ValueError:
        raise gr.Error("GT phải là một số (hoặc để trống).")

    t = time.perf_counter()
    c0, den0, _ = E.predict(MODEL, x, cls, E.make_mask(cls), chunk=CHUNK, amp=amp)   # baseline, dùng lại cho E3
    base = (c0, den0, cls)
    base_sec = time.perf_counter() - t

    res = {}
    for tag, (name, conf, mae_test, fn) in METHODS.items():   # thứ tự cố định, chỉ chạy phương pháp được chọn
        if tag not in chosen:
            continue
        t = time.perf_counter()
        c, den, prompt = fn(x, cls, amp, base)
        res[tag] = (c, overlay(img, den[0, 0].cpu().numpy()), prompt, base_sec if fn is m_base else time.perf_counter() - t)
    best = min(res, key=lambda k: abs(res[k][0] - gt)) if gt is not None else None

    out, rows = [], []
    for tag, (name, conf, mae_test, _) in METHODS.items():
        if tag in res:
            c, im, prompt, sec = res[tag]
            out += [im, card_html(tag, "done", c, gt, prompt, sec, best == tag)]
            rows.append([f"{tag} · {name}", prompt, round(c, 1), f"{c - gt:+.1f}" if gt is not None else "—",
                         f"{sec:.2f}", mae_test])
        else:
            out += [None, card_html(tag, "skip")]
    note = (f"{'fp16' if amp else 'fp32'} · ảnh đưa về cao {HEIGHT} px ({img.size[0]}×{img.size[1]}). "
            "Mỗi density map chuẩn hóa theo max của chính nó: so sánh **vị trí** vật được đếm, độ lớn xem ở số đếm. "
            "T2ICount đếm bằng density map (số đếm = tổng mật độ), không phát hiện từng vật nên không có bounding box.")
    return out + [rows, note]


CSS = """
:root { --ink:#1c1d1f; --muted:#6b6f76; --line:#e4e4e0; --paper:#ffffff; --ground:#f6f6f3; --accent:#1f5fbf; }
.gradio-container { background: var(--ground) !important; max-width: 1440px !important; margin: 0 auto !important;
                    padding: 24px 32px !important; }
#hero h1 { font-size: 28px; font-weight: 650; letter-spacing: -0.01em; color: var(--ink); margin: 0 0 4px; }
#hero p { color: var(--muted); font-size: 15px; margin: 0; }
.panel { background: var(--paper) !important; border: 1px solid var(--line) !important; border-radius: 14px !important;
         padding: 16px !important; }
.mcard { background: var(--paper) !important; border: 1px solid var(--line) !important; border-radius: 14px !important;
         padding: 10px !important; gap: 8px !important; transition: transform .15s ease, box-shadow .15s ease; }
.mcard:hover { transform: translateY(-2px); box-shadow: 0 6px 18px rgba(20,20,20,.06); }
.mcard .image-container, .mcard img { border-radius: 10px; }
.m-info { font-size: 13px; color: var(--ink); line-height: 1.45; }
.m-head { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; flex-wrap: wrap; }
.m-tag { font-weight: 650; font-size: 12px; padding: 2px 8px; border-radius: 999px; background: #e8eefa; color: var(--accent); }
.m-name { font-weight: 600; font-size: 14px; }
.m-best { margin-left: auto; font-size: 12px; font-weight: 600; color: #1e6b3a; background: #e3f2e7;
          padding: 2px 8px; border-radius: 999px; }
.m-count-row { display: flex; align-items: baseline; gap: 10px; margin: 2px 0 6px; }
.m-count { font-size: 30px; font-weight: 700; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
.m-err { color: var(--muted); font-size: 13px; font-variant-numeric: tabular-nums; }
.m-meta { display: grid; grid-template-columns: 78px 1fr; gap: 2px 8px; margin: 0; }
.m-meta dt { color: var(--muted); }
.m-meta dd { margin: 0; word-break: break-word; }
.m-idle { color: var(--muted); font-size: 14px; padding: 10px 0 4px; }
.m-conf { color: var(--muted); font-size: 12px; }
#run-btn { background: var(--accent) !important; color: #fff !important; border: none !important; font-weight: 600;
           border-radius: 10px !important; transition: transform .1s ease, filter .15s ease; }
#run-btn:hover { filter: brightness(1.08); }
#run-btn:active { transform: translateY(1px); }
#table-panel table, #table-panel th, #table-panel td, #table-panel span { font-family: inherit !important;
                                                                font-variant-numeric: tabular-nums; }
footer { display: none !important; }
"""
# Luôn dùng giao diện sáng (Gradio tự theo dark mode của hệ điều hành)
FORCE_LIGHT = """() => { const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.href = u.href; } }"""
THEME = gr.themes.Base(primary_hue="blue", neutral_hue="stone", radius_size="lg",
                       font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])

with gr.Blocks(title="T2ICount demo", css=CSS, js=FORCE_LIGHT, theme=THEME) as demo:
    gr.HTML('<div id="hero"><h1>T2ICount — đếm vật thể theo mô tả text</h1>'
            '<p>Một ảnh, một tên class (tiếng Anh, số nhiều như FSC-147: <code>apples</code>, <code>sheep</code>). '
            'Mọi phương pháp chạy trên cùng ảnh, mỗi phương pháp một ô.</p></div>')
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, elem_classes="panel"):
            inp = gr.Image(type="pil", label="Ảnh", height=260)
            with gr.Row():
                cls = gr.Textbox(label="Class", value="seagulls", scale=3)
                gt = gr.Textbox(label="GT (không bắt buộc)", placeholder="ví dụ 13", scale=2)
            chosen = gr.CheckboxGroup(list(LABELS), value=list(LABELS), label="Phương pháp")
            fp16 = gr.Checkbox(False, interactive=FP16_OK,
                               label="fp16 có vá (E4), nhanh 2.8× trên T4" + ("" if FP16_OK else " — tắt vì GPU < 8 GB"))
            btn = gr.Button("Đếm và so sánh", elem_id="run-btn")
        with gr.Column(scale=9):
            cards = []
            tags = list(METHODS)
            for r in range(0, len(tags), 3):
                with gr.Row(equal_height=True):
                    for tag in tags[r:r + 3]:
                        with gr.Column(elem_classes="mcard", min_width=220):
                            im = gr.Image(show_label=False, interactive=False, height=190, show_download_button=False,
                                          show_fullscreen_button=True, container=False)
                            info = gr.HTML(card_html(tag))
                        cards += [im, info]
    with gr.Column(elem_classes="panel", elem_id="table-panel"):
        out_tab = gr.Dataframe(headers=["Phương pháp", "Prompt", "Số đếm", "Sai số", "Thời gian (s)", "MAE test"],
                               label="Bảng so sánh (sai số = dự đoán − GT; MAE test lấy từ báo cáo)", wrap=True,
                               interactive=False, column_widths=["22%", "30%", "10%", "10%", "12%", "16%"])
        out_note = gr.Markdown()
    ex = [[str(IMG_DIR / f"{i}.jpg"), c, g] for i, c, g in EXAMPLES if (IMG_DIR / f"{i}.jpg").exists()]
    if ex:
        gr.Examples(ex, [inp, cls, gt], label="Ví dụ đã phân tích trong báo cáo")
    btn.click(compare, [inp, cls, gt, chosen, fp16], cards + [out_tab, out_note])

if __name__ == "__main__":
    demo.launch(share=os.environ.get("T2I_SHARE") == "1")
