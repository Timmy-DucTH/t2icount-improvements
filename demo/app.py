"""D4 — Demo Gradio cho T2ICount (đếm vật thể theo text), bám theo storyline slide:
baseline + PA1 (A8, zoom đa tỉ lệ) + PA2 (E7, gate attention) + PA3 (B2, decoder fine-tune với hard negative),
và các hướng phụ E1, E2, E5 (mặc định tắt). Mỗi phương pháp một ô: density map + số đếm; bảng so sánh bên dưới.

Chạy (local, GPU):
  T2I_REPO=<repo T2ICount đã vá> PYTHONUTF8=1 <venv>/python demo/app.py
  T2I_SHARE=1 để có link public gradio.live; T2I_B2_CKPT=<decoder_step1500.pt> nếu không ở kaggle_outputs/10_B2/.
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
B2_CKPT = Path(os.environ.get("T2I_B2_CKPT", ROOT / "kaggle_outputs" / "10_B2" / "decoder_step1500.pt"))
HEIGHT = 384       # ảnh FSC-147 (images_384_VarV2) có chiều cao 384 -> đưa ảnh upload về cùng cỡ
CHUNK = 1          # GPU 6 GB
SEED = 42
# fp16 trên GPU < 8 GB: VRAM đỉnh 6.8 GB tràn sang RAM -> chậm (6 s/ảnh) và làm chậm luôn các lượt
# fp32 sau đó (đo 05/12 trên RTX 4050 6 GB). Chỉ cho bật fp16 khi GPU đủ lớn (T4 16 GB: nhanh 2.8×).
FP16_OK = torch.cuda.get_device_properties(0).total_memory >= 8e9
T2 = "a photo of a number of {cls}"
A8_TAU = 100       # PA1/A8: median 3 tỉ lệ khi baseline > τ (chọn trên val, scripts/a7_a8_zoom.py)
ATTN_TH = 0.15     # PA2/E7: ngưỡng chọn trên val (notebook 05)
# (ảnh, class, GT, ca minh họa) — gắn với slide; chỉ hiện ảnh có trong máy (ảnh dataset không commit).
# GT từ annotation FSC-147; GT 0 = hỏi lớp không có trong ảnh. Số trong ghi chú đo local 08/12.
EXAMPLES = [
    ("190", "seagulls", 13, "Slide 6–7 · Ca dễ: mọi phương pháp gần GT"),
    ("2159", "apples", 621, "Slide 16–17, 21 · Ảnh đông đếm thiếu: baseline 495, PA1 576; PA3 chỉ còn 7"),
    ("6894", "phones", 1, "Slide 30 · Prompt T2 (E5) làm đếm ảo: 1.4 → 164.8"),
    ("81", "eggs", 0, "Slide 18, 21 · Lớp vắng mặt: baseline đếm cà chua (499), PA3 chặn được (1.2)"),
    ("2150", "strawberries", 0, "Slide 18, 21 · Lớp gần nghĩa trên ảnh táo: baseline 9.1, PA3 0.0"),
    ("7171", "legos", 13, "Slide 4 · Đếm nhầm vật: hỏi legos, mô hình đếm chấm trên tấm đế (808.8)"),
]

SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#6aabf1", "#257de0", "#0f4a96", "#0e3d7e"])

E.seed_all(SEED)
MODEL = E.load_model(str(CKPT))
# giữ 2 bộ trọng số decoder trên CPU (GPU 6 GB không dư chỗ), nạp vào model khi chạy PA3
DEC_ORIG = {k: v.detach().cpu().clone() for k, v in MODEL.decoder.state_dict().items()}
DEC_B2 = torch.load(B2_CKPT, map_location="cpu") if B2_CKPT.exists() else None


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


def m_a8(x, cls, amp, base):
    if base[0] <= A8_TAU:
        return base[0], base[1], f"{cls} (baseline ≤ {A8_TAU}: giữ nguyên)"
    runs = [(base[0], base[1], 1.0)]
    for s in (1.5, 2.0):
        c, den, _ = E.predict(MODEL, x, cls, E.make_mask(cls), chunk=CHUNK, amp=amp, scale=s)
        runs.append((c, den, s))
    c, den, s = sorted(runs, key=lambda r: r[0])[1]          # median của 3 tỉ lệ
    counts = " / ".join(f"{r[0]:.0f}" for r in runs)
    return c, den, f"{cls} (×1 / ×1.5 / ×2 = {counts}; median ở ×{s:g})"


def m_gate(x, cls, amp, base):
    _, den, _, attn, _ = E.predict_maps(MODEL, x, cls, E.make_mask(cls), chunk=CHUNK, amp=amp)
    den = den * (attn > ATTN_TH)
    return den.sum().item(), den, f"{cls} (density × [attn > {ATTN_TH}])"


def m_b2(x, cls, amp, base):
    MODEL.decoder.load_state_dict(DEC_B2)
    try:
        c, den, _ = E.predict(MODEL, x, cls, E.make_mask(cls), chunk=CHUNK, amp=amp)
    finally:
        MODEL.decoder.load_state_dict(DEC_ORIG)
    return c, den, f"{cls} (decoder B2, bước 1500)"


def m_stride(x, cls, amp, base):
    c, den, _ = E.predict(MODEL, x, cls, E.make_mask(cls), stride=192, chunk=CHUNK, amp=amp)
    return c, den, f"{cls} (stride 192)"


def m_flip(x, cls, amp, base):
    c, den, _ = E.predict(MODEL, x, cls, E.make_mask(cls), chunk=CHUNK, amp=amp, flip=True)
    return c, den, f"{cls} (ảnh gốc + ảnh lật)"


def m_t2(x, cls, amp, base):
    prompt, mask = E.make_mask_template(T2, cls)
    c, den, _ = E.predict(MODEL, x, prompt, mask, chunk=CHUNK, amp=amp)
    return c, den, prompt


# ---- tag -> (tên, cấu hình, MAE test trong báo cáo, ghi chú, hàm, nhóm) ; số khớp README / slide ----
METHODS = {
    "Baseline": ("Checkpoint gốc", "T0, stride 384", "11.67", "", m_base, "main"),
    "PA1": ("Zoom đa tỉ lệ (A8)", f"median ×1 / ×1.5 / ×2 khi baseline > {A8_TAU}", "10.94 (p = 0.018)",
            "Tốt nhất trên test; Bonferroni 3 họ: p = 0.053", m_a8, "main"),
    "PA2": ("Gate attention (E7)", f"density × [attn > {ATTN_TH}]", "11.62 (p = 1.1e-9)",
            "Có ý nghĩa nhưng rất nhỏ; chỉ cắt density nền", m_gate, "main"),
    "PA3": ("Hard negative (B2)", "decoder fine-tune, bước 1500", "không chạy test",
            "Không được chọn: val 40.99 so với 13.80 của baseline", m_b2, "main"),
    "E1": ("Cửa sổ chồng lấn", "stride 192", "đóng góp −0.006 (trong E3)", "Hướng phụ", m_stride, "side"),
    "E2": ("TTA lật ngang", "trung bình ảnh gốc + ảnh lật", "chỉ đo val (−0.12)", "Hướng phụ", m_flip, "side"),
    "E5": ("Prompt T2", "“a photo of a number of {cls}”", "11.36 (p = 0.09)", "Hướng phụ", m_t2, "side"),
}
if DEC_B2 is None:                        # không có checkpoint B2 (ví dụ chạy trên Kaggle): bỏ PA3
    METHODS.pop("PA3")
TAGS = list(METHODS)
LABELS = {f"{t} · {v[0]}": t for t, v in METHODS.items()}
DEFAULT = [lab for lab, t in LABELS.items() if METHODS[t][5] == "main"]


def card_html(tag, state="idle", c=None, gt=None, prompt="", sec=None, best=False):
    """Khối thông tin dưới density map của một phương pháp."""
    name, conf, mae_test, note, _, group = METHODS[tag]
    head = (f'<div class="m-head"><span class="m-tag m-{group}">{tag}</span><span class="m-name">{name}</span>'
            + ('<span class="m-best">gần GT nhất</span>' if best else "") + "</div>")
    note_html = f'<div class="m-note">{note}</div>' if note else ""
    if state != "done":
        return f'<div class="m-info">{head}<div class="m-idle">Chưa chạy</div><div class="m-conf">{conf}</div>{note_html}</div>'
    err = ""
    if gt is not None:
        rel = f" ({abs(c - gt) / gt:.0%})" if gt > 0 else ""
        err = f'<span class="m-err">sai số {c - gt:+.1f}{rel}</span>'
    return (f'<div class="m-info">{head}'
            f'<div class="m-count-row"><span class="m-count">{c:.1f}</span>{err}</div>'
            f'<dl class="m-meta"><dt>Prompt</dt><dd>{prompt}</dd><dt>Cấu hình</dt><dd>{conf}</dd>'
            f'<dt>Thời gian</dt><dd>{sec:.2f} s</dd><dt>MAE test</dt><dd>{mae_test}</dd></dl>{note_html}</div>')


def visibility(chosen):
    """Ô của phương pháp không được chọn thì ẩn đi."""
    sel = {LABELS[c] for c in chosen or []}
    return [gr.update(visible=t in sel) for t in TAGS]


def compare(img, cls, gt, chosen, fp16):
    if img is None or not cls.strip():
        raise gr.Error("Cần ảnh và tên class.")
    sel = {LABELS[c] for c in chosen or []}
    if not sel:
        raise gr.Error("Chọn ít nhất một phương pháp.")
    try:
        gt = float(str(gt).strip()) if str(gt or "").strip() else None
    except ValueError:
        raise gr.Error("GT phải là một số (hoặc để trống).")
    cls = cls.strip()
    img = img.convert("RGB")
    w, h = img.size
    img = img.resize((max(1, round(w * HEIGHT / h)), HEIGHT), Image.BICUBIC)
    x = E.TF(img).unsqueeze(0).cuda()
    amp = bool(fp16 and FP16_OK)

    t = time.perf_counter()
    c0, den0, _ = E.predict(MODEL, x, cls, E.make_mask(cls), chunk=CHUNK, amp=amp)   # baseline, PA1 dùng lại
    base = (c0, den0, cls)
    base_sec = time.perf_counter() - t

    res = {}
    for tag in TAGS:                                             # thứ tự cố định, chỉ chạy phương pháp được chọn
        if tag not in sel:
            continue
        fn = METHODS[tag][4]
        t = time.perf_counter()
        c, den, prompt = fn(x, cls, amp, base)
        sec = base_sec if fn is m_base else time.perf_counter() - t
        res[tag] = (c, overlay(img, den[0, 0].cpu().numpy()), prompt, sec)
    best = min(res, key=lambda k: abs(res[k][0] - gt)) if gt is not None else None

    out, rows = [], []
    for tag in TAGS:
        if tag in res:
            c, im, prompt, sec = res[tag]
            out += [im, card_html(tag, "done", c, gt, prompt, sec, best == tag)]
            rows.append([f"{tag} · {METHODS[tag][0]}", prompt, round(c, 1),
                         f"{c - gt:+.1f}" if gt is not None else "—", f"{sec:.2f}", METHODS[tag][2]])
        else:
            out += [None, card_html(tag)]
    note = (f"{'fp16' if amp else 'fp32'} · ảnh đưa về cao {HEIGHT} px ({img.size[0]}×{img.size[1]}). "
            "PA1 chạy thêm 2 lượt zoom (×1.5, ×2) chỉ khi baseline > 100, nên tốn thời gian hơn ở ảnh đông. "
            "Mỗi density map chuẩn hóa theo max của chính nó: so sánh **vị trí** vật được đếm, "
            "độ lớn xem ở số đếm. T2ICount đếm bằng density map (số đếm = tổng mật độ), không phát hiện từng vật "
            "nên không có bounding box.")
    return out + visibility(chosen) + [rows, note]


CSS = """
:root { --ink:#1c1d1f; --muted:#6b6f76; --line:#e4e4e0; --paper:#ffffff; --ground:#f6f6f3; --accent:#1f5fbf; }
.gradio-container { background: var(--ground) !important; max-width: 1440px !important; margin: 0 auto !important;
                    padding: 24px 32px !important; }
#hero h1 { font-size: 28px; font-weight: 650; letter-spacing: -0.01em; color: var(--ink); margin: 0 0 4px; }
#hero p { color: var(--muted); font-size: 15px; margin: 0; }
.panel { background: var(--paper) !important; border: 1px solid var(--line) !important; border-radius: 14px !important;
         padding: 16px !important; }
.mcard { background: var(--paper) !important; border: 1px solid var(--line) !important; border-radius: 14px !important;
         padding: 10px !important; gap: 8px !important; justify-content: flex-start !important; transition: transform .15s ease, box-shadow .15s ease; }
.mcard:hover { transform: translateY(-2px); box-shadow: 0 6px 18px rgba(20,20,20,.06); }
.mcard > * { flex-grow: 0 !important; }
.mcard .image-container, .mcard img { border-radius: 10px; }
.m-info { font-size: 13px; color: var(--ink); line-height: 1.45; }
.m-head { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; flex-wrap: wrap; }
.m-tag { font-weight: 650; font-size: 12px; padding: 2px 8px; border-radius: 999px; }
.m-main { background: #e8eefa; color: var(--accent); }
.m-side { background: #eeeeea; color: var(--muted); }
.m-name { font-weight: 600; font-size: 14px; }
.m-best { margin-left: auto; font-size: 12px; font-weight: 600; color: #1e6b3a; background: #e3f2e7;
          padding: 2px 8px; border-radius: 999px; }
.m-count-row { display: flex; align-items: baseline; gap: 10px; margin: 2px 0 6px; }
.m-count { font-size: 30px; font-weight: 700; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
.m-err { color: var(--muted); font-size: 13px; font-variant-numeric: tabular-nums; }
.m-meta { display: grid; grid-template-columns: 78px 1fr; gap: 2px 8px; margin: 0; }
.m-meta dt { color: var(--muted); }
.m-meta dd { margin: 0; word-break: break-word; }
.m-note { margin-top: 6px; padding: 4px 8px; border-radius: 8px; background: #faf6ec; color: #6b5414; font-size: 12px; }
.m-idle { color: var(--muted); font-size: 14px; padding: 10px 0 4px; }
.m-conf { color: var(--muted); font-size: 12px; }
#case textarea { color: var(--muted) !important; }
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
    gr.HTML('<div id="hero"><h1>Cải tiến T2ICount — đếm vật thể theo mô tả văn bản</h1>'
            '<p>Một ảnh, một tên lớp (tiếng Anh, số nhiều như FSC-147: <code>apples</code>, <code>sheep</code>). '
            'Mọi phương pháp chạy trên cùng ảnh, mỗi phương pháp một ô; tên PA1–PA3 khớp slide.</p></div>')
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, elem_classes="panel"):
            inp = gr.Image(type="pil", label="Ảnh", height=260)
            with gr.Row():
                cls = gr.Textbox(label="Lớp (prompt)", value="seagulls", scale=3)
                gt = gr.Textbox(label="GT (không bắt buộc)", placeholder="ví dụ 13", scale=2)
            case = gr.Textbox(label="Ca minh họa", interactive=False, elem_id="case",
                              placeholder="Chọn một ví dụ bên dưới")
            chosen = gr.CheckboxGroup(list(LABELS), value=DEFAULT, label="Phương pháp (E1, E2, E5 là hướng phụ)")
            fp16 = gr.Checkbox(False, interactive=FP16_OK,
                               label="PA5 · fp16 có vá (E4), nhanh 2.8×" + ("" if FP16_OK else
                                                                          " — chỉ bật trên GPU ≥ 8 GB (Kaggle T4)"))
            btn = gr.Button("Đếm và so sánh", elem_id="run-btn")
        with gr.Column(scale=9):
            cards, cols = [], []
            for group in ("main", "side"):
                tags = [t for t in TAGS if METHODS[t][5] == group]
                n = 2 if group == "main" else 3             # chính: lưới 2×2 cho ảnh to; hướng phụ: 3 ô/hàng
                for r in range(0, len(tags), n):
                    with gr.Row(equal_height=True):
                        for tag in tags[r:r + n]:
                            with gr.Column(elem_classes="mcard", min_width=220, visible=group == "main") as col:
                                im = gr.Image(show_label=False, interactive=False, height=200,
                                              show_download_button=False, show_fullscreen_button=True, container=False)
                                info = gr.HTML(card_html(tag))
                            cards += [im, info]
                            cols.append(col)
    # cols đang theo thứ tự nhóm (main rồi side) — trùng thứ tự TAGS vì METHODS khai báo main trước side
    with gr.Column(elem_classes="panel", elem_id="table-panel"):
        out_tab = gr.Dataframe(headers=["Phương pháp", "Prompt", "Số đếm", "Sai số", "Thời gian (s)", "MAE test"],
                               label="Bảng so sánh (sai số = dự đoán − GT; MAE test lấy từ báo cáo)", wrap=True,
                               interactive=False, column_widths=["20%", "34%", "9%", "9%", "11%", "17%"])
        out_note = gr.Markdown()
    ex = [[str(IMG_DIR / f"{i}.jpg"), c, str(g), d] for i, c, g, d in EXAMPLES if (IMG_DIR / f"{i}.jpg").exists()]
    if ex:
        gr.Examples(ex, [inp, cls, gt, case], label="Ví dụ gắn với slide (bấm để nạp, rồi bấm Đếm và so sánh)")
    chosen.change(visibility, chosen, cols)
    btn.click(compare, [inp, cls, gt, chosen, fp16], cards + cols + [out_tab, out_note])

if __name__ == "__main__":
    demo.launch(share=os.environ.get("T2I_SHARE") == "1")
