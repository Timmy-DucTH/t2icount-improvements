# Bản gốc của ô t2i_eval.py trong notebook 05/06 (= ô 7 notebook 02 + predict_maps, set_timestep); dùng local (D1, D4, E7).
# Notebook 05/06 được sinh từ file này. Đặt T2I_REPO trỏ tới repo T2ICount đã vá.
"""
t2i_eval.py — Đánh giá T2ICount (CVPR 2025) trên Kaggle.
Mục đích: (1) tái lập baseline chính thức, (2) làm nền cho các hướng cải tiến
(stride chồng lấn, prompt, TTA, fp16...). Logic suy luận bám sát test.py /
simple_subset_test.py của repo cha15yq/T2ICount.
Bản mở rộng ở notebook 01: thêm scale, flip, lọc tập con, fn tùy chọn.
Notebook 02 thêm: make_mask_template, with_template (prompt template cho A2).
Notebook 05/06 thêm: predict_maps (E7: sim/attn của model), set_timestep (A11: t = 1).
Notebook 07 thêm: predict_maps(raw_attn=True) (E7b: attention thô, không min-max theo cửa sổ).
Notebook 08 thêm: predict_offset (A13: dịch lưới cửa sổ).
"""
import os, sys, json, csv, time, random
import numpy as np
import torch

# torch >= 2.6 đặt weights_only=True mặc định -> checkpoint SD v1.5 (pickle có
# object của Lightning) sẽ không load được. Ép về hành vi cũ (file tin cậy).
_orig_torch_load = torch.load
def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _torch_load_compat

REPO = os.environ.get("T2I_REPO", "/kaggle/working/T2ICount")
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from models.reg_model import Count                       # noqa: E402
from utils.tools import extract_patches, reassemble_patches  # noqa: E402
from transformers import CLIPTokenizer                   # noqa: E402
from PIL import Image                                    # noqa: E402
import torchvision.transforms as T                       # noqa: E402

CROP = 384      # kích thước cửa sổ, như repo
DIV = 60.0      # hằng số chia density map trong test.py gốc
TF = T.Compose([T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])  # ảnh về [-1, 1]
_TOK = None


def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_mask(cls_name):
    """Attention mask 77 token giống dataset.py: vị trí 1..1+len(token) = 1."""
    global _TOK
    if _TOK is None:
        _TOK = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    n = _TOK(cls_name, add_special_tokens=False, return_tensors="pt")["input_ids"].shape[1]
    m = torch.zeros(77)
    m[1:1 + n] = 1
    return m


_INF = None


def singular(cls_name):
    """Số ít hóa từ cuối ('sea shells' -> 'sea shell'); từ đã số ít/bất biến ('sheep') giữ nguyên."""
    global _INF
    if _INF is None:
        import inflect
        _INF = inflect.engine()
    w = cls_name.split()
    return " ".join(w[:-1] + [_INF.singular_noun(w[-1]) or w[-1]])


def make_mask_template(template, cls_name):
    """Điền class vào template, trả về (prompt, mask 77).
    Trường dùng được: {cls} (nguyên tên class), {sing} (số ít), {a_sing} ('a'/'an' + số ít).
    Model lấy trung bình embedding các token có mask = 1 -> mask phải trỏ đúng vị trí token của
    class BÊN TRONG câu (dời qua phần prefix), không phải 1..n như baseline.
    '{cls}' cho đúng mask của baseline (make_mask)."""
    global _TOK
    if _TOK is None:
        _TOK = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    sing = singular(cls_name)
    prompt = template.format(cls=cls_name, sing=sing, a_sing=_INF.a(sing))
    word = cls_name if "{cls}" in template else sing
    prefix = prompt[:prompt.rfind(word)].strip()
    ids = lambda s: _TOK(s, add_special_tokens=False)["input_ids"] if s else []
    n_pre, n_cls = len(ids(prefix)), len(ids(word))
    # CLIP BPE tách theo từ trước -> token(prefix) + token(class) phải là đầu của token(câu)
    assert ids(prompt)[:n_pre + n_cls] == ids(prefix) + ids(word), (template, cls_name)
    m = torch.zeros(77)
    m[1 + n_pre:1 + n_pre + n_cls] = 1
    return prompt, m


def with_template(iterator, template):
    """Bọc iterator sẵn có (iter_fsc / iter_subset): thay prompt = tên class bằng template."""
    for name, img, gt, cls_name, _ in iterator:
        prompt, mask = make_mask_template(template, cls_name)
        yield name, img, gt, prompt, mask


def load_model(ckpt_path, device="cuda"):
    model = Count(config=os.path.join(REPO, "configs/v1-inference.yaml"),
                  sd_path=os.path.join(REPO, "configs/v1-5-pruned-emaonly.ckpt"),
                  unet_config={"base_size": CROP, "max_attn_size": CROP // 8,
                               "attn_selector": "down_cross+up_cross"})
    sd = torch.load(ckpt_path, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    # strict=False để chịu được khác biệt buffer (vd position_ids) giữa các bản transformers;
    # in ra để kiểm tra không thiếu trọng số quan trọng.
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[load] missing={len(missing)} unexpected={len(unexpected)}")
    for k in missing[:10]: print("   missing:", k)
    for k in unexpected[:10]: print("   unexpected:", k)
    model.to(device)
    model.set_eval()
    return model


def _pad_to_crop(img):
    """Ảnh có cạnh < 384 làm extract_patches sai -> pad 0 (xám sau chuẩn hóa). Ghi cờ lại."""
    _, _, h, w = img.shape
    ph, pw = max(0, CROP - h), max(0, CROP - w)
    if ph or pw:
        img = torch.nn.functional.pad(img, (0, pw, 0, ph), value=0.0)
    return img, bool(ph or pw)


@torch.no_grad()
def _density(model, img, prompt, mask, stride, chunk, amp):
    """Cửa sổ trượt CROP x CROP rồi ghép lại, như test.py gốc."""
    m = mask.to(img.device).view(1, 77, 1, 1)
    patches, nh, nw = extract_patches(img, patch_size=CROP, stride=stride)
    outs = []
    for s in range(0, patches.size(0), chunk):
        p = patches[s:s + chunk]
        n = p.size(0)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(p, [prompt] * n, m.repeat(n, 1, 1, 1))[0]
        outs.append(out.float())
    return reassemble_patches(torch.cat(outs, 0), nh, nw, img.size(2), img.size(3),
                              patch_size=CROP, stride=stride) / DIV


@torch.no_grad()
def predict(model, img, prompt, mask, stride=CROP, chunk=4, amp=False, scale=1.0, flip=False):
    """img: (1,3,H,W) đã chuẩn hóa, trên GPU; mask: (77,). Trả về (count, density_map, padded).
    Mặc định (stride=384, scale=1, flip=False, amp=False) = đúng baseline.
    scale: phóng to ảnh trước khi đếm. Lúc train ảnh được rescale x[1, 2] và density chia scale^2,
           nên tổng density (= số đếm) không đổi theo scale -> lấy thẳng tổng trên ảnh phóng to.
    flip : TTA lật ngang, lấy trung bình density map của ảnh gốc và ảnh lật."""
    if scale != 1.0:
        img = torch.nn.functional.interpolate(img, scale_factor=scale, mode="bilinear", align_corners=False)
    img, padded = _pad_to_crop(img)
    den = _density(model, img, prompt, mask, stride, chunk, amp)
    if flip:
        den = (den + _density(model, img.flip(3), prompt, mask, stride, chunk, amp).flip(3)) / 2
    return den.sum().item(), den, padded


@torch.no_grad()
def predict_maps(model, img, prompt, mask, stride=CROP, chunk=4, amp=False, raw_attn=False):
    """Như predict (scale=1, không flip) nhưng trả thêm 2 bản đồ nội tại của model (E7):
    sim  = cosine(text, ảnh) trong decoder (sim_x1, [-1, 1]);
    attn = cross-attention token class trong UNet (fused_attn, min-max theo từng cửa sổ, [0, 1]).
    raw_attn=True (E7b): trả thêm attn THÔ = cùng tổ hợp 0.1·a48 + 0.3·a24 + 0.6·a12 nhưng không
    min-max (xác suất softmax trên 77 token, trung bình các token class) -> so sánh được giữa cửa sổ/ảnh.
    fused_attn chỉ là output phụ, không đi vào decoder -> density không đổi.
    Ba bản đồ cùng độ phân giải ảnh. Trả về (count, den, sim, attn, padded) [+ attn_raw nếu raw_attn]."""
    import models.reg_model as RM
    img, padded = _pad_to_crop(img)
    m = mask.to(img.device).view(1, 77, 1, 1)
    patches, nh, nw = extract_patches(img, patch_size=CROP, stride=stride)
    dens, sims, attns, raws = [], [], [], []
    orig_norm, rec = RM.minmax_norm, []
    if raw_attn:   # ghi lại input của minmax_norm (thứ tự trong forward: attn48, attn24, attn12)
        RM.minmax_norm = lambda x: (rec.append(x.float()), orig_norm(x))[1]
    try:
        for s in range(0, patches.size(0), chunk):
            p = patches[s:s + chunk]
            n = p.size(0)
            rec.clear()
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                den, _, sim, attn = model(p, [prompt] * n, m.repeat(n, 1, 1, 1))
            dens.append(den.float())
            size = den.shape[-2:]   # sim/attn có thể khác cỡ density -> đưa về cùng cỡ trước khi ghép
            up = lambda x: torch.nn.functional.interpolate(x.float(), size=size, mode="bilinear", align_corners=False)
            sims.append(up(sim))
            attns.append(up(attn))
            if raw_attn:
                raws.append(up(0.1 * rec[0] + 0.3 * rec[1] + 0.6 * rec[2]))
    finally:
        RM.minmax_norm = orig_norm
    H, W = img.size(2), img.size(3)
    # reassemble_patches phóng x8 rồi chia 64 (giữ tổng density) -> nhân lại 64 cho sim/attn (giữ giá trị)
    re = lambda x: reassemble_patches(torch.cat(x, 0), nh, nw, H, W, patch_size=CROP, stride=stride)
    den = re(dens) / DIV
    out = (den.sum().item(), den, re(sims) * 64, re(attns) * 64, padded)
    return out + (re(raws) * 64,) if raw_attn else out


@torch.no_grad()
def predict_offset(model, img, prompt, mask, offset=0, chunk=4, amp=False):
    """A13: dịch lưới cửa sổ theo chiều ngang. Cửa sổ bắt đầu ở 0, offset, offset+384, ... và
    w-384 (luôn phủ kín ảnh); chỗ chồng lấy trung bình như reassemble_patches.
    offset=0 -> đúng các cửa sổ của baseline (stride 384). Trả về (count, den, padded)."""
    img, padded = _pad_to_crop(img)
    _, _, h, w = img.shape
    xs = {0, w - CROP} | set(range(offset, w - CROP + 1, CROP))
    xs = sorted(x for x in xs if 0 <= x <= w - CROP)
    m = mask.to(img.device).view(1, 77, 1, 1)
    res = torch.zeros(1, 1, h, w, device=img.device)
    norm = torch.zeros(1, 1, h, w, device=img.device)
    for s in range(0, len(xs), chunk):
        xb = xs[s:s + chunk]
        p = torch.cat([img[:, :, :CROP, x:x + CROP] for x in xb], 0)   # mọi ảnh FSC cao 384
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            den = model(p, [prompt] * len(xb), m.repeat(len(xb), 1, 1, 1))[0].float()
        den = torch.nn.functional.interpolate(den, scale_factor=8, mode="bilinear") / 64
        for x, d in zip(xb, den):
            res[:, :, :CROP, x:x + CROP] += d
            norm[:, :, :CROP, x:x + CROP] += 1
    den = res / norm.clamp(min=1) / DIV
    return den.sum().item(), den, padded


def set_timestep(model, t=0, noise=False, seed=42):
    """A11: paper ghi timestep t = 1, code gốc dùng t = 0 và không thêm nhiễu (Count.extract_feat).
    Thay extract_feat để dùng timestep t, tùy chọn thêm nhiễu q_sample đúng mức của SD v1.5
    (scaled-linear betas 0.00085–0.012, 1000 bước). Latent của T2ICount không nhân scale_factor
    0.18215 -> đổi sang thang đã scale để tính nhiễu rồi đổi lại, giữ đúng tỉ lệ tín hiệu/nhiễu như SD.
    t=0, noise=False = đúng code gốc. Nhiễu dùng Generator riêng (seed) -> tất định giữa các lần chạy."""
    import types
    betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
    abar = float(torch.cumprod(1 - betas, 0)[t])
    gen = torch.Generator(device="cuda").manual_seed(seed)
    SF = 0.18215

    def extract_feat(self, img, prompt):
        with torch.no_grad():
            latents = self.vae.encode(img)
            c = self.clip.encode(prompt)
        z = latents.mode().detach()
        if noise:
            eps = torch.randn(z.shape, generator=gen, device=z.device, dtype=z.dtype)
            z = (abar ** 0.5 * z * SF + (1 - abar) ** 0.5 * eps) / SF
        tt = torch.full((img.shape[0],), t, device=img.device).long()
        return self.unet(z, tt, c_crossattn=[c]), c

    model.extract_feat = types.MethodType(extract_feat, model)
    return abar


def iter_fsc(data_root, split, names=None):
    """FSC-147 val/test qua đúng lớp ObjectCount của repo (bám sát test.py)."""
    # Không dùng `from datasets.dataset import ...`: thư mục datasets/ của repo không có
    # __init__.py, còn transformers/PL đã import gói HuggingFace `datasets` vào sys.modules
    # -> Python tìm nhầm sang gói HF. Load thẳng file theo đường dẫn để tránh trùng tên.
    import importlib.util
    spec = importlib.util.spec_from_file_location("t2i_repo_dataset", os.path.join(REPO, "datasets", "dataset.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    ObjectCount = mod.ObjectCount
    ds = ObjectCount(data_root, CROP, 8, split, 224)
    keep = None if names is None else {str(n) for n in names}   # chỉ chạy tập con ảnh (theo tên)
    for i, path in enumerate(ds.im_list):
        if keep is not None and os.path.basename(path).split(".")[0] not in keep:
            continue
        img, gt, prompt, mask, name = ds[i]
        yield name, img.unsqueeze(0), float(gt), prompt, mask


def iter_subset(data_root, json_path):
    """FSC-147-S (v1 hoặc v2): json {filename: {'count', 'class'}} như simple_subset_test.py."""
    meta = json.load(open(json_path))
    for fn, v in meta.items():
        assert "count" in v and "class" in v, f"Cấu trúc json khác dự kiến: {list(v)}"
        img = Image.open(os.path.join(data_root, "images_384_VarV2", fn)).convert("RGB")
        yield os.path.splitext(fn)[0], TF(img).unsqueeze(0), float(v["count"]), v["class"], make_mask(v["class"])


def run_eval(model, iterator, out_csv, device="cuda", log_every=100, fn=None, **pred_kw):
    """Chạy cả tập, ghi CSV từng ảnh, trả về dict MAE/RMSE.
    fn: hàm dự đoán thay cho predict (cùng chữ ký trả về). CSV đã có thì đọc lại, không chạy lại
    (tiện khi kernel chết giữa chừng; xóa CSV nếu muốn chạy lại)."""
    if os.path.exists(out_csv):
        rows = list(csv.DictReader(open(out_csv, encoding="utf-8")))
        e = np.array([float(r["gt"]) - float(r["pred"]) for r in rows])
        res = dict(n=len(e), MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                   n_padded=sum(int(r["padded"]) for r in rows),
                   total_sec=round(sum(float(r["sec"]) for r in rows), 1), cached=True)
        print(f"[{os.path.basename(out_csv)}] (đã có, đọc lại) {res}")
        return res
    fn = fn or predict
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    errs, rows, t0 = [], [], time.time()
    for i, (name, img, gt, prompt, mask) in enumerate(iterator):
        ts = time.time()
        pred, _, padded = fn(model, img.to(device), prompt, mask, **pred_kw)
        rows.append(dict(name=name, prompt=prompt, gt=gt, pred=round(pred, 4),
                         abs_err=round(abs(gt - pred), 4), H=img.shape[2], W=img.shape[3],
                         padded=int(padded), sec=round(time.time() - ts, 3)))
        errs.append(gt - pred)
        if (i + 1) % log_every == 0:
            e = np.array(errs)
            print(f"  {i+1} ảnh | MAE {np.abs(e).mean():.2f} | {time.time()-t0:.0f}s")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    e = np.array(errs)
    res = dict(n=len(e), MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
               n_padded=int(sum(r["padded"] for r in rows)), total_sec=round(time.time() - t0, 1))
    print(f"[{os.path.basename(out_csv)}] {res}")
    return res