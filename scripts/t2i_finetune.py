"""t2i_finetune.py — B2 (fine-tune decoder với hard negative) và B3 (học vector ngữ cảnh prompt, kiểu CoOp).

Ô t2i_finetune.py của notebook 10 / 11 sinh từ file này. Cần t2i_eval.py (cùng thư mục) và repo T2ICount (T2I_REPO).

Phát hiện khi đọc code train gốc (datasets/dataset.py, utils/regression_trainer.py):
  - ~25% mẫu train đã là mẫu âm: prompt = class NGẪU NHIÊN của ảnh khác, density 0 -> gần như luôn là class xa nghĩa.
  - get_reg_loss = MS-SSIM trên vùng GT > ngưỡng + TV trên density CHUẨN HÓA theo tổng -> với mẫu âm (GT = 0) loss
    gần như không phụ thuộc độ lớn density, tức không ép số đếm về 0. Mẫu âm chỉ được giám sát qua RRC loss trên sim map.
B2: thêm hard negative (class gần nghĩa, cosine trong [neg_lo, neg_hi]) + loss số đếm tường minh |Σ pred| / 60 cho mẫu âm,
    chỉ train decoder (UNet, VAE, CLIP đóng băng).
B3: giữ nguyên toàn bộ trọng số, chỉ học n_ctx vector embedding đặt trước tên class ("x x x x {cls}"), khởi tạo từ
    embedding của "a photo of a"; gradient đi qua CLIP text encoder và UNet (đóng băng).
"""
import importlib.util
import os
import random
import types

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import t2i_eval as E

DIV = E.DIV
CROP = E.CROP


def _repo_module(rel, name):
    """Load file của repo theo đường dẫn (tránh trùng tên gói `datasets` / `utils` của HF)."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(E.REPO, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def repo_losses():
    """get_reg_loss, RRC_loss chép nguyên văn từ utils/regression_trainer.py của repo (không import thẳng file đó vì
    nó `from datasets.dataset import ...`, trùng tên gói HF `datasets`); cal_avg_ms_ssim load theo đường dẫn."""
    ms_ssim = _repo_module("utils/ssim_loss.py", "t2i_repo_ssim").cal_avg_ms_ssim

    def get_normalized_map(density_map):
        B, C, H, W = density_map.size()
        mu_sum = density_map.view([B, -1]).sum(1).unsqueeze(1).unsqueeze(2).unsqueeze(3)
        return density_map / (mu_sum + 1e-6)

    def get_reg_loss(pred, gt, threshold, level=3, window_size=3):
        mask = gt > threshold
        loss_ssim = ms_ssim(pred * mask, gt * mask, level=level, window_size=window_size)
        mu_normed, gt_mu_normed = get_normalized_map(pred), get_normalized_map(gt)
        tv_loss = (torch.nn.L1Loss(reduction='none')(mu_normed, gt_mu_normed).sum(1).sum(1).sum(1)).mean(0)
        return loss_ssim + 0.1 * tv_loss

    def RRC_loss(simi, ambiguous_negative_map, positive_map):
        pos = (1 - simi) * positive_map
        neg = torch.clamp(simi, min=0) * (ambiguous_negative_map == 0) * (positive_map == 0)
        pos_num = positive_map.flatten(1).sum(dim=1)
        neg_num = ((ambiguous_negative_map == 0) * (positive_map == 0)).flatten(1).sum(dim=1)
        loss = 2 * pos.flatten(1).sum(dim=1) / (pos_num + 1e-7) + neg.flatten(1).sum(dim=1) / (neg_num + 1e-7)
        return loss.mean()

    return get_reg_loss, RRC_loss


def train_dataset(data_root):
    """ObjectCount ở chế độ train (augmentation + mẫu âm ngẫu nhiên đúng như paper)."""
    mod = _repo_module("datasets/dataset.py", "t2i_repo_dataset_train")
    return mod.ObjectCount(data_root, CROP, 8, "train", 224)


def collate(batch):
    imgs, dens, prompts, masks, amasks = zip(*batch)
    return torch.stack(imgs), torch.stack(dens), list(prompts), torch.stack(masks), torch.stack(amasks)


@torch.no_grad()
def text_feats(model, classes):
    """Embedding text như model dùng (trung bình token class, chuẩn hóa L2): dict class -> (768,)."""
    out = {}
    for c in classes:
        f = model.clip.encode([c])[0]
        m = E.make_mask(c).to(f.device).float()
        v = (f * m[:, None]).sum(0) / m.sum()
        out[c] = v / v.norm()
    return out


def near_pairs(model, classes, lo, hi, singular):
    """class -> danh sách class gần nghĩa (cosine trong [lo, hi], không chung từ ở dạng số ít)."""
    tf = text_feats(model, classes)
    words = {c: {singular(w) for w in c.lower().split()} for c in classes}
    res = {}
    for c in classes:
        res[c] = [o for o in classes if o != c and not (words[o] & words[c]) and lo <= float(tf[o] @ tf[c]) <= hi]
    return res


class HardNegatives:
    """Ảnh train ngẫu nhiên, augmentation như train gốc (rescale ×[1,2] với xác suất 0.5, crop 384, lật), prompt = class
    gần nghĩa với class thật, density 0, img_attn 0. Ảnh hẹp hơn 384 được phóng tới đủ 384."""

    def __init__(self, data_root, names, cls_of, near, seed):
        self.root, self.cls_of, self.near = data_root, cls_of, near
        self.names = [n for n in names if near.get(cls_of[n])]
        self.rng = random.Random(seed)

    def sample(self):
        n = self.rng.choice(self.names)
        img = Image.open(f"{self.root}/images_384_VarV2/{n}.jpg").convert("RGB")
        w, h = img.size
        s = max(CROP / w, CROP / h, 1.0) * (1 + self.rng.random() if self.rng.random() >= 0.5 else 1.0)
        if s != 1.0:
            img = img.resize((max(CROP, round(w * s)), max(CROP, round(h * s))), Image.BICUBIC)
        w, h = img.size
        i, j = self.rng.randint(0, h - CROP), self.rng.randint(0, w - CROP)
        img = img.crop((j, i, j + CROP, i + CROP))
        if self.rng.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        c = self.rng.choice(self.near[self.cls_of[n]])
        z = torch.zeros(1, CROP // 8, CROP // 8)
        return E.TF(img), z, c, E.make_mask(c), z.clone()


def model_loss(model, batch, reg_loss_fn, rrc_fn, lam_neg, device="cuda", prompts_override=None, masks_override=None,
               lam_pos=0.0):
    """Loss như train gốc (reg + 0.01·RRC×2) + lam_neg · |count| trung bình trên các mẫu có GT = 0
    + lam_pos · |count − GT| / (GT + 1) trên mẫu dương (B2 v2: loss gốc không phạt sai độ lớn số đếm ở mẫu dương,
    nên chỉ phạt mẫu âm làm model đếm thiếu khắp nơi — notebook 10). Sai số tương đối để ảnh đông không lấn át."""
    imgs, dens, prompts, masks, amasks = batch
    imgs, gt = imgs.to(device), dens.to(device) * 60
    prompts = prompts_override or prompts
    masks = (masks_override if masks_override is not None else masks).to(device).unsqueeze(2).unsqueeze(3)
    pred, sim2, sim1, attn = model(imgs, prompts, masks)
    AN = (attn * amasks.to(device)) >= 0.3
    P = gt >= 1e-3 * 60
    loss = reg_loss_fn(pred, gt, threshold=1e-3 * 60) + 0.01 * rrc_fn(sim2, AN, P) + 0.01 * rrc_fn(sim1, AN, P)
    cnt = pred.flatten(1).sum(1) / 60
    neg = gt.flatten(1).sum(1) == 0
    lneg = cnt[neg].abs().mean() if neg.any() else cnt.sum() * 0
    if lam_pos:
        gcnt = gt.flatten(1).sum(1) / 60
        lpos = ((cnt - gcnt).abs() / (gcnt + 1))[~neg].mean() if (~neg).any() else cnt.sum() * 0
        loss = loss + lam_pos * lpos
    return loss + lam_neg * lneg, float(lneg)


# ---------------------------------------------------------------- B3: vector ngữ cảnh prompt
class PromptContext(torch.nn.Module):
    """n_ctx vector thay cho embedding của n_ctx token placeholder "x" ở đầu prompt "x x x x {cls}"."""

    def __init__(self, model, n_ctx=4, init="a photo of a"):
        super().__init__()
        clip = model.clip
        self.tok, self.emb = clip.tokenizer, clip.transformer.text_model.embeddings.token_embedding
        ids = self.tok(init, add_special_tokens=False)["input_ids"][:n_ctx]
        assert len(ids) == n_ctx, f"init cần đúng {n_ctx} token"
        self.ctx = torch.nn.Parameter(self.emb.weight[ids].detach().clone().float())
        self.n_ctx = n_ctx
        self.template = " ".join(["x"] * n_ctx) + " {cls}"
        assert len(self.tok("x x", add_special_tokens=False)["input_ids"]) == 2, "token 'x' phải là 1 token"

    def prompt(self, cls):
        return self.template.format(cls=cls)

    def mask(self, cls):
        return E.make_mask_template(self.template, cls)[1]

    def install(self, model):
        """Hook: thay embedding vị trí 1..n_ctx (sau BOS) bằng ctx; viết lại extract_feat để CLIP có gradient."""
        ctx_mod = self

        def hook(_m, _inp, out):
            out = out.clone()
            out[:, 1:1 + ctx_mod.n_ctx] = ctx_mod.ctx.to(out.dtype)
            return out

        self.handle = self.emb.register_forward_hook(hook)
        # Gradient checkpointing của ldm (CheckpointFunction) đòi grad cho mọi tham số kể cả tham số đóng băng
        # -> tắt khi học ctx (tốn VRAM hơn), bật lại ở remove().
        self.ckpt_flags = []
        for m in model.unet.modules():
            for a in ("checkpoint", "use_checkpoint"):
                if isinstance(getattr(m, a, None), bool):
                    self.ckpt_flags.append((m, a, getattr(m, a)))
                    setattr(m, a, False)

        def extract_feat(self_, img, prompt):
            with torch.no_grad():
                z = self_.vae.encode(img).mode().detach()
            c = self_.clip.encode(prompt)                         # có gradient tới ctx
            t = torch.zeros((img.shape[0],), device=img.device).long()
            return self_.unet(z, t, c_crossattn=[c]), c

        model.extract_feat = types.MethodType(extract_feat, model)

    def remove(self, model):
        self.handle.remove()
        for m, a, v in self.ckpt_flags:
            setattr(m, a, v)
        del model.extract_feat                                     # về lại Count.extract_feat gốc


def freeze_all(model):
    for p in model.parameters():
        p.requires_grad_(False)


def seed_everything(seed):
    E.seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
