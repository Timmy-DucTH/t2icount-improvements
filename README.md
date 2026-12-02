# T2ICount++ — Cải tiến T2ICount cho bài toán đếm vật thể zero-shot

Đồ án môn **CS331 – Thị giác máy tính nâng cao** (UIT). Hạn nộp: **08/12/2026** (báo cáo, code, slide, demo).

Đề tài: tái lập kết quả của **T2ICount** rồi thử nhiều hướng cải tiến, mỗi hướng được đo so với baseline do nhóm tự chạy lại.

- Paper: Qian et al., *T2ICount: Enhancing Cross-modal Understanding for Zero-Shot Counting*, CVPR 2025
- Code gốc: https://github.com/cha15yq/T2ICount (commit đã dùng: `289d3fb95d435a3d19d2687c02211a40e4477e31`)
- Môi trường chạy: Kaggle, GPU T4 x1, bật Internet

> **Đọc phần [Tiến độ](#2-tiến-độ) trước** để biết dự án đang ở bước nào. Ai làm xong một bước thì cập nhật bảng đó và ghi thêm vào [Nhật ký](#6-nhật-ký-thay-đổi).

---

## 1. Cấu trúc thư mục

Ký hiệu: ✅ đã có · 🕓 dự kiến, chưa tạo

```
T2ICount_project/
├── README.md                          ✅ file này: cấu trúc + tiến độ
├── 00_setup_reproduce_baseline.ipynb  ✅ cài đặt, tải dữ liệu, tái lập baseline
├── notebooks/                         🕓 mỗi hướng cải tiến một notebook
│   ├── 01_A1_overlap_stride.ipynb     🕓
│   ├── 02_A2_prompt_ensemble.ipynb    🕓
│   ├── 03_A3_tta_fp16.ipynb           🕓
│   ├── 04_A4_text_sensitivity.ipynb   🕓
│   └── 05_A5_fruit_crossdomain.ipynb  🕓
├── results/                           ✅ tải từ /kaggle/working/results/ về
│   ├── baseline/                      ✅ CSV từng ảnh + summary.json + compare_published.csv
│   └── <tên_hướng>/                   🕓 cùng định dạng với baseline
├── demo/                              🕓 app Gradio
└── docs/                              🕓 báo cáo, slide, ghi chú paper
```

Quy ước:
- Notebook đặt tên theo mẫu `NN_<mã hướng>_<mô_tả>.ipynb`. Mã hướng lấy từ [mục 3](#3-các-hướng-cải-tiến).
- Mỗi notebook ghi kết quả vào `results/<mã hướng>/`, gồm **CSV từng ảnh** với các cột `name, prompt, gt, pred, abs_err, ...` và file `summary.json`. Nhờ vậy có thể so sánh từng ảnh với baseline.
- **Không commit** checkpoint, ảnh dataset hay file `.ckpt`/`.pth`. Các file này được tải trực tiếp trên Kaggle (xem [mục 4](#4-cách-chạy)).

---

## 2. Tiến độ

Cập nhật lần cuối: **03/12/2026**

Trạng thái: ⬜ chưa làm · 🔄 đang làm · ✅ xong · ❌ bỏ hoặc thất bại (ghi lý do)

| # | Bước | Trạng thái | Ghi chú |
|---|---|---|---|
| 0.1 | Đọc paper, kiểm tra repo có checkpoint không | ✅ | Có checkpoint chính thức trên Google Drive |
| 0.2 | Notebook cài đặt và tải dữ liệu | ✅ | Đã tải đủ SD v1.5, checkpoint T2ICount, ảnh FSC-147 (6.146 ảnh) và annotation |
| 0.3 | Sửa lỗi tương thích thư viện | ✅ | 4 bản vá import + `transformers<5` (4.57.6) + load `datasets/dataset.py` theo đường dẫn (trùng tên gói HF `datasets`) |
| 0.4 | Load model và chạy thử 1 ảnh | ✅ | `missing=0`, `unexpected=1` (buffer `position_ids`, vô hại). VRAM đỉnh 5.5 GB, ~1 s/ảnh |
| 0.5 | **Tái lập baseline** (FSC-147 val/test, FSC-147-S v1/v2) | ✅ | Lệch tối đa 0.09 MAE so với số công bố. Xem [mục 5](#5-kết-quả) |
| A1 | Cửa sổ trượt chồng nhau | ⬜ | |
| A2 | Prompt engineering / prompt ensemble | ⬜ | |
| A3 | Test-time augmentation, fp16 | ⬜ | |
| A4 | Đánh giá độ nhạy với text (class không có trong ảnh) | ⬜ | |
| A5 | Đánh giá chéo miền trên tập trái cây | ⬜ | |
| B1 | Đóng băng U-Net, train lại HSCM + Counter | ⬜ | Tùy chọn, chỉ làm nếu còn thời gian |
| D1 | Phân tích lỗi và trực quan hóa density map | ⬜ | |
| D2 | Báo cáo | ⬜ | |
| D3 | Slide | ⬜ | |
| D4 | Demo Gradio | ⬜ | |

**Việc tiếp theo:** làm các hướng chỉ cần suy luận (A1–A4), chọn cấu hình trên val. Ưu tiên theo phân tích lỗi baseline ở [mục 5](#5-kết-quả).

---

## 3. Các hướng cải tiến

| Mã | Hướng | Căn cứ | Chi phí |
|---|---|---|---|
| A1 | Cửa sổ trượt chồng nhau (stride 192 hoặc 256), ghép kết quả bằng trung bình | `test.py` gốc dùng stride = 384, các cửa sổ không chồng nhau | Chỉ suy luận |
| A2 | Template prompt, từ đồng nghĩa, lấy trung bình density map của nhiều prompt | Paper dùng thẳng tên class làm prompt | Chỉ suy luận |
| A3 | Test-time augmentation (lật ảnh, nhiều tỉ lệ) và chạy fp16 | Lúc train có rescale ngẫu nhiên trong [1, 2]; code gốc chạy fp32 | Chỉ suy luận |
| A4 | Nhập prompt cho class không có trong ảnh, kỳ vọng mô hình đếm ra khoảng 0 | Mở rộng ý tưởng của FSC-147-S | Chỉ suy luận |
| A5 | Đánh giá trên tập trái cây (số bbox YOLO dùng làm số lượng ground-truth) | Paper nêu hướng tương lai là dataset đa dạng hơn | Chỉ suy luận |
| B1 | Lưu sẵn đặc trưng của U-Net đã đóng băng, train lại HSCM + Counter | Thích nghi miền; thử lại siêu tham số của loss | Train nhẹ |
| C | Thay backbone (SD 2.1/SDXL), train lại toàn bộ | Paper train 400 epoch trên RTX A6000 | Chỉ ghi ở mục hướng phát triển |

**Quy tắc so sánh công bằng:**
1. So với **baseline nhóm tự chạy lại**, không so với số trong paper.
2. Chọn siêu tham số (stride, prompt, tỉ lệ TTA) **trên tập val**. Tập test **chỉ chạy một lần** với cấu hình đã chọn.
3. Ghi rõ đánh giá trên FSC-147-S **v1 (196 ảnh, bản trong paper) hay v2 (230 ảnh, bản README)**.
4. Với A5, chỉ gọi là "đánh giá chéo miền", không gọi là zero-shot, vì FSC-147 có thể đã chứa các class trái cây.

---

## 4. Cách chạy

1. Tạo notebook trên Kaggle, chọn **Accelerator = GPU T4 x1** và **Internet = On**. Nếu chạy bằng "Save Version" thì phải bật GPU trước khi bấm Save.
2. Upload `00_setup_reproduce_baseline.ipynb` rồi chạy từ trên xuống. Notebook tự làm các việc sau:
   - clone repo gốc và sửa import cho tương thích;
   - tải Stable Diffusion v1.5 và checkpoint T2ICount vào `/tmp/t2i`;
   - tải ảnh và annotation FSC-147;
   - tạo `/kaggle/working/t2i_eval.py`, module suy luận và đánh giá dùng chung cho mọi hướng;
   - chạy baseline và ghi kết quả vào `/kaggle/working/results/baseline/`.
3. Tải thư mục `results/` về và đặt vào `results/` của repo.

### Các chỗ đã sửa trong code gốc (ô 4 của notebook)

Các chỗ sửa chỉ đổi import, không đổi logic mô hình.

| File | Lý do |
|---|---|
| `ldm/models/diffusion/ddpm.py` | `rank_zero_only` đã chuyển sang `pytorch_lightning.utilities.rank_zero` |
| `ldm/models/autoencoder.py` | Gói `taming` chỉ dùng cho VQModel, cho phép thiếu |
| `ldm/modules/encoders/modules.py` | Gói `clip` (openai) không được T2ICount dùng, cho phép thiếu |
| `models/diff_unet.py` | transformers mới đã bỏ `_expand_mask`, định nghĩa lại hàm này như bản cũ |
| (ô 3) | transformers 5.x đã bỏ `CLIPTextTransformer` nên cài lại `transformers<5` |
| (ô 6) `datasets/dataset.py` | Thư mục không có `__init__.py`, bị gói HF `datasets` che mất nên load theo đường dẫn file |

`t2i_eval.py` còn ép `torch.load(weights_only=False)` để load được checkpoint SD trên torch ≥ 2.6.

> Ô 3 hạ `huggingface-hub` xuống 0.36, không tương thích với `gradio` 6.x có sẵn trên Kaggle. Demo Gradio (D4) nên chạy ở session riêng hoặc pin gradio cũ hơn.

---

## 5. Kết quả

### 5.1 Baseline tái lập (03/12/2026)

Cấu hình: checkpoint chính thức `best_model_paper.pth`, seed 42, stride 384 (không chồng lấn), fp32, `chunk=4`, prompt = tên class. Kaggle T4, torch 2.11.0+cu130, transformers 4.57.6, repo commit `289d3fb`. Kết quả: `results/baseline/`.

| Tập | MAE công bố | RMSE công bố | Nguồn | MAE nhóm chạy lại | RMSE nhóm chạy lại |
|---|---|---|---|---|---|
| FSC-147 val | 13.78 | 58.78 | README repo | 13.80 | 58.92 |
| FSC-147 test | 11.76 | 97.86 | README repo / paper Bảng 1 | 11.67 | 97.63 |
| FSC-147-S v1 (196 ảnh) | 4.69 | 8.06 | paper Bảng 2 | 4.69 | 8.06 |
| FSC-147-S v2 (230 ảnh) | 5.99 | 10.55 | README repo | 5.99 | 10.55 |
| CARPK | 8.61 | 13.47 | paper Bảng 3 | chưa chạy | chưa chạy |

Chênh lệch nhỏ ở val/test nhiều khả năng do khác phiên bản thư viện (paper dùng torch 1.11, transformers 4.19.2).

### 5.2 Phân tích lỗi baseline (từ CSV từng ảnh)

- **Lỗi tập trung ở vài ảnh rất đông.** Test: riêng 5 ảnh chiếm 33% tổng sai số tuyệt đối. Bỏ 5 ảnh đó thì MAE còn 7.82, RMSE còn 20.23. Ảnh `1123` (markers, GT 3701, dự đoán 526) gần như quyết định RMSE.
- **Ảnh đông bị đếm thiếu có hệ thống.** Nhóm GT > 500: bias −267 (val) và −413 (test). Nhóm GT 200–500 trên val: bias −57. Ứng viên: TTA phóng to ảnh (A3), vì lúc train có rescale ×[1, 2] mà lúc test thì không.
- **Một số ảnh bị bỏ sót hoàn toàn hoặc đếm nhầm vật thể.** Test: sheep `7042`, `7075` (GT ~195, dự đoán 0); legos `7171` (GT 13, dự đoán 809). Ứng viên: prompt ensemble (A2).
- **FSC-147-S (số lượng nhỏ) bị đếm thừa.** 86–88% ảnh có dự đoán > GT, bias +4.2 (v1) / +5.7 (v2) ở nhóm GT ≤ 20. Ví dụ `4058` lighters (GT 1, dự đoán 62). Liên quan độ nhạy với text (A4).
- 92% ảnh có W > 384 nên phải chia nhiều cửa sổ; không ảnh nào phải pad. Đây là căn cứ cho A1.

### 5.3 Các hướng cải tiến

Sẽ được thêm sau. Mỗi dòng phải ghi rõ cấu hình và đường dẫn tới file kết quả.

### Những điểm code gốc khác paper (cần nêu trong báo cáo)

- Paper ghi trích đặc trưng ở timestep **t = 1**, còn code dùng **t = 0** và không thêm nhiễu (`models/reg_model.py`). Vì vậy suy luận hoàn toàn tất định.
- Lệnh train trong README dùng weight decay **5e-5**, còn paper ghi **1e-4**.
- FSC-147-S có hai phiên bản: v1 (196 ảnh) và v2 (230 ảnh).
- Metric được in ra với nhãn "MSE" nhưng thực chất là RMSE.

---

## 6. Nhật ký thay đổi

Ghi mới nhất ở trên cùng: `ngày — người — việc đã làm — kết quả hoặc file liên quan`.

- **03/12/2026** — Tái lập baseline thành công (MAE lệch ≤ 0.09 so với số công bố), lưu `results/baseline/`, thêm phân tích lỗi vào mục 5.2.
- **03/12/2026** — Sửa ô 6: load `datasets/dataset.py` theo đường dẫn vì trùng tên với gói HF `datasets` (lỗi `ModuleNotFoundError` ở ô 7).
- **03/12/2026** — Tạo README (cấu trúc thư mục và bảng tiến độ).
- **02/12/2026** — Sửa notebook 00: thêm bước kiểm tra GPU ở ô 1, ép `transformers<5` ở ô 3.
- **02/12/2026** — Chạy notebook 00 lần đầu. Tải dữ liệu thành công, sửa import thành công, nhưng lỗi ở ô 7 vì chạy trên CPU (`torch 2.11.0+cpu`) và transformers 5.20.2 không còn `CLIPTextTransformer`.
- **02/12/2026** — Đổi đề tài sang cải tiến T2ICount. Đọc paper và repo, viết notebook 00.

---

## 7. Tài liệu tham khảo

- Qian et al., *T2ICount: Enhancing Cross-modal Understanding for Zero-Shot Counting*, CVPR 2025. Code: https://github.com/cha15yq/T2ICount
- FSC-147 (ảnh và annotation): https://github.com/cvlab-stonybrook/LearningToCountEverything
