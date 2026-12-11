# T2ICount++ — Cải tiến T2ICount cho bài toán đếm vật thể zero-shot

Đồ án môn **CS331 – Thị giác máy tính nâng cao** (UIT).

Đề tài: tái lập kết quả của **T2ICount** rồi thử nhiều hướng cải tiến, mỗi hướng được đo so với baseline do nhóm tự chạy lại.

- Paper: Qian et al., *T2ICount: Enhancing Cross-modal Understanding for Zero-Shot Counting*, CVPR 2025
- Code gốc: https://github.com/cha15yq/T2ICount (commit đã dùng: `289d3fb95d435a3d19d2687c02211a40e4477e31`)
- Môi trường chạy: Kaggle, GPU T4 x1, bật Internet

> **Viết báo cáo / slide:** đọc [mục 6 — Lịch sử phương pháp](#6-lịch-sử-phương-pháp--nguồn-để-viết-báo-cáo-và-slide). Mỗi thí nghiệm mới phải thêm một thẻ vào đó.

---

## 1. Cấu trúc thư mục

```
T2ICount_project/
├── notebooks/        notebook Kaggle 00–17 (tái lập baseline + từng hướng cải tiến + demo); mỗi notebook có ô "Kết quả" dưới tiêu đề
├── results/          kết quả đã commit: baseline/ (notebook tải từ GitHub), 12_B2v2/, 13_B3v2/, 14_diag_B2v2/
├── kaggle_outputs/   output tải từ Kaggle của các hướng cải tiến (CSV, log, trọng số .pt); KHÔNG commit
├── scripts/          code chạy local: module suy luận / fine-tune, phân tích từ CSV, vẽ hình
├── demo/             demo Gradio (app.py)
└── docs/
    └── figures/      PNG cho báo cáo / slide
```

---

## 2. Các hướng cải tiến

| Mã | Hướng | Căn cứ | Chi phí |
|---|---|---|---|
| A1 | Cửa sổ trượt chồng nhau (stride 192 hoặc 256), ghép kết quả bằng trung bình | `test.py` gốc dùng stride = 384, các cửa sổ không chồng nhau | Chỉ suy luận |
| A2 | Template prompt, từ đồng nghĩa, lấy trung bình density map của nhiều prompt | Paper dùng thẳng tên class làm prompt | Chỉ suy luận |
| A3 | Test-time augmentation (lật ảnh, nhiều tỉ lệ) và chạy fp16 | Lúc train có rescale ngẫu nhiên trong [1, 2]; code gốc chạy fp32 | Chỉ suy luận |
| A4 | Nhập prompt cho class không có trong ảnh, kỳ vọng mô hình đếm ra khoảng 0 | Mở rộng ý tưởng của FSC-147-S | Chỉ suy luận |
| A5 | Đánh giá trên tập trái cây (số bbox YOLO dùng làm số lượng ground-truth) | Paper nêu hướng tương lai là dataset đa dạng hơn | Chỉ suy luận |
| A6 | Độ bất đồng giữa các prompt template làm điểm bất định (risk–coverage) | E5: template đổi số đếm rất khác nhau tùy ảnh | Không cần GPU (CSV của E5) |
| A9 | Tỉ lệ đếm prompt sai theo cosine của cặp class | Mở rộng E6 | Không cần GPU (CSV của E6) |
| A10 | Hiệu chỉnh số đếm hậu kỳ (scale khi pred > τ, isotonic) khớp trên val | Ảnh đông bị đếm thiếu có hệ thống (4.2) | Không cần GPU |
| A11 | Timestep t = 1 (như paper) thay vì t = 0 (như code) | Điểm khác paper – code (mục 4) | Chỉ suy luận |
| A12 | Độ bền với nhiễu ảnh | Thông điệp "mô hình giòn" (6.2) | Chỉ suy luận |
| A7 / A8 | Zoom có điều kiện (theo pred0 và độ lệch giữa tỉ lệ) / median số đếm đa tỉ lệ | E3: zoom giúp ảnh đông, hại ảnh thưa | Chỉ suy luận (zoom trên test) |
| A13 | Dịch lưới cửa sổ (offset 96/192/288 px) | Số đếm phụ thuộc cách cắt cửa sổ? (gần E1) | Chỉ suy luận |
| A15 | CARPK (bãi đỗ xe, drone) | Paper có báo CARPK; nhóm chưa tái lập | Chỉ suy luận |
| A16 | Trừ density của prompt chung (`objects`) | E6: vật nổi bật được đếm với mọi prompt | Chỉ suy luận |
| B2 | Fine-tune decoder với hard negative (class gần nghĩa, GT = 0) + loss số đếm | E6 + đọc code train: mẫu âm gốc là class ngẫu nhiên và loss không ép số đếm về 0 | Train nhẹ (~40 phút T4) |
| B2 v2 | B2 + loss số đếm tương đối \|count − GT\| / (GT + 1) cho mẫu dương | B2: loss gốc không phạt sai độ lớn số đếm ở mẫu dương → đếm thiếu | Train nhẹ (~40 phút T4) |
| B3 v2 | B3 + loss số đếm như B2 v2 | B3: train loss không giảm với loss gốc | Train nhẹ (~30 phút T4) |
| B3 | Prompt tuning: học 4 vector ngữ cảnh trước tên class (CoOp) | E5: template viết tay đổi số đếm mạnh | Train nhẹ (~25 phút T4) |
| A14 | Gate density map bằng sim map (decoder) / cross-attention (UNet) của chính model | E6: decoder đếm vật nổi bật bất kể prompt; hai bản đồ này có sẵn nhưng code đánh giá bỏ qua | Chỉ suy luận, 1 lượt như baseline |
| B1 | Cache đầu vào Decoder từ backbone đã đóng băng, fine-tune HSCM + Counter với hai trọng số RRC | Kiểm tra liệu fine-tune Decoder có giảm sai số ở tập ít vật thể | 512 crop train, 3 epoch mỗi cấu hình |
| B4 | Thêm exemplar (vài box mẫu) vào mô hình | Hướng few-shot | Đổi kiến trúc + train lại: chỉ ghi ở mục hướng phát triển |
| C | Thay backbone (SD 2.1/SDXL), train lại toàn bộ | Paper train 400 epoch trên RTX A6000 | Chỉ ghi ở mục hướng phát triển |

**Quy tắc so sánh công bằng:**
1. So với **baseline nhóm tự chạy lại**, không so với số trong paper.
2. Chọn siêu tham số (stride, prompt, tỉ lệ TTA) **trên tập val**. Tập test **chỉ chạy một lần** với cấu hình đã chọn.
3. Ghi rõ đánh giá trên FSC-147-S **v1 (196 ảnh, bản trong paper) hay v2 (230 ảnh, bản README)**.
4. Với A5, chỉ gọi là "đánh giá chéo miền", không gọi là zero-shot, vì FSC-147 có thể đã chứa các class trái cây.

---

## 3. Cách chạy

- **Kaggle (mọi thí nghiệm):** GPU T4 16 GB, bật Internet. Notebook `00_setup_reproduce_baseline.ipynb` clone repo gốc, vá tương thích, tải Stable Diffusion v1.5, checkpoint T2ICount (`best_model_paper.pth`) và FSC-147, rồi chạy baseline. Các notebook sau dùng chung module suy luận `scripts/t2i_eval.py` (notebook fine-tune dùng thêm `scripts/t2i_finetune.py`); ảnh và checkpoint lấy từ Kaggle dataset gắn ở Input (xem 6.5).
- **Local (hình, demo):** RTX 4050 6 GB; `scripts/d1_*.py` vẽ hình, `demo/app.py` chạy demo Gradio.

### Các chỗ đã sửa trong code gốc

Code gốc viết cho torch 1.11 / transformers 4.19.2, không chạy được với thư viện mới. Các bản vá dưới đây chỉ đổi import hoặc kiểu số, không đổi logic mô hình.

| File | Lý do |
|---|---|
| `ldm/models/diffusion/ddpm.py` | `rank_zero_only` đã chuyển sang `pytorch_lightning.utilities.rank_zero` |
| `ldm/models/autoencoder.py` | Gói `taming` chỉ dùng cho VQModel, cho phép thiếu |
| `ldm/modules/encoders/modules.py` | Gói `clip` (openai) không được T2ICount dùng, cho phép thiếu |
| `models/diff_unet.py` | transformers mới đã bỏ `_expand_mask`, định nghĩa lại hàm này như bản cũ |
| Cài đặt | transformers 5.x đã bỏ `CLIPTextTransformer` nên cài `transformers<5` |
| `datasets/dataset.py` | Thư mục không có `__init__.py`, bị gói HF `datasets` che mất nên load theo đường dẫn file |
| `models/decoder.py` | **Sửa lỗi NaN khi chạy fp16:** tính `q @ kᵀ` và softmax bằng fp32. Chạy fp32 thì kết quả không đổi (lệch 0.0) |
| `torch.load` | Ép `weights_only=False` để load checkpoint SD trên torch ≥ 2.6 |

---

## 4. Kết quả

### 4.1 Baseline tái lập

Cấu hình: checkpoint chính thức `best_model_paper.pth`, seed 42, stride 384 (không chồng lấn), fp32, `chunk=4`, prompt = tên class. Kaggle T4, torch 2.11.0+cu130, transformers 4.57.6, repo commit `289d3fb`. Kết quả: `results/baseline/`.

| Tập | MAE công bố | RMSE công bố | Nguồn | MAE nhóm chạy lại | RMSE nhóm chạy lại |
|---|---|---|---|---|---|
| FSC-147 val | 13.78 | 58.78 | README repo | 13.80 | 58.92 |
| FSC-147 test | 11.76 | 97.86 | README repo / paper Bảng 1 | 11.67 | 97.63 |
| FSC-147-S v1 (196 ảnh) | 4.69 | 8.06 | paper Bảng 2 | 4.69 | 8.06 |
| FSC-147-S v2 (230 ảnh) | 5.99 | 10.55 | README repo | 5.99 | 10.55 |
| CARPK (459 ảnh test) | 8.61 | 13.47 | paper Bảng 3 | 8.62 | 13.48 |

Chênh lệch nhỏ ở val/test nhiều khả năng do khác phiên bản thư viện (paper dùng torch 1.11, transformers 4.19.2).

### 4.2 Phân tích lỗi baseline (từ CSV từng ảnh)

- **Lỗi tập trung ở vài ảnh rất đông.** Test: riêng 5 ảnh chiếm 33% tổng sai số tuyệt đối. Bỏ 5 ảnh đó thì MAE còn 7.82, RMSE còn 20.23. Ảnh `1123` (markers, GT 3701, dự đoán 526) gần như quyết định RMSE.
- **Ảnh đông bị đếm thiếu có hệ thống.** Nhóm GT > 500: bias −267 (val) và −413 (test). Nhóm GT 200–500 trên val: bias −57. Ứng viên: TTA phóng to ảnh (A3), vì lúc train có rescale ×[1, 2] mà lúc test thì không.
- **Một số ảnh bị bỏ sót hoàn toàn hoặc đếm nhầm vật thể.** Test: sheep `7042`, `7075` (GT ~195, dự đoán 0); legos `7171` (GT 13, dự đoán 809). Ứng viên: prompt ensemble (A2).
- **FSC-147-S (số lượng nhỏ) bị đếm thừa.** 86–88% ảnh có dự đoán > GT, bias +4.2 (v1) / +5.7 (v2) ở nhóm GT ≤ 20. Ví dụ `4058` lighters (GT 1, dự đoán 62). Liên quan độ nhạy với text (A4).
- 92% ảnh có W > 384 nên phải chia nhiều cửa sổ; không ảnh nào phải pad. Đây là căn cứ cho A1.

### 4.3 Các phương án chính

Chọn cấu hình trên val, test chạy một lần. p là Wilcoxon cặp từng ảnh so với baseline (MAE val 13.80, test 11.67, FSC-147-S v1 4.69, v2 5.99). Chi tiết từng thí nghiệm ở thẻ mục 6.3.

| # | Phương án | Loại | Kết quả | Kết luận |
|---|---|---|---|---|
| PA1 | Zoom đa tỉ lệ (A8, thẻ E13): median số đếm ở ×1, ×1.5, ×2 khi pred0 > 100 | Suy luận | Test 11.67 → **10.94** (p = 0.018; 97 ảnh tốt lên / 74 tệ đi); FSC-147-S gần như không đổi | ✅ Tốt nhất trên test. Nhưng nếu chọn một cấu hình trên val giữa các họ thì val chọn A7; Bonferroni cho 3 họ đưa p lên 0.053 |
| PA2 | Gate density bằng cross-attention của model (A14, thẻ E7): `attn > 0.15` | Suy luận | Test 11.62 (p = 1.1e-9; 484 / 339); S-v1 4.53 (p = 3.2e-12); S-v2 5.71 (p = 4.0e-16); CARPK 8.62 → 8.02 (p = 0.048) | ⚠️ Có ý nghĩa thống kê nhưng rất nhỏ: chỉ cắt density nền, không chặn đếm vật nổi bật. Nhân đều ×0.992 cho test 11.51 |
| PA3 | Fine-tune decoder với hard negative (B2, thẻ E15) | Train | Số đếm class gần nghĩa 37.4 → 1.2; val 13.80 → 45.25 / 40.99 (bước 750 / 1500) | ❌ Val chọn checkpoint gốc, test không chạy. Đếm thiếu khắp nơi vì loss gốc không giữ độ lớn số đếm |
| PA4 | B2 + loss số đếm tương đối cho mẫu dương (B2 v2, thẻ E17, E21) | Train | Val 39.85; tổng pred / tổng GT trên val 0.38. Kiểm tra E21: pred / GT trên ảnh train 1.00, trên val 0.38 | ❌ Val chọn checkpoint gốc, test không chạy. Fit số đếm trên train nhưng đếm thiếu trên ảnh/class chưa thấy |
| PA5 | fp16 (autocast) + vá tràn số trong attention của decoder (A3, thẻ E4) | Suy luận | 300 ảnh val: NaN 179 → 0; MAE 17.979 so với 17.978 (fp32); nhanh 2.8× trên T4 | ✅ Tăng tốc, MAE không đổi |
| PA6 | Fine-tune HSCM + Counter, backbone đóng băng (B1, thẻ E19) | Train | S-v1 4.69 → **3.35** (p = 1.07e-14); S-v2 5.99 → 4.28 (p = 5.8e-20); test 11.30 (p = 0.924); val 14.33 (tệ hơn) | ⚠️ Tốt nhất trên ảnh ít vật, test không có ý nghĩa. Mới chạy seed 42; có xu hướng giảm số đếm (nhân đều ×0.7 cho S-v1 3.33) |

### 4.4 Các hướng phụ

| Mã (thẻ) | Hướng | Kết quả chính | Kết luận |
|---|---|---|---|
| A1 (E1) | Cửa sổ trượt chồng lấn, stride 192 / 256 | Val 13.76 (stride 192); đóng góp trên test −0.006; S-v1 4.69 → 5.04 do ảnh `6894` | ❌ Không hiệu quả, tốn 1.5× |
| A3 (E2) | TTA lật ngang | Val 13.68 (−0.12) | ❌ Lợi rất nhỏ, tốn 2× |
| A3 (E3) | Adaptive zoom ×2 khi pred0 > 200 (+ stride 192) | Val 12.37; test 11.57 (p = 0.13) | ⚠️ Val tốt, không chuyển sang test |
| A7 (E13) | E3 + điều kiện bất đồng prompt T2/T0 | Test 11.50 (p = 0.028) | ⚠️ Cấu hình val chọn giữa các họ zoom, thua A8 trên test |
| A13 (E13) | Dịch lưới cửa sổ 96 / 192 / 288 px | 300 ảnh test: 7.31–7.34 so với 7.33 (p > 0.7) | ❌ Không đổi |
| A2 (E5) | Prompt template / ensemble | T2 "a photo of a number of {cls}": test 11.36 (p = 0.09); S-v1 7.44, S-v2 8.80 (p < 0.01, tệ hơn) | ❌ Đánh đổi ảnh thưa – ảnh đông |
| A4 (E6) | Prompt sai class (near / random / far) | Test: tỉ lệ pred_sai / pred_đúng 1.00 (near), 0.006 (far), p = 9e-136; S-v1: prompt sai gần như không giảm số đếm | 🔍 Không phân biệt class gần nghĩa; ảnh ít vật thì đếm vật nổi bật |
| A9 (E6) | Tỉ lệ đếm prompt sai theo cosine cặp class | Ngưỡng cosine 0.195 (CI 95% 0.18–0.22) trên test; S-v1 không có ngưỡng | 🔍 Chuyển trạng thái rất hẹp |
| A6 (E8) | Độ bất đồng giữa template làm điểm bất định | Spearman 0.60 (val) / 0.46 (test); bỏ 20% ảnh bất định nhất: lỗi tương đối test 0.198 → 0.091 | 🔍 Mù với lỗi mọi template cùng mắc |
| A10 (E9) | Hiệu chỉnh số đếm hậu kỳ (scale / isotonic) | Scale: hệ số tối ưu 1.00; isotonic: test 13.65 (tệ hơn, p ≈ 0) | ❌ Bias theo GT, không theo pred |
| A11 (E10) | Timestep t = 1 như paper | Test 11.82 (p = 2e-6); thêm nhiễu 11.84 | ❌ Tệ hơn nhẹ, giữ t = 0 |
| A12 (E11) | Độ bền với nhiễu ảnh (300 ảnh test, sạch 7.33) | Blur σ = 2: 17.31; nhiễu σ = 15: 9.74 (p < 1e-6); JPEG, sáng/tối, thu nhỏ ½: không đổi có ý nghĩa | 🔍 Giòn với blur và nhiễu |
| A14b (E12) | Gate attention thô / chuẩn hóa toàn ảnh, tập chọn có mẫu âm | `img > 0.2`: test 11.70 (p = 3e-4, tệ hơn); S-v1 4.37, S-v2 5.39 | ❌ Không thắng E7; ảnh đông bị đếm thiếu |
| A16 (E12) | Trừ density của prompt chung `objects` | `sub0.25`: test 14.54, val 16.28; S-v1 3.70, S-v2 4.81 | ❌ Xóa cả vật thật |
| A15 (E14) | CARPK (chéo miền) | Tái lập 8.62 / 13.48 (paper 8.61 / 13.47) | ✅ Khớp paper |
| A5 (E20) | Chéo miền: tập trái cây (147 cặp ảnh–lớp) | MAE 4.47, RMSE 9.79, bias +4.21; đếm thừa 120/147 cặp; luôn đoán 1 cho MAE 1.12 | 🔍 Đếm thừa trên ảnh ít vật |
| B3 (E16) | Prompt tuning (CoOp, 4 vector ngữ cảnh) | Val 14.43–15.65; train loss không giảm | ❌ Val chọn baseline, test không chạy |
| B3 v2 (E18) | B3 + loss số đếm | Val 14.43 / 17.36 / 15.68 (bước 0 / 400 / 800) | ❌ Val chọn baseline, test không chạy |

### Những điểm code gốc khác paper (cần nêu trong báo cáo)

- Paper ghi trích đặc trưng ở timestep **t = 1**, còn code dùng **t = 0** và không thêm nhiễu (`models/reg_model.py`). Vì vậy suy luận hoàn toàn tất định.
- Lệnh train trong README dùng weight decay **5e-5**, còn paper ghi **1e-4**.
- FSC-147-S có hai phiên bản: v1 (196 ảnh) và v2 (230 ảnh).
- Metric được in ra với nhãn "MSE" nhưng thực chất là RMSE.

---

## 5. Tài liệu tham khảo

- Qian et al., *T2ICount: Enhancing Cross-modal Understanding for Zero-Shot Counting*, CVPR 2025. Code: https://github.com/cha15yq/T2ICount
- FSC-147 (ảnh và annotation): https://github.com/cvlab-stonybrook/LearningToCountEverything

---

## 6. Lịch sử phương pháp — nguồn để viết báo cáo và slide

Mục này ghi lại **vì sao** làm từng thí nghiệm, làm **thế nào**, ra **kết quả gì** và rút ra **điều gì**, theo đúng thứ tự thời gian. Mục đích: sau này đọc README là đủ để viết báo cáo (D2) và slide (D3) mà không cần mở lại notebook. Mỗi khi xong một thí nghiệm mới, thêm một thẻ vào 6.3.

### 6.1 Hướng dẫn cho người (hoặc Claude) viết báo cáo / slide

1. **Nguồn số liệu chuẩn:** bảng ở [mục 4](#4-kết-quả). Mục 6 chỉ trích lại số chính; nếu lệch nhau thì tin mục 4 và sửa mục 6. Chép số y nguyên, giữ 2 chữ số thập phân, không tự làm tròn lại.
2. **Báo cáo kết quả theo test, không theo val.** Val chỉ để chọn cấu hình. Mỗi kết quả test phải đi kèm p-value Wilcoxon và số ảnh tốt lên / tệ đi. Nếu p ≥ 0.05 thì viết "không có ý nghĩa thống kê", không viết "cải thiện".
3. **Luôn ghi rõ FSC-147-S v1 (196 ảnh, bản trong paper) hay v2 (230 ảnh, bản README repo).**
4. **Kết quả âm tính là kết quả.** Trình bày theo khung: giả thuyết → thiết kế → kết quả → vì sao không như kỳ vọng → bài học. Không giấu, không làm nhẹ.
5. **Không bịa hình hay số.** Hình phải vẽ từ file liệt kê trong mục "Hình gợi ý" của từng thẻ. CSV từng ảnh có các cột `name, prompt, gt, pred, abs_err, H, W, padded, sec`.
6. **Vị trí dữ liệu:** `results/baseline/` có trên GitHub; `kaggle_outputs/<NN_mã>/` **chỉ có ở máy local** (không commit). Nếu làm việc trên bản clone mới thì phải tải lại output Kaggle (xem 6.5).
7. Thuật ngữ: giữ tiếng Anh cho thuật ngữ kỹ thuật (density map, prompt, stride, TTA, autocast…), kèm giải thích tiếng Việt lần đầu xuất hiện.

### 6.2 Mạch câu chuyện của đồ án

1. **Bài toán:** đếm vật thể zero-shot theo text (class-agnostic counting). Cho ảnh và tên class, mô hình xuất density map; tổng density map là số lượng.
2. **Mô hình gốc T2ICount (CVPR 2025):** dùng Stable Diffusion v1.5 làm backbone trích đặc trưng (một bước denoise ở t = 0), module HSCM gộp đặc trưng nhiều tầng, Decoder có attention ảnh–text, Regressor xuất density map. Ảnh lớn được cắt thành cửa sổ 384×384.
3. **Bước 1 — Tái lập (E0):** chạy checkpoint chính thức trên Kaggle T4. Khớp số công bố (lệch ≤ 0.09 MAE). Phải vá 7 chỗ tương thích thư viện (mục 3).
4. **Bước 2 — Phân tích lỗi baseline:** 4 kiểu lỗi (mục 4.2): ảnh rất đông bị đếm thiếu; vài ảnh bỏ sót / đếm nhầm vật thể; ảnh ít vật thể bị đếm thừa; ảnh rộng phải chia nhiều cửa sổ.
5. **Bước 3 — Mỗi kiểu lỗi một giả thuyết, chỉ dùng suy luận (không train lại):** stride chồng lấn (E1), lật ngang (E2), adaptive zoom (E3), fp16 để tăng tốc (E4), prompt template / ensemble (E5). Thêm một phân tích độ nhạy với text (E6): hỏi bằng class không có trong ảnh.
6. **Bước 4 — Kết quả:** E1–E5 không cải thiện có ý nghĩa thống kê trên test; chỉ E7 có ý nghĩa thống kê nhưng mức cải thiện rất nhỏ. Mỗi hướng cho một phát hiện cụ thể:
   - Phóng to giúp ảnh đông nhưng hại ảnh thưa → cần thiết kế "adaptive".
   - Mô hình **rất nhạy với cách viết prompt**: "a number of" làm ảnh 1 vật thể bị đếm ra 165.
   - Bias của ảnh đông ngược chiều giữa val và test → cấu hình chọn trên val không chuyển được sang test.
   - fp16 nhanh 2.6× nhưng bị NaN do tràn số trong attention của Decoder; đã sửa (nhanh 2.8×, MAE không đổi).
   - Gate density bằng cross-attention của chính model (E7) cải thiện **có ý nghĩa thống kê nhưng rất nhỏ** (test −0.05 MAE, FSC-147-S −3 đến −5%): chỉ cắt được density nền, không chặn được việc đếm vật nổi bật.
   - Gate mạnh hơn (attention thô, tập chọn có mẫu âm, trừ density prompt chung: E12) chỉ chuyển lợi ích từ test sang FSC-147-S, vì ảnh đông bị đếm thiếu. Timestep t = 1 như paper hơi tệ hơn t = 0 của code (E10).
   - Mô hình bền với JPEG, độ sáng, thu nhỏ ½, nhưng blur làm đếm thiếu (MAE ×2.4) và nhiễu Gaussian làm đếm thừa (E11).
   - Train decoder với hard negative (E15) chặn được việc đếm class gần nghĩa (37 → 1) nhưng làm đếm thiếu khắp nơi, vì loss gốc không giữ độ lớn số đếm; prompt tuning (E16) không học được với loss gốc.
   - Thêm loss số đếm cho mẫu dương (E17) không cứu được: decoder sau fine-tune đếm đúng trên ảnh train (pred / GT 1.00) nhưng chỉ 0.38 trên 60 ảnh val (E21). Kết quả phù hợp với việc decoder mất khả năng tổng quát hóa sang ảnh/class chưa thấy (mất zero-shot), nhưng chưa loại được khả năng decoder nhớ ảnh train. Prompt tuning với cùng loss (E18) không làm sụp số đếm nhưng cũng không cải thiện.
   - Độ bất đồng giữa các template báo được ảnh đáng ngờ (E8), nhưng mù với lỗi mà mọi template cùng mắc; hiệu chỉnh số đếm hậu kỳ thất bại (E9).
   - Mô hình **không phân biệt được class gần nghĩa** (hỏi "strawberries" trên ảnh táo vẫn đếm đủ) và ở ảnh ít vật thì **đếm vật nổi bật bất kể prompt** (E6). Đây là gốc chung của đếm thừa ở FSC-147-S.
   - Gộp đa tỉ lệ bằng median (A8, E13) là cải tiến suy luận tốt nhất trên test (11.67 → 10.94, p = 0.018), nhưng không phải cấu hình val chọn khi so giữa các họ; dịch lưới cửa sổ (A13) không đổi gì. Tái lập CARPK khớp paper (E14).
   - Đánh giá chéo miền trên trái cây (E20) cho thấy đếm thừa ở 120/147 cặp, với MAE 4.47 so với 1.12 của mốc luôn đoán 1 trên tập có GT thấp.
   - Fine-tune decoder (B1, E19) giảm khoảng 29–31% MAE trên FSC-147-S qua hai lượt cùng seed (p < 1e-13), val tệ hơn và FSC-147 test chưa có thay đổi có ý nghĩa (p = 0.92 / 0.52). Cần kiểm tra thêm với nhiều seed.
7. **Thông điệp chính:** T2ICount mạnh nhưng giòn với các thay đổi lúc suy luận (độ phân giải, prompt). Cải tiến không cần train lại là có giới hạn; cải tiến thật cần thích nghi lúc train (B1) hoặc cơ chế chống đếm ảo khi ít vật thể, ví dụ huấn luyện thêm với prompt sai → density 0 (gợi ý từ E6).

### 6.3 Thẻ thí nghiệm

#### E0 — Tái lập baseline

- **Mục tiêu:** có baseline do nhóm tự chạy để mọi cải tiến so cùng môi trường; kiểm tra paper có tái lập được không.
- **Thiết lập:** checkpoint `best_model_paper.pth`, SD v1.5, stride 384, fp32, `chunk=4`, seed 42. Kaggle T4, torch 2.11 + cu130, transformers 4.57.6. ~1.02 s/ảnh, VRAM đỉnh 5.5 GB. Toàn bộ 4 tập mất ~49 phút.
- **Vấn đề kỹ thuật đã gặp** (chi tiết ở [mục 3](#3-cách-chạy)):
  - Lần chạy đầu vô tình dùng CPU (`torch+cpu`).
  - transformers 5.x bỏ `CLIPTextTransformer`.
  - 4 import lỗi thời (`rank_zero_only`, `taming`, `clip`, `_expand_mask`).
  - Thư mục `datasets/` của repo bị gói HuggingFace `datasets` che tên.
  - torch ≥ 2.6 mặc định `weights_only=True` khi load checkpoint.
- **Kết quả:** val 13.80 / 58.92; test 11.67 / 97.63; S-v1 4.69 / 8.06; S-v2 5.99 / 10.55 (MAE / RMSE). Lệch số công bố tối đa 0.09 MAE.
- **Phát hiện khi đọc code** (khác paper): code dùng t = 0, paper ghi t = 1; weight decay 5e-5 so với 1e-4; nhãn "MSE" thực chất là RMSE; FSC-147-S có 2 phiên bản.
- **Phân tích lỗi:** mục 4.2. Đây là căn cứ chọn E1–E5.
- **Hình đã có:** `docs/figures/e0_scatter_test.png` (scatter test), `docs/figures/e0_bias_by_gt.png` (bias theo nhóm GT, val/test), `docs/figures/e0_failures.png` (density map 3 lỗi điển hình: markers `1123` đếm thiếu, legos `7171` đếm **chấm trên tấm đế** thay vì khối lego, sheep `7042` ra 0).
- **Hình gợi ý:**
  - Scatter `gt` vs `pred` (log–log) cho test, từ `results/baseline/fsc_test.csv`.
  - Bias theo nhóm GT (0–20, 20–50, …, > 500) cho val và test.
  - Bảng so số công bố, từ `results/baseline/compare_published.csv`.

#### E1 — A1: Cửa sổ trượt chồng lấn

- **Động lực:** 92% ảnh rộng hơn 384 px nên bị cắt thành nhiều cửa sổ. Code gốc dùng stride 384, cửa sổ gần như không chồng nhau (riêng cửa sổ cuối bị dời vào trong). Vật thể ở biên cửa sổ có thể bị đếm sai.
- **Giả thuyết:** stride nhỏ hơn → mỗi điểm được dự đoán nhiều lần rồi lấy trung bình → giảm hiệu ứng biên.
- **Phương pháp:** stride 256 và 192, ghép bằng trung bình (dùng sẵn `extract_patches` / `reassemble_patches` của repo). Mọi ảnh cao 384 nên chỉ chồng theo chiều ngang.
- **Chi phí:** 1.15 s/ảnh (stride 256), 1.22 s/ảnh (stride 192), so với 1.02 của baseline.
- **Kết quả:** val 13.83 (256), 13.76 (192), baseline 13.80. Trên test, phần đóng góp của stride 192 trong cấu hình chọn là −0.006 MAE.
- **Phân tích:** FSC-147-S tệ đi toàn bộ do stride 192, và gần như hết do một ảnh (`6894` phones, GT 1, dự đoán 1.4 → 65.7). Thêm cửa sổ chồng lấn có thể *tạo thêm* đếm ảo thay vì làm mượt.
- **Bài học:** hiệu ứng biên không phải nguồn lỗi đáng kể của T2ICount. Lỗi chính nằm ở ảnh đông và ở text.
- **Hình đã có:** `docs/figures/e1_e5_phones_6894.png`: với prompt "phones", stride 192 làm model đếm **quân cờ vây** trên bàn (density map rải theo quân cờ), không phải điện thoại.
- **Hình gợi ý:** sơ đồ cửa sổ stride 384 / 192 trên một ảnh rộng; density map ảnh `6894` theo hai stride (phải chạy lại để vẽ).

#### E2 — A3: TTA lật ngang

- **Giả thuyết:** trung bình density map của ảnh gốc và ảnh lật ngang giúp giảm phương sai dự đoán.
- **Phương pháp:** `predict(flip=True)`: chạy thêm ảnh lật, lật density map lại rồi lấy trung bình.
- **Chi phí:** 2.19 s/ảnh, gấp 2.1 lần baseline.
- **Kết quả (chỉ val):** 13.68 / 58.33, so với 13.80 / 58.92. Khi ghép với adaptive zoom thì không hơn stride 384 (12.40 so với 12.40). Không được chọn nên không có số test.
- **Bài học:** dự đoán của T2ICount gần như bất biến với phép lật; TTA kiểu này không đáng chi phí gấp đôi.
- **Hình đã có:** `docs/figures/e2_flip_scatter.png` (pred lật so với pred gốc, val; lệch tương đối trung vị 1.1%).

#### E3 — A3: Adaptive zoom

- **Động lực (mục 4.2):** ảnh GT > 500 bị đếm thiếu nặng (bias −267 trên val, −413 trên test). Lúc train, ảnh được rescale ngẫu nhiên ×[1, 2] (density chia cho scale², nên tổng không đổi); lúc test thì không → vật thể nhỏ trong ảnh đông có thể nhỏ hơn mức mô hình quen.
- **Giả thuyết:** phóng to ảnh trước khi đếm giúp ảnh đông. Nhưng phóng to mọi ảnh vừa tốn (×2.7–3.4 thời gian) vừa có thể làm ảnh thưa bị đếm thừa thêm.
- **Phương pháp (đóng góp thiết kế của nhóm):** chạy baseline lấy `pred0` (không dùng GT, hợp lệ khi suy luận). Nếu `pred0 > τ` thì phóng to ảnh ×s (bilinear) và đếm lại; số đếm lấy thẳng là tổng density map trên ảnh phóng to.
- **Thiết kế thí nghiệm tiết kiệm GPU:** zoom chỉ chạy một lần trên 406 ảnh val có `pred0 > 50`. Các ngưỡng τ ∈ {50, 100, 150, 200, 300} được ghép offline từ CSV. Ghép offline cho kết quả giống chạy thật vì suy luận tất định (ô 7 kiểm tra lệch 0.0). Tổng cộng 44 cấu hình (4 cách chạy ảnh thường × 11 lựa chọn zoom) mà chỉ tốn GPU cho 6 lượt chạy.
- **Đối chứng:** 150 ảnh val thưa (`pred0 ≤ 50`) được phóng to toàn bộ: MAE 2.42 → 4.41 (×1.5) và 6.17 (×2); bias +0.05 → +0.81 / +1.89. **Xác nhận phóng to hại ảnh thưa**, đây là lý do phải dùng "adaptive".
- **Kết quả:** val 12.37 / 46.90 (−1.43 MAE, −12 RMSE). Test 11.57 / 94.75 (−0.10 MAE, −2.9 RMSE), p = 0.13, 169 ảnh tốt lên / 153 tệ đi. Toàn bộ mức giảm trên test đến từ zoom.
- **Vì sao val không chuyển sang test:**
  1. Bias của ảnh GT 200–500 ngược chiều: val đếm thiếu (−57), test đếm thừa (+15). Zoom làm tăng số đếm nên giúp val, hại test.
  2. Hiệu quả dao động mạnh theo ảnh. Tốt lên: sheep `7639` 271 → 55 (GT 20), sunglasses `2009` 375 → 249 (GT 198). Tệ đi: apples `2219` 386 → 19 (GT 356), markers `6658` 456 → 801 (GT 361).
  3. Chọn τ trong 44 cấu hình gây overfit val.
- **Thử thêm (E9, A10):** hiệu chỉnh số đếm hậu kỳ khớp trên val (nhân hệ số khi pred > τ, isotonic) cũng thất bại: hệ số tối ưu luôn 1.00, isotonic làm test tệ đi (11.67 → 13.65). Cùng nguyên nhân: bias theo GT chứ không theo pred.
- **Bài học:** độ phân giải đầu vào ảnh hưởng mạnh tới số đếm, nhưng không theo một chiều cố định. Muốn dùng zoom cần một tín hiệu tốt hơn `pred0` để quyết định khi nào phóng to (ví dụ độ tin cậy, kích thước vật thể ước lượng).
- **Hình đã có:** `docs/figures/e3_tau_curve.png` (MAE val theo τ), `docs/figures/e3_control_sparse.png` (đối chứng ảnh thưa), `docs/figures/e3_zoom_examples.png` (density map). Quan sát từ hình: sheep `7639` baseline đếm cả **bụi cây** (271), zoom giảm còn 55; apples `2219` khi zoom ×2 model gần như **ngừng đếm táo** (mỗi quả quá to so với cỡ quen lúc train) và chỉ còn vệt ở dòng chữ watermark.
- **Hình gợi ý:**
  - MAE val theo τ cho zoom ×1.5 / ×2, từ `kaggle_outputs/01_A1_A3/val_candidates.csv`.
  - Bar MAE / bias của tập đối chứng (baseline / ×1.5 / ×2), từ `val_zoom*_control.csv` join `results/baseline/fsc_val.csv`.
  - Ví dụ ảnh tốt lên / tệ đi trên test, từ `final_fsc_test.csv`.

#### E4 — A3: fp16 (autocast) và lỗi NaN

- **Động lực:** tăng tốc suy luận cho demo và cho các thí nghiệm sau.
- **Kết quả đo (300 ảnh val đầu):** 0.41 s/ảnh so với 1.03 (nhanh 2.6×), VRAM đỉnh 7.9 GB. Trên 121 ảnh không lỗi, lệch fp32 tối đa 0.27, MAE gần như trùng. Nhưng **179/300 ảnh ra NaN**, tập trung theo class: seagulls 36/37, flamingos 34/35, birds 49/57; pills 0/3.
- **Chẩn đoán** (chạy local trên RTX 4050, forward hook tìm module đầu tiên ra NaN):
  - Giả thuyết ban đầu (attention của U-Net Stable Diffusion) **bị bác bỏ**.
  - NaN xuất hiện đầu tiên ở `decoder.regressor.self_attn1`, class `Attention` trong `models/decoder.py` của T2ICount.
  - q và k chỉ cỡ 150, nhưng `q @ kᵀ` (tính *trước* khi chia √d, mỗi head 32 chiều) vượt 65504 (giới hạn fp16) → inf → softmax ra NaN. Ảnh pills không lỗi cũng đã đạt 45 800 (70% giới hạn).
- **Bài học kỹ thuật:** trong `torch.autocast`, phép `@` tự ép input về fp16 *kể cả khi tensor đã là fp32*. Muốn tính một đoạn bằng fp32 thì phải tắt autocast cho đoạn đó (`with torch.autocast(..., enabled=False)`), không chỉ gọi `.float()`.
- **Bản vá** (bản vá (e) ở ô 4 notebook 00): tính `q @ kᵀ`, chia √d và softmax bằng fp32 với autocast tắt; phần còn lại giữ fp16.
- **Kiểm chứng** (local, RTX 4050, cùng 300 ảnh val, cùng code notebook):

  | Lượt | NaN | MAE (ảnh hợp lệ) |
  |---|---|---|
  | fp32 gốc | 0 | 17.979 (Kaggle: 17.978) |
  | fp16 không vá | 179 (trùng 100% các ảnh NaN trên Kaggle) | 39.163 |
  | **fp16 có vá** | **0** | **17.977** |
  | fp32 có vá (30 ảnh) | 0 | lệch fp32 gốc **0.0**, baseline giữ nguyên |
  | **fp16 có vá, Kaggle T4** (chạy lại notebook 01) | **0** | **17.979** (fp32: 17.978) |

  fp16 có vá lệch fp32 trung bình 0.016, tối đa 0.36 mỗi ảnh. Trên các ảnh từng NaN, lệch tối đa 0.22.
- **Tốc độ (Kaggle T4, có vá):** trung vị 0.369 s/ảnh so với 1.033 s (fp32), **nhanh 2.8×**; VRAM đỉnh 8.0 GB. Lệch fp32 trung bình 0.017, tối đa 0.29 mỗi ảnh. Các lượt fp32 khác của notebook 01 khớp lần chạy đầu (lệch 0.0 mọi CSV), cấu hình chọn và MAE test 11.57 giữ nguyên. Nguồn: `kaggle_outputs/01_A1_A3/fp16_check.json`.
- **Máy local:** trên RTX 4050 6 GB, fp16 *chậm hơn* fp32 (6.5 s so với 0.57 s mỗi ảnh) vì autocast giữ thêm bản trọng số fp16, VRAM đỉnh 6.6 GB vượt 6 GB nên tràn sang RAM. Đây là giới hạn của máy local, không phải của bản vá. Số 2.6× (bản không vá) và 2.8× (bản có vá) đều đo trên T4 16 GB.
- **Hình đã có:** `docs/figures/e4_seagulls_fp16.png` (seagulls `190`: density map fp32 và fp16 có vá gần như trùng). **Lưu ý:** CSV fp16 *không vá* đã bị ghi đè bởi lần chạy lại có vá, nên không vẽ lại được bảng NaN theo class; dùng số đã ghi ở trên (seagulls 36/37, flamingos 34/35, birds 49/57, pills 0/3).
- **Hình gợi ý:** bảng số ảnh NaN theo class, từ `kaggle_outputs/01_A1_A3/val_fp16.csv`; sơ đồ luồng tính attention đánh dấu điểm tràn số.

#### E5 — A2: Prompt template và prompt ensemble

- **Động lực:** vài ảnh bị bỏ sót hoàn toàn hoặc đếm nhầm vật thể (sheep GT ~195 → 0; legos GT 13 → 809), FSC-147-S bị đếm thừa. Đây là lỗi phía text. Paper dùng thẳng tên class làm prompt.
- **Giả thuyết:** prompt giàu ngữ cảnh hơn, hoặc trung bình nhiều prompt, cho text embedding ổn định hơn.
- **Hiểu cơ chế trước khi thiết kế** (`models/reg_model.py`):
  - CLIP mã hóa cả câu (77 token); U-Net cross-attention dùng toàn bộ.
  - `prompt_attn_mask` chọn các token của *tên class* để lấy trung bình làm `text_feat` cho Decoder.
  - ⇒ Khi dùng template, mask phải dời tới đúng vị trí tên class trong câu. Nhóm viết `make_mask_template` và kiểm tra token(prefix) + token(class) = token(câu).
- **Phương pháp:** 5 template: T0 `{cls}` (baseline), T1 `a photo of {cls}`, T2 `a photo of a number of {cls}`, T3 `{sing}` (số ít, dùng `inflect`), T4 `a photo of {a_sing}`. Ensemble mean / median ghép offline (trung bình density map = trung bình số đếm vì tổng là phép tuyến tính; chạy thật trên 10 ảnh xác nhận lệch 4e-5). 9 ứng viên.
- **Kết quả:** val: T2 tốt nhất, 13.60 (baseline 13.80). Test 11.36 (−0.31, p = 0.09, 628 tốt lên / 562 tệ đi). FSC-147-S **tệ hơn có ý nghĩa**: v1 4.69 → 7.44 (p = 0.008), v2 5.99 → 8.80 (p = 0.004).
- **Phân tích:**
  - "a number of" đẩy mô hình đếm nhiều hơn. FSC-147-S nhóm GT ≤ 10: bias +4.1 → +6.8; phones `6894` GT 1: 1.4 → 165.
  - Số ít hóa hại rõ (val +1.4 / +2.1), do lệch phân phối so với tên class lúc train.
  - Ensemble không hơn template đơn tốt nhất.
  - Dùng T2 có điều kiện theo `pred0` (phân tích sau, không dùng để chọn) chỉ dịch chuyển điểm cân bằng giữa ảnh thưa và ảnh đông.
- **Bài học:** số đếm của T2ICount phụ thuộc mạnh vào cách viết prompt, kể cả khi tên class không đổi. Đây là điểm yếu về độ bền (robustness) đáng nêu, và là động lực cho A4.
- **Hình đã có:** `docs/figures/e5_candidates.png` (MAE val 9 ứng viên), `docs/figures/e5_class_template_heatmap.png` (ΔMAE so với T0 theo class × template), `docs/figures/e1_e5_phones_6894.png` (T2 cũng đếm quân cờ: 164.8).
- **Hình gợi ý:**
  - Bar MAE val của 9 ứng viên, từ `kaggle_outputs/02_A2/val_candidates.csv`.
  - Heatmap MAE theo class × template, từ `val_per_class.csv`.
  - Ví dụ phones `6894` với T0 và T2, từ `final_fsc147s_v1.csv` join baseline.

#### E6 — A4: Độ nhạy với text (prompt sai class)

- **Động lực:** E5 cho thấy đổi cách viết prompt làm ảnh ít vật bị đếm ảo nặng; FSC-147-S bị đếm thừa ở 86–88% ảnh (mục 4.2). Câu hỏi: mô hình có thật sự "nghe" tên class không?
- **Thiết kế:** đưa tên class **không có trong ảnh**; hiểu đúng thì phải đếm ≈ 0. Ba cách chọn class sai: near / far (gần / xa nhất theo cosine của `text_feat`, tức embedding text *của chính model*), random. Thêm T2 × random để nối E5. Chạy trên FSC-147 test (1190) và FSC-147-S v1 (196). Đây là phân tích, không chọn cấu hình nên không dùng val.
- **Chi phí:** 4 lượt × 2 tập ≈ 1.6 giờ T4.
- **Sự cố và cách xử lý:** xem `neg_pairs.csv` thì thấy pool S-v1 có đồng nghĩa / bao hàm (people ↔ folks, rose ↔ flowers, cakes ↔ cupcakes), làm 73/196 ảnh lượt near thực chất là prompt đúng. Lọc bỏ các cặp này khi phân tích (`scripts/a4_clean.py`), không chạy lại. Bài học: chọn class "sai" bằng embedding cần kiểm tra bằng mắt.
- **Kết quả chính:**
  - Test: near đếm như prompt đúng (tỉ lệ trung vị 1.00), far gần như bị loại (0.006), random ở giữa (0.79). Near > far ở 81% ảnh, p = 9e-136.
  - FSC-147-S: prompt sai gần như không giảm số đếm (tỉ lệ 0.84–1.04); near không khác far (p = 0.26).
  - T2 làm đếm ảo nặng hơn T0 ở cả hai tập (p = 3e-15 / 2e-6).
  - S-v1: số đếm sai tương quan với số vật của class FSC-147 gốc (ρ 0.14–0.28), không với GT của S-v1 (≈ 0).
- **Bài học:** text chỉ định hướng ở mức "loại vật thể thô". Khi ảnh có một loại vật chiếm ưu thế, mô hình đếm nó bất kể prompt nói gì, trừ khi prompt rất xa nghĩa. Đây là nguyên nhân chung của đếm thừa ở FSC-147-S, của phones `6894` (đếm quân cờ) và của legos `7171` (đếm chấm trên tấm đế). Hướng sửa cần train: thêm mẫu âm (prompt sai → density 0) khi huấn luyện.
- **Mở rộng A9 (khoảng cách ngữ nghĩa):** trên test, tỉ lệ trung vị pred_sai/pred_đúng chuyển từ ≈ 0 sang ≈ 1 trong khoảng cosine 0.15–0.25; vượt 0.5 tại **cosine ≈ 0.19** (CI 95% 0.18–0.22, chỉ dùng random: 0.18). Trên S-v1 không có ngưỡng: tỉ lệ ≈ 1 ở mọi mức cosine. ⇒ Có một "bán kính ngữ nghĩa" khá hẹp: class nào có embedding gần hơn mức đó đều bị đếm như class đúng.
- **Hình đã có:** `docs/figures/e6_ratio_vs_sim.png` (A9: tỉ lệ theo cosine, test và S-v1), `docs/figures/e6_neg_types.png` (tỉ lệ trung vị theo loại class sai, test và S-v1), `docs/figures/e6_wrong_prompt.png` (density map: táo `6281` với apples / strawberries / stamps; ảnh `81` với people / eggs: model đếm cà chua).

#### E7 — A14: Gate density bằng tín hiệu nội tại của model

- **Động lực:** E6 cho thấy decoder đếm vật nổi bật bất kể prompt. Nhưng model còn hai bản đồ mà code đánh giá bỏ qua: `sim` (cosine text–ảnh trong decoder) và `attn` (cross-attention của token class trong UNet). Nếu chúng "nghe" prompt tốt hơn density thì dùng làm gate sẽ cắt phần đếm ảo, với chi phí bằng baseline.
- **Pilot trước khi tốn GPU** (local, 293 ảnh, prompt đúng vs sai): `sim_max` phân biệt prompt đúng/sai tốt hơn số đếm (AUROC 0.94 so với 0.86 trên val; 0.71 so với 0.48 trên S-v1). Gate pixel theo sim hại val; theo attn ≈ 0.2 hơi lợi → đủ điều kiện chạy đầy đủ.
- **Thiết kế:** thêm `predict_maps` (ghép sim/attn qua cửa sổ trượt như density, kiểm tra khớp baseline 0.0). Một lượt mỗi ảnh trên val, test, S-v1, S-v2, lưu số đếm của 69 ứng viên; chọn theo MAE val; đọc đúng cột đó trên test/S. Chi phí 1 giờ T4.
- **Kết quả:** chọn `attn > 0.15`. Test 11.67 → 11.62 (p = 1.1e-9, 484 tốt lên / 339 tệ đi); S-v1 4.69 → 4.53 (77 / 7); S-v2 5.99 → 5.71 (97 / 5); RMSE test hơi tăng (97.63 → 97.72).
- **Phân tích:**
  - Mức cải thiện nhỏ: gate chỉ cắt density nền (trung vị 0.005% số đếm). Nhân đều ×0.992 (chọn trên val) cho test 11.51, tốt hơn gate; gate chỉ hơn trên FSC-147-S.
  - Không sửa lỗi E6: legos `7171` 809 → 802. Attention được min-max theo cửa sổ, nên vật chiếm ưu thế luôn có attention cao.
  - θ lớn (0.4) giảm MAE FSC-147-S 37–42% nhưng tăng val/test 51–64%: lại là đánh đổi ảnh ít vật – ảnh đông như E3, E5.
- **Bài học:** tín hiệu nội tại có phân biệt được prompt ở mức ảnh, nhưng dùng làm gate pixel thì chỉ cắt được nền. Muốn chặn đếm vật nổi bật cần (1) một tập chọn có ca lệch class, hoặc (2) huấn luyện với mẫu âm.
- **Hình đã có:** `docs/figures/e7_theta_curve.png` (ΔMAE % theo θ cho 4 tập).

#### E8 — A6: Độ bất đồng giữa các template làm điểm bất định

- **Động lực:** E5 cho thấy cùng một ảnh, các template cho số đếm rất khác nhau, nhất là ở ảnh model đếm nhầm vật. Câu hỏi: độ bất đồng này có dùng để *báo* ảnh đáng ngờ không (khi không có GT)?
- **Phương pháp:** u = độ lệch số đếm giữa các template trên thang log1p (chuẩn hóa theo cỡ số đếm). Val: std qua T0–T4; test: |T0 − T2| (chỉ 2 template có sẵn). Đường risk–coverage (giữ x% ảnh có u nhỏ nhất) và AURC, so với ngẫu nhiên, oracle và "bỏ ảnh pred0 lớn trước". Không tốn GPU, dùng CSV của E5.
- **Kết quả:** lỗi tương đối: AURC 0.067 (val) / 0.075 (test), so với 0.161 / 0.115 của "pred0 lớn" và ≈ 0.20 của ngẫu nhiên. Bỏ 20% ảnh bất định nhất: lỗi tương đối test 0.198 → 0.091. Với MAE tuyệt đối thì "bỏ ảnh đông trước" thắng (3.88 so với 7.68).
- **Điểm mù:** markers `1123` (GT 3701, cả T0 và T2 ra ~525): lỗi hệ thống mà mọi template cùng mắc không làm tăng độ bất đồng.
- **Bài học:** độ nhạy với prompt (điểm yếu ở E5) có thể dùng ngược lại làm tín hiệu tin cậy, rẻ (thêm 1 lượt suy luận) và không cần GT. Đây là phân tích, không phải cải tiến MAE.
- **Hình đã có:** `docs/figures/e5_risk_coverage.png` (3 panel: val lỗi tương đối T0–T4, test MAE, test lỗi tương đối T0–T2).

#### E10 — A11: Timestep t = 1 như paper

- **Động lực:** paper ghi trích đặc trưng UNet ở t = 1, code dùng t = 0, không nhiễu. Cần biết khác biệt này có ảnh hưởng không.
- **Phương pháp:** thay `extract_feat` bằng bản dùng t tùy ý; (a) chỉ đổi timestep embedding, (b) thêm nhiễu q_sample đúng lịch SD v1.5 (ᾱ₁ = 0.9983, generator riêng nên vẫn tất định). Kiểm tra t = 0 qua code mới khớp baseline. Toàn bộ val + test.
- **Kết quả:** test 11.67 → 11.82 (p = 2e-6), có nhiễu 11.84 (p = 5e-4); val gần như không đổi (13.81, 13.82). Trung vị |Δpred| chỉ 0.06–0.10, lệch dồn vào vài ảnh đông (max 56).
- **Bài học:** checkpoint được train theo code (t = 0), nên làm đúng như paper lại hơi tệ hơn. Khi tái lập, code là nguồn sự thật, nhưng điểm khác paper phải được kiểm chứng và ghi lại.

#### E11 — A12: Độ bền với nhiễu ảnh

- **Động lực:** kiểm tra thông điệp "mô hình giòn" (6.2) với các biến đổi ảnh thường gặp, ngoài độ phân giải và prompt.
- **Phương pháp:** 300 ảnh test (seed 42), 6 loại nhiễu: blur σ=2, JPEG q=15, tối ×0.6, sáng ×1.4, thu nhỏ ½ rồi phóng lại, nhiễu Gaussian σ=15/255. Wilcoxon cặp với ảnh sạch.
- **Kết quả:** MAE sạch 7.33. Blur 17.31 (bias −14.6, 33% ảnh lệch > 20%); nhiễu Gaussian 9.74 (bias +6.3); các loại còn lại 7.4–7.9, không có ý nghĩa (p ≥ 0.25).
- **Phân tích:** blur gây đếm thiếu tăng theo độ đông (−4% → −20%), vì vật nhỏ nhòe vào nhau; nhiễu gây đếm thừa đều (+2 đến +4%).
- **Bài học:** "giòn" cần nói chính xác: giòn với độ phân giải/zoom (E3), prompt (E5), blur và nhiễu; bền với nén, độ sáng và thu nhỏ vừa phải.

#### E12 — A14b/E7b + A16: Gate mạnh hơn và trừ density prompt chung

- **Động lực:** E7 chỉ cắt được nền vì (1) attention min-max theo cửa sổ, vật chiếm ưu thế luôn ≈ 1; (2) val không có ca lệch class nên chọn ngưỡng nhỏ.
- **Phương pháp:** E7b dùng attention thô hoặc chuẩn hóa toàn ảnh làm gate; tập chọn = val + 400 ảnh **train** hỏi bằng class sai (GT = 0), nên không đụng test/FSC-147-S. A16: Σ max(0, den − α·den_objects) với prompt chung `objects`. Một lượt (class + `objects`) mỗi ảnh, lưu mọi ứng viên, chọn trên tập chọn, đọc test/S một lần.
- **Kết quả:** chọn `img > 0.2`: S-v1 4.69 → 4.37, S-v2 5.99 → 5.39 nhưng test 11.70 (tệ hơn, p = 3e-4). A16 `sub0.25`: S-v1 3.70, S-v2 4.81 nhưng test 14.54, val 16.28. Không cấu hình nào thắng E7 trên cả hai phía.
- **Phân tích:** pilot (100 ảnh val, phần lớn ít vật) hứa hẹn (`raw > 0.03`: val 2.85), nhưng toàn val ra 31.96: ảnh đông có vật nhỏ, attention thô mỗi pixel thấp nên bị cắt (bias nhóm GT > 300: −470 so với −178). Mẫu âm: số đếm prompt sai 22.2 → 19.9 với cấu hình chính.
- **Bài học:** (1) pilot phải phủ cả ảnh đông, không chỉ lấy mẫu ngẫu nhiên nhỏ; (2) tín hiệu suy luận của model không tách được "vật đúng class" với "vật nổi bật", nên gate nào cũng là đánh đổi ảnh ít vật – ảnh đông. Hướng còn lại là train (B2).

#### E13 — A7 / A8 / A13: Zoom có điều kiện, median đa tỉ lệ, dịch lưới cửa sổ

- **Động lực:** E3 cho thấy zoom giúp ảnh đông nhưng hại ảnh thưa và không chuyển được sang test; E1 cho thấy số đếm ít phụ thuộc cửa sổ chồng lấn.
- **Phương pháp:** chỉ suy luận. A7 thêm điều kiện bất đồng prompt T2/T0 vào quyết định zoom; A8 lấy median số đếm ở ×1, ×1.5, ×2 khi pred0 > τ; A13 dịch lưới cửa sổ 96/192/288 px. Chọn τ, δ, cách gộp trên val, test chạy một lần.
- **Kết quả:** A8 (median, τ = 100): test 10.94 (p = 0.018), 97 ảnh tốt hơn / 74 tệ hơn. A7 11.50 (p = 0.028), trùng E3. A13: không đổi (p > 0.7).
- **Phân tích:** median bảo vệ khỏi tỉ lệ làm đếm thừa nhưng vẫn hưởng lợi khi zoom giúp; lợi chủ yếu ở nhóm GT 51–200. Val lại chọn A7 (12.40) hơn A8 (12.54), và Bonferroni cho 3 họ đưa p của A8 lên 0.053.
- **Bài học:** gộp nhiều tỉ lệ ổn định hơn chọn một tỉ lệ theo ngưỡng; nhưng val 1286 ảnh vẫn quá nhỏ để chọn chắc chắn giữa các họ có MAE chênh nhau ~0.1.
- **Hình đã có:** chưa có (CSV đủ để vẽ).

#### E14 — A15: CARPK (đánh giá chéo miền)

- **Động lực:** paper báo CARPK (Bảng 3) nhưng nhóm chưa tái lập; kiểm tra gate E7 có giữ khi sang miền khác hẳn (ảnh drone, 1 class, ~100 xe/ảnh).
- **Phương pháp:** chỉ suy luận, thiết lập như `test.py` nhánh CARPK; áp nguyên cấu hình E7 đã chọn trên val FSC-147, không chọn lại trên CARPK.
- **Kết quả:** baseline 8.62 / 13.48, khớp paper (8.61 / 13.47). E7: 8.02 / 11.85 (p = 0.048), nhưng 277/459 ảnh tệ hơn, 152 tốt hơn.
- **Phân tích:** gate cắt 0.65% số đếm; lợi ích MAE đến từ vài ảnh đếm thừa nhiều. Ngưỡng attention thô cao làm đếm thiếu nặng (xe nhỏ), lặp lại đánh đổi ở E12.
- **Bài học:** tái lập được cả FSC-147 lẫn CARPK; cải tiến suy luận chuyển miền được nhưng hiệu quả nhỏ và không đều giữa các ảnh.
- **Hình đã có:** chưa có (CSV đủ để vẽ đường MAE theo ngưỡng).

#### E15 — B2: Fine-tune decoder với hard negative

- **Động lực:** E6, E7, E12 cho thấy suy luận không tách được class gần nghĩa. Đọc code train gốc: ~25% mẫu train đã là mẫu âm, nhưng class ngẫu nhiên gần như luôn xa nghĩa, và loss (MS-SSIM có mask + TV trên density chuẩn hóa) không ép số đếm của mẫu âm về 0.
- **Phương pháp:** giữ dữ liệu và loss gốc, thêm hard negative (class gần nghĩa, cosine 0.25–0.40) và loss số đếm cho mẫu GT = 0; chỉ train decoder 1500 bước (~40 phút T4). Chọn checkpoint trên val + 200 ảnh val hỏi class gần nghĩa; bước 0 (checkpoint gốc) là một ứng viên.
- **Kết quả:** số đếm khi hỏi class gần nghĩa 37.4 → 1.2 (96.5% ảnh < 1), nhưng val 13.80 → 45.25 (bias −45, đếm thiếu ở mọi nhóm GT). Chọn bước 0, test không chạy.
- **Bài học:** lỗi E6 sửa được bằng train, nhưng loss gốc không giữ độ lớn số đếm ở mẫu dương; thêm ràng buộc một phía làm model co toàn bộ density. Cần loss số đếm cho cả mẫu dương (B2 v2, notebook 12).

#### E16 — B3: Prompt tuning (CoOp)

- **Động lực:** E5 cho thấy cách viết prompt đổi số đếm mạnh; thay viết tay bằng học vector ngữ cảnh, model đóng băng.
- **Phương pháp:** 4 vector embedding trước tên class, khởi tạo "a photo of a", gradient qua CLIP và UNet đóng băng; loss gốc, 800 bước.
- **Kết quả:** train loss không giảm; val 14.43 (bước 0), 15.65 (400), 14.88 (800), đều tệ hơn baseline 13.80. Chọn baseline.
- **Bài học:** loss gốc đo hình dạng density hơn là số đếm, nên không phải tín hiệu tốt để học prompt; muốn thử lại cần loss số đếm tường minh như B2 v2.

#### E17 — B2 v2: B2 + loss số đếm cho mẫu dương

- **Động lực:** B2 đếm thiếu khắp nơi vì loss gốc không phạt sai độ lớn số đếm ở mẫu dương.
- **Phương pháp:** như B2, thêm `|count − GT| / (GT + 1)` cho mẫu dương (`lam_pos` = 1); cùng giao thức chọn.
- **Kết quả:** val 42.34 (bước 750), 39.85 (1500); số đếm class gần nghĩa 1.4–1.5. Bias val chỉ giảm ~10% so với B2. Chọn bước 0, test không chạy.
- **Bài học:** thêm loss số đếm mẫu dương không đủ. Sai số tương đối trên crop train ~9% (ước lượng gián tiếp từ hiệu loss; E21 đo trực tiếp 6.8%) nhưng trên val tổng pred chỉ bằng 38% tổng GT (toàn val 1286 ảnh, `sel_val_step1500.csv` notebook 12). E21 loại được lệch đường train / đánh giá; kết quả phù hợp với lỗi tổng quát hóa sang ảnh/class chưa thấy.

#### E18 — B3 v2: Prompt tuning với loss số đếm

- **Động lực:** B3 không học được vì loss gốc không nhắm số đếm; thêm loss số đếm tường minh như B2 v2.
- **Phương pháp:** như B3 (4 vector ngữ cảnh, model đóng băng, 800 bước), loss gốc + `|count − GT| / (GT + 1)` cho mẫu dương + 0.02·|count| cho mẫu âm.
- **Kết quả:** val 14.43 (bước 0), 17.36 (400), 15.68 (800), đều tệ hơn baseline 13.80. Tệ đi chủ yếu ở ảnh GT > 300; ảnh ít vật tốt hơn nhẹ. Chọn baseline, test không chạy.
- **Bài học:** học prompt không đủ sức sửa số đếm; sai số tương đối làm ảnh đông gần như không có trọng số. Cùng loss nhưng không sụp số đếm; điều này phù hợp với việc lỗi đếm thiếu của B2 v2 nằm ở phía train decoder (E21), nhưng so sánh bị nhiễu vì prompt tuning có ít tham số hơn rất nhiều.

#### E19 — B1 — Fine-tune HSCM + Counter với backbone đóng băng

- **Động lực:** Kiểm tra liệu chỉ cập nhật HSCM + Counter có giảm sai số trên ảnh ít vật thể của FSC-147-S.
- **Phương pháp:** Cache fp32 đầu vào Decoder từ backbone đóng băng, dùng 512 crop FSC-147 train. Chọn RRC và epoch trên 256 ảnh validation sau khi loại ảnh trùng với FSC-147-S khỏi nguồn train, mosaic và tập chọn.
- **Kết quả:** Lượt chính có CSV chọn RRC = 0.01, epoch 1. FSC-147-S v1/v2 đạt MAE 3.35 / 4.28 (Wilcoxon p = 1.07e-14 / 5.82e-20), test 11.30 (p = 0.924). B1 có xu hướng đếm ít đi: bias giảm ở mọi nhóm GT trên val/test, và tỷ lệ đếm thiếu trên S-v1 tăng từ 13.8% lên 27.0%.
- **Phân tích:** Val ngoài tập chọn có MAE 13.92 → 14.69. Hai lượt cùng seed 42 (lặp / chính) cho MAE S-v1 3.24 / 3.35, S-v2 4.12 / 4.28 và test 11.33 / 11.30 (p = 0.52 / 0.92). Cả hai lượt giảm MAE trên FSC-147-S.
- **Bài học:** Xem cả bias và phân bố lỗi theo GT để đánh giá phần cải thiện trên ảnh ít vật. Cần thêm seed để kiểm tra độ ổn định của kết quả.
- **Hình đã có:** chưa có; số tổng kết ở bảng mục 4.3.
- **Hạn chế:** 512 ảnh train, một crop cố định mỗi ảnh, 256 ảnh chọn checkpoint. Hai lượt dùng cùng seed nhưng train trên GPU không tái lập chính xác và cấu hình được chọn đổi từ RRC = 0.00 sang 0.01 giữa hai lượt. CSV từng ảnh hiện có cho lượt RRC = 0.01.

#### E20 — A5: Đánh giá chéo miền trên tập trái cây

- **Động lực:** đo khả năng đếm theo tên lớp khi chuyển sang ảnh trái cây có nhãn từ một dataset khác.
- **Phương pháp:** dùng checkpoint baseline, seed 42, fp32; trên split val, mỗi cặp ảnh–lớp có GT ≥ 1 dùng một prompt tên lớp và GT bằng số bbox.
- **Kết quả:** 147 cặp trên 134 ảnh. MAE 4.47, RMSE 9.79, bias +4.21; 120/147 cặp bị đếm thừa, mốc luôn đoán 1 đạt MAE 1.12.
- **Phân tích:** dứa có MAE 24.39, chiếm 51.9% tổng sai số tuyệt đối; bỏ dứa còn MAE 2.37. Ca sai nhất là `mixed_14.jpg` với prompt `bananas`, GT 1, dự đoán 45.56, phù hợp với quan sát từ E6.
- **Bài học:** GT trung vị 1 giúp mốc hằng số rất mạnh trên split này. Phạm vi kết luận giới hạn ở các cặp lớp có mặt trong ảnh; năm lớp đã xuất hiện trong một split của FSC-147.
- **Hình đã có:** `a5_examples.png`, minh họa các cặp sai nhiều nhất và một cặp dự đoán gần đúng, kèm bbox lớp mục tiêu.

#### E21 — Kiểm tra B2 v2: vì sao fit số đếm trên train mà đếm thiếu trên val

- **Động lực:** E17 fit số đếm trên crop train nhưng đếm thiếu trên val. Ba khả năng: lệch đường train / đánh giá, lệch tỉ lệ ảnh, hoặc lỗi tổng quát hóa sang ảnh/class chưa thấy.
- **Phương pháp:** so decoder gốc và decoder E17 bước 1500 trên 80 crop train (forward như lúc train), 60 ảnh train và 60 ảnh val (cửa sổ trượt như lúc đánh giá), và ảnh train phóng to ×2. Kiểm tra pipeline bằng decoder gốc trên val (khớp baseline, lệch 5·10⁻⁵).
- **Kết quả:** tổng pred / tổng GT của decoder E17: crop train 0.99, ảnh train 1.00, ảnh train ×2 0.95, 60 ảnh val **0.38** (toàn val 0.384, `sel_val_step1500.csv` notebook 12). Chế độ train và eval của decoder cho kết quả y hệt (decoder chỉ dùng LayerNorm).
- **Bài học:** không phải lệch đường train / đánh giá. Kết quả phù hợp với lỗi tổng quát hóa sang ảnh/class chưa thấy (ví dụ fine-tune trên class đã thấy với nhiều mẫu âm làm decoder dè dặt với class chưa thấy), nhưng cũng phù hợp với giả thuyết decoder nhớ ảnh train: ảnh train và ảnh val khác nhau ở cả ảnh lẫn class. Muốn tách hai khả năng cần thêm phép kiểm tra trên ảnh mới thuộc class đã train. Muốn train decoder mà giữ zero-shot cần chọn checkpoint theo class chưa thấy, giảm tỉ lệ mẫu âm hoặc regularize về decoder gốc.

### 6.4 Giao thức đánh giá chung (dùng cho phần Phương pháp của báo cáo)

- **Chọn trên val, test chạy một lần.** Mọi siêu tham số (stride, scale, τ, template, cách gộp) chọn theo MAE val. Test và FSC-147-S chỉ chạy một lần với cấu hình đã chọn.
- **So với baseline nhóm tự chạy,** cùng môi trường, ở mức từng ảnh.
- **Kiểm định Wilcoxon signed-rank** (kiểm định cặp, phi tham số) trên `abs_err` từng ảnh, kèm số ảnh tốt lên / tệ đi. Chọn Wilcoxon vì sai số lệch rất nặng (vài ảnh đông chi phối MAE/RMSE), nên không giả định phân phối chuẩn.
- **Kiểm tra trước mỗi thí nghiệm:** cấu hình mặc định qua code mới phải khớp baseline trên 30 ảnh (đã đạt lệch 0.0 ở cả notebook 01 và 02).
- **Ghép offline:** vì suy luận tất định (t = 0, không nhiễu, cuDNN deterministic) và số đếm là tổng density map (tuyến tính), nhiều cấu hình được tính từ CSV mà không chạy lại GPU. Mỗi lần dùng đều có kiểm tra khớp với chạy thật.
- **Môi trường:** Kaggle T4 16 GB, seed 42, `chunk=4`. Thời gian ghi trong cột `sec` của CSV và `summary.json`.

### 6.5 Lấy lại dữ liệu khi làm việc trên máy khác

- `results/baseline/` có sẵn trên GitHub.
- Checkpoint `best_model_paper.pth` (bản công bố của tác giả): gắn Kaggle dataset `hipinhththu/t2icount-ckpt` làm Input. Ô 5b của notebook 13, 14 lấy file từ Kaggle Input trước, không có mới tải từ Google Drive (link Drive hay bị chặn do quá lượt tải).
- Output các notebook khác tải bằng Kaggle CLI:
  `kaggle kernels output ductran696/<tên-notebook> -p kaggle_outputs/<NN_mã>`.
  Trên Windows cần đặt `PYTHONUTF8=1` (tránh lỗi encoding làm file log rỗng). Nếu token không nằm ở `~/.kaggle/` thì đặt thêm `KAGGLE_CONFIG_DIR`.
- Sau khi tải: giữ file log và nội dung `results/<mã>/`, xóa bản clone `T2ICount/`, `t2i_eval.py`, `__pycache__`.

### 6.6 Khung báo cáo và slide gợi ý

**Báo cáo:**
1. Giới thiệu: bài toán, động lực, đóng góp.
2. Nghiên cứu liên quan: class-agnostic counting, text-guided counting, diffusion features.
3. Phương pháp T2ICount: tóm tắt kiến trúc (6.2 ý 2).
4. Tái lập: môi trường, vấn đề tương thích, kết quả (E0), khác biệt code – paper.
5. Phân tích lỗi baseline (4.2).
6. Các hướng cải tiến: mỗi hướng một tiểu mục theo thẻ E1–E5 và E19/B1 (động lực → phương pháp → kết quả → phân tích).
7. Phân tích độ nhạy với text (E6 + A9): thiết kế class sai near / random / far, kết quả, ngưỡng cosine ≈ 0.19, lỗi chọn cặp đồng nghĩa và cách xử lý. Độ bất đồng giữa template làm tín hiệu tin cậy (E8). Hiệu chỉnh hậu kỳ thất bại (E9).
8. Giao thức đánh giá (6.4).
9. Thảo luận: thông điệp chính (6.2 ý 7), hạn chế (overfit val, kích thước val nhỏ ở ảnh đông, B1 mới chạy một seed, FSC-147 một class mỗi ảnh).
10. Kết luận và hướng phát triển (đánh giá B1 với nhiều seed, C, cơ chế chống đếm ảo).

**Slide (~12–15 trang):**
1. Tiêu đề.
2. Bài toán.
3. Kiến trúc T2ICount.
4. Tái lập: bảng khớp số.
5. Phân tích lỗi: 4 kiểu lỗi.
6. Tổng quan các thí nghiệm (bảng 4.3 và 4.4).
7. E3 adaptive zoom: ý tưởng + đối chứng ảnh thưa.
8. E3: vì sao val không chuyển sang test.
9. E5 prompt: mask template + bảng kết quả.
10. E5: ví dụ "a number of" gây đếm ảo.
11. E4 fp16: tràn số và bản vá.
12. E6 prompt sai: near / far (`e6_neg_types.png`) + ví dụ táo / cà chua (`e6_wrong_prompt.png`) + ngưỡng cosine (`e6_ratio_vs_sim.png`); E8 risk–coverage (`e5_risk_coverage.png`).
13. Bảng tổng kết test + p-value.
14. Bài học và hướng phát triển.
15. Demo.
