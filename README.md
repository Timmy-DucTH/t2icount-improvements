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

Mỗi thí nghiệm có một thẻ ở 6.3: vì sao làm, làm thế nào, kết quả, bài học. Bảng tổng kết ở mục 4.3 và 4.4. Xong thí nghiệm mới thì thêm thẻ.

### 6.1 Nguyên tắc viết báo cáo / slide

1. Chép số y nguyên từ mục 4 và các thẻ, giữ 2 chữ số thập phân. Không bịa số hay hình; hình lấy từ `docs/figures/`.
2. Báo cáo theo test, không theo val (val chỉ để chọn cấu hình). Mỗi kết quả test kèm Wilcoxon p và số ảnh tốt lên / tệ đi; p ≥ 0.05 thì viết "không có ý nghĩa thống kê", không viết "cải thiện".
3. Luôn ghi rõ FSC-147-S v1 (196 ảnh, bản trong paper) hay v2 (230 ảnh, bản README repo).
4. Kết quả âm tính vẫn là kết quả: giả thuyết → thiết kế → kết quả → vì sao không như kỳ vọng → bài học.
5. Giữ tiếng Anh cho thuật ngữ kỹ thuật (density map, prompt, stride, TTA, autocast…), giải thích tiếng Việt lần đầu xuất hiện.

### 6.2 Mạch câu chuyện của đồ án

1. **Bài toán:** đếm vật thể zero-shot theo text. Cho ảnh và tên class, mô hình xuất density map; tổng density map là số lượng.
2. **Mô hình T2ICount (CVPR 2025):** Stable Diffusion v1.5 làm backbone trích đặc trưng (một bước denoise ở t = 0), HSCM gộp đặc trưng nhiều tầng, Decoder có attention ảnh–text, Regressor xuất density map. Ảnh lớn được cắt thành cửa sổ 384×384.
3. **Tái lập (E0):** checkpoint chính thức trên Kaggle T4 khớp số công bố (lệch ≤ 0.09 MAE) sau khi vá tương thích thư viện (mục 3).
4. **Phân tích lỗi (mục 4.2):** ảnh rất đông bị đếm thiếu; vài ảnh bỏ sót / đếm nhầm vật thể; ảnh ít vật bị đếm thừa.
5. **Can thiệp lúc suy luận:** zoom, stride, TTA, prompt, gate bằng attention, fp16. Chỉ zoom đa tỉ lệ (A8) và gate attention (E7) có ý nghĩa thống kê trên test, và mức giảm nhỏ. Phân tích prompt sai (E6) cho thấy mô hình không phân biệt class gần nghĩa và ở ảnh ít vật thì đếm vật nổi bật bất kể prompt.
6. **Can thiệp có train:** fine-tune decoder với hard negative (B2, B2 v2) sửa được lỗi class gần nghĩa nhưng đếm thiếu nặng trên ảnh/class chưa thấy; prompt tuning (B3, B3 v2) không cải thiện; fine-tune HSCM + Counter (B1) giảm ~29% MAE trên FSC-147-S nhưng test không có ý nghĩa.
7. **Thông điệp chính:** T2ICount mạnh nhưng giòn với thay đổi lúc suy luận (độ phân giải, prompt, blur, nhiễu). Cải tiến không cần train lại có giới hạn; cải tiến thật cần thích nghi lúc train, kèm cơ chế chống đếm ảo khi ít vật mà không làm mất zero-shot.

### 6.3 Thẻ thí nghiệm

#### E0 — Tái lập baseline

- **Thiết lập:** `best_model_paper.pth`, SD v1.5, stride 384, fp32, `chunk=4`, seed 42; Kaggle T4, torch 2.11, transformers 4.57.6. ~1.02 s/ảnh, VRAM đỉnh 5.5 GB.
- **Kết quả (MAE / RMSE):** val 13.80 / 58.92; test 11.67 / 97.63; S-v1 4.69 / 8.06; S-v2 5.99 / 10.55. Lệch số công bố tối đa 0.09 MAE.
- **Khác paper (đọc code):** code dùng t = 0, paper ghi t = 1; weight decay 5e-5 so với 1e-4; nhãn "MSE" thực chất là RMSE; FSC-147-S có 2 phiên bản.
- **Hình:** `e0_scatter_test.png`, `e0_bias_by_gt.png`, `e0_failures.png` (markers `1123` đếm thiếu, legos `7171` đếm chấm trên tấm đế, sheep `7042` ra 0).

#### E1 — A1: Cửa sổ trượt chồng lấn

- **Giả thuyết:** 92% ảnh rộng hơn 384 px; stride nhỏ hơn rồi lấy trung bình giảm lỗi ở biên cửa sổ.
- **Kết quả:** val 13.83 (stride 256), 13.76 (192); đóng góp trên test −0.006 MAE, tốn 1.2×. FSC-147-S tệ đi gần như do một ảnh (`6894` phones, GT 1: 1.4 → 65.7).
- **Bài học:** hiệu ứng biên không phải nguồn lỗi đáng kể; cửa sổ chồng lấn còn có thể tạo thêm đếm ảo.
- **Hình:** `e1_e5_phones_6894.png` (stride 192 làm model đếm quân cờ vây).

#### E2 — A3: TTA lật ngang

- **Kết quả (chỉ val):** 13.68 so với 13.80, tốn 2.1×. Không được chọn, không có số test.
- **Bài học:** dự đoán gần như bất biến với phép lật.
- **Hình:** `e2_flip_scatter.png`.

#### E3 — A3: Adaptive zoom

- **Động lực:** ảnh GT > 500 bị đếm thiếu nặng (bias −267 val, −413 test); lúc train có rescale ×[1, 2], lúc test thì không.
- **Phương pháp:** chạy baseline lấy `pred0`; nếu `pred0 > τ` thì phóng to ×s và đếm lại. 44 cấu hình ghép offline từ CSV (suy luận tất định).
- **Đối chứng:** phóng to 150 ảnh val thưa làm MAE 2.42 → 4.41 (×1.5) / 6.17 (×2), nên phải dùng "adaptive".
- **Kết quả:** val 12.37 (−1.43); test 11.57 (p = 0.13, 169 tốt lên / 153 tệ đi).
- **Vì sao không chuyển sang test:** bias ảnh GT 200–500 ngược chiều giữa val (−57) và test (+15); hiệu quả dao động mạnh theo ảnh; chọn τ trong 44 cấu hình overfit val. Hiệu chỉnh hậu kỳ (E9/A10) cũng thất bại vì bias theo GT chứ không theo pred.
- **Hình:** `e3_tau_curve.png`, `e3_control_sparse.png`, `e3_zoom_examples.png` (apples `2219` zoom ×2 thì model ngừng đếm táo).

#### E4 — A3: fp16 (autocast) và lỗi NaN

- **Vấn đề:** fp16 nhanh 2.6× nhưng 179/300 ảnh val ra NaN (seagulls 36/37, flamingos 34/35, birds 49/57).
- **Chẩn đoán:** forward hook cho thấy NaN xuất hiện đầu tiên ở `decoder.regressor.self_attn1`, không phải U-Net. `q @ kᵀ` tính trước khi chia √d vượt 65504 (giới hạn fp16) → inf → softmax ra NaN.
- **Bản vá:** tính `q @ kᵀ`, chia √d và softmax bằng fp32 với autocast tắt (trong autocast, `@` tự ép về fp16 kể cả khi tensor là fp32).
- **Kết quả (Kaggle T4, 300 ảnh val):** 0 NaN; MAE 17.979 so với 17.978 (fp32); nhanh 2.8×; fp32 không đổi (lệch 0.0).
- **Hình:** `e4_seagulls_fp16.png`.

#### E5 — A2: Prompt template và prompt ensemble

- **Phương pháp:** 5 template T0 `{cls}` … T4 `a photo of {a_sing}`; mask `text_feat` dời đúng tới token tên class trong câu. Ensemble mean / median ghép offline.
- **Kết quả:** val chọn T2 `a photo of a number of {cls}` (13.60). Test 11.36 (p = 0.09); FSC-147-S tệ hơn có ý nghĩa: v1 4.69 → 7.44 (p = 0.008), v2 5.99 → 8.80 (p = 0.004).
- **Phân tích:** "a number of" đẩy số đếm lên (phones `6894` GT 1: 1.4 → 165); số ít hóa hại rõ; ensemble không hơn template đơn tốt nhất.
- **Bài học:** số đếm phụ thuộc mạnh vào cách viết prompt, kể cả khi tên class không đổi.
- **Hình:** `e5_candidates.png`, `e5_class_template_heatmap.png`, `e1_e5_phones_6894.png`.

#### E6 — A4 + A9: Độ nhạy với text (prompt sai class)

- **Thiết kế:** hỏi bằng class không có trong ảnh (near / far theo cosine `text_feat`, random) trên test và S-v1; hiểu đúng thì phải đếm ≈ 0. Lọc 73 ảnh S-v1 có cặp đồng nghĩa (people ↔ folks…).
- **Kết quả:** test: tỉ lệ pred_sai / pred_đúng 1.00 (near), 0.79 (random), 0.006 (far); near > far p = 9e-136. S-v1: prompt sai gần như không giảm số đếm (0.84–1.04). A9: tỉ lệ vượt 0.5 tại cosine ≈ 0.19 (CI 95% 0.18–0.22).
- **Bài học:** text chỉ định hướng ở mức "loại vật thể thô"; ảnh có vật chiếm ưu thế thì mô hình đếm nó bất kể prompt. Đây là gốc chung của đếm thừa ở FSC-147-S, và là động lực cho E7, B2.
- **Hình:** `e6_ratio_vs_sim.png`, `e6_neg_types.png`, `e6_wrong_prompt.png` (ảnh `81` hỏi "eggs" → đếm cà chua).

#### E7 — A14: Gate density bằng tín hiệu nội tại của model

- **Ý tưởng:** dùng `sim` (decoder) hoặc `attn` (cross-attention UNet), hai bản đồ có sẵn mà code đánh giá bỏ qua, để cắt density ở vùng không khớp prompt. Pilot: `sim_max` AUROC 0.94 phân biệt prompt đúng/sai trên val.
- **Kết quả:** val chọn `attn > 0.15` trong 69 ứng viên. Test 11.62 (p = 1.1e-9); S-v1 4.53, S-v2 5.71.
- **Phân tích:** gate chỉ cắt density nền (trung vị 0.005% số đếm); nhân đều ×0.992 cho test 11.51. Không sửa lỗi E6 vì attention min-max theo cửa sổ (legos `7171` 809 → 802). θ lớn giúp FSC-147-S tới −37% nhưng hại val/test.
- **Hình:** `e7_theta_curve.png`.

#### E8 — A6: Độ bất đồng giữa template làm điểm bất định

- **Phương pháp:** u = độ lệch log1p số đếm giữa các template; đường risk–coverage.
- **Kết quả:** bỏ 20% ảnh bất định nhất: lỗi tương đối test 0.198 → 0.091; Spearman(u, lỗi) 0.60 val / 0.46 test. Mù với lỗi mọi template cùng mắc (markers `1123`).
- **Hình:** `e5_risk_coverage.png`.

#### E10 — A11: Timestep t = 1 như paper

- **Kết quả:** test 11.82 (p = 2e-6), thêm nhiễu 11.84. **Bài học:** checkpoint train theo code (t = 0) nên giữ t = 0.

#### E11 — A12: Độ bền với nhiễu ảnh

- **Kết quả (300 ảnh test, sạch 7.33):** blur σ = 2 → 17.31 (đếm thiếu, nặng dần theo độ đông); nhiễu Gaussian σ = 15 → 9.74 (đếm thừa); JPEG, sáng/tối, thu nhỏ ½: không đổi có ý nghĩa (p ≥ 0.25).

#### E12 — A14b + A16: Gate mạnh hơn, trừ density prompt chung

- **Phương pháp:** gate attention thô / chuẩn hóa toàn ảnh, chọn trên val + 400 ảnh train hỏi class sai; A16 trừ density của prompt `objects`.
- **Kết quả:** `img > 0.2`: S-v1 4.37, S-v2 5.39 nhưng test 11.70 (tệ hơn). A16: S-v1 3.70 nhưng test 14.54.
- **Bài học:** gate suy luận nào cũng là đánh đổi ảnh ít vật – ảnh đông; pilot trên ảnh ít vật đã sai hướng, pilot phải phủ cả ảnh đông.

#### E13 — A7 / A8 / A13: Zoom có điều kiện, median đa tỉ lệ, dịch lưới cửa sổ

- **Kết quả:** A8 (median ×1, ×1.5, ×2 khi pred0 > 100): test 10.94 (p = 0.018, 97 / 74). A7: 11.50 (p = 0.028). A13: không đổi (p > 0.7).
- **Phân tích:** median giữ lợi khi zoom giúp và tránh đếm thừa khi zoom hại; lợi chủ yếu ở GT 51–200. Val chọn A7 (12.40) hơn A8 (12.54); Bonferroni 3 họ đưa p của A8 lên 0.053.

#### E14 — A15: CARPK

- **Kết quả:** baseline 8.62 / 13.48, khớp paper 8.61 / 13.47. Gate E7: 8.02 (p = 0.048) nhưng 277/459 ảnh tệ hơn.

#### E15 — B2: Fine-tune decoder với hard negative

- **Động lực:** suy luận không tách được class gần nghĩa; mẫu âm gốc là class ngẫu nhiên và loss không ép số đếm mẫu âm về 0.
- **Phương pháp:** thêm hard negative (cosine 0.25–0.40) + loss số đếm cho mẫu GT = 0; chỉ train decoder 1500 bước.
- **Kết quả:** số đếm class gần nghĩa 37.4 → 1.2, nhưng val 13.80 → 45.25 (đếm thiếu mọi nhóm GT). Chọn checkpoint gốc, test không chạy.
- **Bài học:** loss gốc không giữ độ lớn số đếm ở mẫu dương.

#### E16 — B3: Prompt tuning (CoOp)

- **Kết quả:** 4 vector ngữ cảnh, model đóng băng; train loss không giảm, val 14.43–15.65. **Bài học:** loss gốc đo hình dạng density, không đo số đếm.

#### E17 — B2 v2: thêm loss số đếm cho mẫu dương

- **Kết quả:** val 39.85; tổng pred / tổng GT trên val 0.38. Chọn checkpoint gốc, test không chạy.

#### E18 — B3 v2: Prompt tuning với loss số đếm

- **Kết quả:** val 14.43 / 17.36 / 15.68 (bước 0 / 400 / 800); không sụp số đếm như B2 v2, tệ đi ở ảnh GT > 300.

#### E19 — B1: Fine-tune HSCM + Counter, backbone đóng băng

- **Phương pháp:** cache đầu vào Decoder từ backbone đóng băng, 512 crop train, 3 epoch; chọn RRC và epoch trên 256 ảnh val (đã loại ảnh trùng FSC-147-S).
- **Kết quả:** S-v1 3.35 (p = 1.07e-14), S-v2 4.28 (p = 5.82e-20); test 11.30 (p = 0.924); val 14.33. Lượt lặp cùng seed: S-v1 3.24, test 11.33.
- **Phân tích:** B1 làm số đếm nhỏ đi: bias giảm ở mọi nhóm GT, tỉ lệ đếm thiếu trên S-v1 13.8% → 27.0%. Mới chạy seed 42.

#### E20 — A5: Chéo miền trên tập trái cây

- **Kết quả:** 147 cặp ảnh–lớp trên 134 ảnh; MAE 4.47, RMSE 9.79, bias +4.21; đếm thừa 120/147 cặp; luôn đoán 1 cho MAE 1.12. Dứa chiếm 51.9% tổng sai số.
- **Hình:** `a5_examples.png`.

#### E21 — Kiểm tra B2 v2: vì sao fit số đếm trên train mà đếm thiếu trên val

- **Phương pháp:** so decoder gốc và B2 v2 trên crop train, ảnh train, ảnh val và ảnh train ×2.
- **Kết quả:** tổng pred / tổng GT của B2 v2: ảnh train 1.00, 60 ảnh val 0.38.
- **Bài học:** không phải lệch đường train / đánh giá; phù hợp với mất tổng quát hóa sang ảnh/class chưa thấy, chưa loại được khả năng nhớ ảnh train.

### 6.4 Giao thức đánh giá chung

- Chọn mọi siêu tham số theo MAE val; test và FSC-147-S chạy một lần với cấu hình đã chọn.
- So với baseline nhóm tự chạy, cùng môi trường, ở mức từng ảnh, bằng Wilcoxon signed-rank trên `abs_err` (sai số lệch rất nặng nên không giả định phân phối chuẩn).
- Trước mỗi thí nghiệm, cấu hình mặc định qua code mới phải khớp baseline trên 30 ảnh (lệch 0.0).
- Suy luận tất định và số đếm tuyến tính theo density map, nên nhiều cấu hình được ghép offline từ CSV, có kiểm tra khớp với chạy thật.
- Kaggle T4 16 GB, seed 42, `chunk=4`.

### 6.5 Lấy lại dữ liệu

- `results/` có trên GitHub. Checkpoint `best_model_paper.pth`: Kaggle dataset `hipinhththu/t2icount-ckpt`.
- Output các notebook (local, không commit): `kaggle kernels output ductran696/<tên-notebook> -p kaggle_outputs/<NN_mã>` (Windows cần `PYTHONUTF8=1`).
