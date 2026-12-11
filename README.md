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

Nhóm A chỉ đổi cách suy luận/đánh giá, nhóm B fine-tune nhẹ (25–40 phút T4), checkpoint gốc giữ nguyên.

| Nhóm | Mã | Hướng |
|---|---|---|
| Suy luận | A1, A13 | Cửa sổ trượt chồng nhau (stride 192/256); dịch lưới cửa sổ |
| | A3, A7, A8 | TTA lật ảnh, zoom (adaptive / có điều kiện / median đa tỉ lệ), chạy fp16 |
| | A2 | Template prompt, prompt ensemble |
| | A14, A16 | Gate density bằng sim map / cross-attention của chính model; trừ density prompt chung |
| | A11 | Timestep t = 1 như paper (code dùng t = 0) |
| Đánh giá | A4, A9 | Prompt cho class không có trong ảnh (kỳ vọng đếm ≈ 0), theo độ gần nghĩa |
| | A5, A12, A15 | Tập trái cây (chéo miền), nhiễu ảnh, CARPK |
| Hậu kỳ (CSV) | A6, A10 | Độ bất đồng giữa template làm điểm bất định; hiệu chỉnh số đếm trên val |
| Fine-tune | B1 | HSCM + Counter, backbone đóng băng |
| | B2, B2 v2 | Decoder với hard negative (class gần nghĩa, GT = 0); v2 thêm loss số đếm cho mẫu dương |
| | B3, B3 v2 | Prompt tuning (CoOp); v2 thêm loss số đếm |
| Hướng phát triển | B4, C | Thêm exemplar (few-shot); thay backbone SD 2.1/SDXL và train lại |

So sánh công bằng: xem 6.4. Ghi rõ FSC-147-S **v1 (196 ảnh, bản paper)** hay **v2 (230 ảnh)**; A5 gọi là "chéo miền", không gọi zero-shot vì FSC-147 có thể đã chứa class trái cây.

---

## 3. Cách chạy

- **Kaggle (mọi thí nghiệm):** GPU T4 16 GB, bật Internet. Notebook `00_setup_reproduce_baseline.ipynb` clone repo gốc, vá tương thích, tải Stable Diffusion v1.5, checkpoint T2ICount (`best_model_paper.pth`) và FSC-147, rồi chạy baseline. Các notebook sau dùng chung module suy luận `scripts/t2i_eval.py` (notebook fine-tune dùng thêm `scripts/t2i_finetune.py`); ảnh và checkpoint lấy từ Kaggle dataset gắn ở Input (xem 6.5).
- **Local (hình, demo):** RTX 4050 6 GB; `scripts/d1_*.py` vẽ hình, `demo/app.py` chạy demo Gradio.

---

## 4. Kết quả

### 4.1 Baseline tái lập

Checkpoint chính thức, stride 384, fp32, prompt = tên class, seed 42, Kaggle T4 (torch 2.11, transformers 4.57). Kết quả: `results/baseline/`.

| Tập | MAE / RMSE công bố | MAE / RMSE nhóm chạy |
|---|---|---|
| FSC-147 val | 13.78 / 58.78 | 13.80 / 58.92 |
| FSC-147 test | 11.76 / 97.86 | 11.67 / 97.63 |
| FSC-147-S v1 (196 ảnh) | 4.69 / 8.06 | 4.69 / 8.06 |
| FSC-147-S v2 (230 ảnh) | 5.99 / 10.55 | 5.99 / 10.55 |
| CARPK | 8.61 / 13.47 | 8.62 / 13.48 |

Lệch nhỏ ở val/test nhiều khả năng do khác phiên bản thư viện (paper: torch 1.11, transformers 4.19.2).

### 4.2 Phân tích lỗi baseline

- **Lỗi dồn vào vài ảnh rất đông:** 5 ảnh test chiếm 33% tổng sai số; bỏ chúng thì MAE 7.82. Ảnh GT > 500 bị đếm thiếu có hệ thống (bias −413 trên test).
- **Ảnh ít vật bị đếm thừa:** 86–88% ảnh FSC-147-S có pred > GT (bias +4.2 / +5.7), ví dụ lighters GT 1 → 62.
- **Bỏ sót hoặc đếm nhầm vật:** sheep GT ~195 → 0; legos GT 13 → 809.

### 4.3 Các phương án chính

Chọn cấu hình trên val, test chạy một lần; p là Wilcoxon từng ảnh so với baseline. Chi tiết ở thẻ 6.3.

| # | Phương án | Kết quả | Kết luận |
|---|---|---|---|
| PA1 | Zoom đa tỉ lệ, median số đếm ×1/×1.5/×2 khi pred0 > 100 (A8, E13) | Test 11.67 → **10.94** (p = 0.018); FSC-147-S gần như không đổi | Hiệu quả. Tốt nhất trên test; Bonferroni 3 họ zoom đưa p lên 0.053 |
| PA2 | Gate density bằng cross-attention `attn > 0.15` (A14, E7) | Test 11.62; S-v1 4.53, S-v2 5.71; CARPK 8.02 (đều p < 0.05) | Một phần. Có ý nghĩa nhưng nhỏ: chỉ cắt density nền |
| PA3 | Fine-tune decoder với hard negative (B2, E15) | Class gần nghĩa 37.4 → 1.2; val 13.80 → 40.99 | Không hiệu quả. Đếm thiếu khắp nơi; val chọn checkpoint gốc |
| PA4 | B2 + loss số đếm cho mẫu dương (B2 v2, E17, E21) | Val 39.85; pred/GT 1.00 trên train, 0.38 trên val | Không hiệu quả. Không tổng quát sang ảnh/class chưa thấy |
| PA5 | fp16 + vá tràn số attention decoder (A3, E4) | NaN 179 → 0 ảnh; MAE không đổi; nhanh 2.8× | Hiệu quả. Tăng tốc miễn phí |
| PA6 | Fine-tune HSCM + Counter, backbone đóng băng (B1, E19) | S-v1 4.69 → **3.35**, S-v2 5.99 → 4.28 (p < 1e-13); test 11.30 (p = 0.92); val 14.33 | Một phần. Tốt nhất trên ảnh ít vật; mới 1 seed |

### 4.4 Các hướng phụ

| Mã (thẻ) | Hướng | Kết quả chính | Kết luận |
|---|---|---|---|
| A1 (E1) | Cửa sổ chồng lấn stride 192/256 | Val 13.76; test gần như không đổi | Không hiệu quả |
| A3 (E2) | TTA lật ngang | Val 13.68 | Không hiệu quả. Lợi rất nhỏ, tốn 2× |
| A3 (E3) | Adaptive zoom ×2 khi pred0 > 200 | Val 12.37; test 11.57 (p = 0.13) | Một phần. Không chuyển sang test |
| A7 (E13) | E3 + điều kiện bất đồng prompt | Test 11.50 (p = 0.028) | Một phần. Thua A8 |
| A13 (E13) | Dịch lưới cửa sổ | Không đổi (p > 0.7) | Không hiệu quả |
| A2 (E5) | Prompt template / ensemble | Test 11.36 (p = 0.09); S-v1 7.44 (tệ hơn) | Không hiệu quả. Đánh đổi ảnh thưa – đông |
| A4 (E6) | Prompt sai class | pred sai/đúng: 1.00 (gần nghĩa), 0.006 (xa) | Phân tích. Không phân biệt class gần nghĩa |
| A9 (E6) | Đếm prompt sai theo cosine cặp class | Ngưỡng cosine ≈ 0.195 | Phân tích. Chuyển trạng thái rất hẹp |
| A6 (E8) | Bất đồng template làm điểm bất định | Spearman 0.46 (test); bỏ 20% ảnh: lỗi tương đối 0.198 → 0.091 | Phân tích. Mù với lỗi mọi template cùng mắc |
| A10 (E9) | Hiệu chỉnh số đếm hậu kỳ | Scale tối ưu 1.00; isotonic test 13.65 | Không hiệu quả. Bias theo GT, không theo pred |
| A11 (E10) | Timestep t = 1 như paper | Test 11.82 (p = 2e-6) | Không hiệu quả. Giữ t = 0 |
| A12 (E11) | Độ bền với nhiễu ảnh | Blur σ = 2: 7.33 → 17.31; JPEG, độ sáng: không đổi | Phân tích. Giòn với blur và nhiễu |
| A14b (E12) | Gate attention thô / chuẩn hóa | Test 11.70 (tệ hơn); S-v1 4.37 | Không hiệu quả. Không thắng E7 |
| A16 (E12) | Trừ density prompt `objects` | Test 14.54; S-v1 3.70 | Không hiệu quả. Xóa cả vật thật |
| A15 (E14) | CARPK | 8.62 (paper 8.61) | Khớp paper |
| A5 (E20) | Chéo miền: tập trái cây | MAE 4.47, đếm thừa 120/147 cặp | Phân tích. Đếm thừa ảnh ít vật |
| B3 (E16) | Prompt tuning (CoOp) | Val 14.43–15.65 | Không hiệu quả. Val chọn baseline |
| B3 v2 (E18) | B3 + loss số đếm | Val ≥ 14.43 | Không hiệu quả. Val chọn baseline |

### Những điểm code gốc khác paper

- Paper trích đặc trưng ở timestep t = 1, code dùng t = 0 không nhiễu nên suy luận tất định.
- Weight decay trong README là 5e-5, paper ghi 1e-4.
- Metric in nhãn "MSE" nhưng thực chất là RMSE.

---

## 5. Tài liệu tham khảo

- Qian et al., *T2ICount: Enhancing Cross-modal Understanding for Zero-Shot Counting*, CVPR 2025. Code: https://github.com/cha15yq/T2ICount
- FSC-147 (ảnh và annotation): https://github.com/cvlab-stonybrook/LearningToCountEverything

---

## 6. Lịch sử phương pháp — nguồn để viết báo cáo và slide

Mỗi thí nghiệm có một thẻ ở 6.3: vì sao làm, làm thế nào, kết quả, bài học. Bảng tổng kết ở mục 4.3 và 4.4. Xong thí nghiệm mới thì thêm thẻ.

### 6.1 Nguyên tắc viết báo cáo / slide

1. Chép số từ mục 4 và 6.3 (2 chữ số thập phân), hình từ `docs/figures/`; không bịa số hay hình.
2. Báo cáo theo test kèm Wilcoxon p; p ≥ 0.05 thì viết "không có ý nghĩa thống kê". Ghi rõ FSC-147-S v1 hay v2.
3. Kết quả âm tính vẫn trình bày: giả thuyết → kết quả → vì sao → bài học.

### 6.2 Mạch câu chuyện của đồ án

1. **Bài toán và mô hình:** đếm vật thể zero-shot theo text. T2ICount dùng SD v1.5 (t = 0) trích đặc trưng, HSCM gộp đa tầng, Decoder attention ảnh–text xuất density map; ảnh cắt cửa sổ 384×384.
2. **Tái lập và phân tích lỗi:** khớp số công bố (lệch ≤ 0.09 MAE). Ảnh đông bị đếm thiếu, ảnh ít vật bị đếm thừa, vài ảnh đếm nhầm vật.
3. **Suy luận:** chỉ zoom đa tỉ lệ (PA1) và gate attention (PA2) có ý nghĩa trên test, mức giảm nhỏ; fp16 (PA5) tăng tốc 2.8×. Mô hình không phân biệt class gần nghĩa (E6).
4. **Fine-tune:** B2/B2 v2 sửa lỗi class gần nghĩa nhưng đếm thiếu nặng; B3 không cải thiện; B1 giảm ~29% MAE trên FSC-147-S nhưng test không đổi có ý nghĩa.
5. **Thông điệp:** T2ICount mạnh nhưng giòn với thay đổi lúc suy luận; cải tiến không train lại có giới hạn, cải tiến thật cần thích nghi lúc train mà không mất zero-shot.

### 6.3 Thẻ thí nghiệm

Chuỗi phát triển (NB = notebook trong `notebooks/`, mũi tên = thí nghiệm sau xuất phát từ kết quả thí nghiệm trước):

```
Zoom:       E1 stride (NB01) -> E2 flip (NB01) -> E3 adaptive zoom (NB01) -> E13 zoom có điều kiện / median (NB08) = PA1
fp16:       E4 vá NaN fp16 (NB01) = PA5
Prompt:     E5 template (NB02) -> E8 bất định (CSV E5)
Text:       E6 prompt sai class (NB04) -> E7 gate attention (NB05) = PA2 -> E12 gate mạnh, trừ density (NB07) -> E14 CARPK (NB09)
Fine-tune:  E6 -> E15 B2 hard negative (NB10) = PA3 -> E17 B2 v2 (NB12) = PA4 -> E21 chẩn đoán (NB14)
            E5 -> E16 B3 CoOp (NB11) -> E18 B3 v2 (NB13)
            E19 B1 HSCM + Counter (NB15) = PA6
Độc lập:    E0 baseline (NB00); E9 hiệu chỉnh (CSV E0); E10, E11 timestep / nhiễu (NB06); E20 trái cây (NB16)
```

**Zoom (PA1)**
- **E0** baseline: khớp số công bố (lệch ≤ 0.09 MAE). Hình `e0_scatter_test.png`, `e0_bias_by_gt.png`, `e0_failures.png`.
- **E1** cửa sổ chồng lấn: val 13.76, test gần như không đổi; hiệu ứng biên không phải nguồn lỗi. Hình `e1_e5_phones_6894.png`.
- **E2** lật ngang: val 13.68, model gần như bất biến với lật. Hình `e2_flip_scatter.png`.
- **E3** adaptive zoom ×2 khi pred0 > 200 (vì train có rescale ×[1, 2]): val 12.37 nhưng test 11.57 (p = 0.13); zoom ảnh thưa làm hại (MAE 2.42 → 6.17), chọn τ trong 44 cấu hình overfit val. Hình `e3_tau_curve.png`, `e3_control_sparse.png`, `e3_zoom_examples.png`.
- **E13** median số đếm ×1/×1.5/×2 (A8): test 10.94 (p = 0.018); median giữ lợi khi zoom giúp, tránh đếm thừa khi zoom hại. A7 11.50, dịch lưới (A13) không đổi.

**fp16 (PA5)**
- **E4** fp16 ra NaN ở 179/300 ảnh val. NaN sinh ở `decoder.regressor.self_attn1`: `q @ kᵀ` vượt 65504 → inf → softmax NaN. Vá: tính `q @ kᵀ` và softmax bằng fp32 (tắt autocast). Kết quả 0 NaN, MAE không đổi, nhanh 2.8×. Hình `e4_seagulls_fp16.png`.

**Prompt và text (PA2)**
- **E5** template prompt: T2 "a photo of a number of {cls}" test 11.36 (p = 0.09) nhưng S-v1 7.44 (tệ hơn); số đếm phụ thuộc mạnh vào cách viết prompt. Hình `e5_candidates.png`, `e5_class_template_heatmap.png`.
- **E8** độ bất đồng giữa template làm điểm bất định: bỏ 20% ảnh, lỗi tương đối 0.198 → 0.091. Hình `e5_risk_coverage.png`.
- **E6** hỏi class không có trong ảnh: class gần nghĩa vẫn đếm như class đúng (tỉ lệ 1.00), class xa về ≈ 0; ảnh có vật nổi bật thì đếm vật đó bất kể prompt. Đây là động lực cho E7 và B2. Hình `e6_ratio_vs_sim.png`, `e6_neg_types.png`, `e6_wrong_prompt.png`.
- **E7** gate density bằng cross-attention `attn > 0.15`: test 11.62, S-v1 4.53, S-v2 5.71 (p < 1e-8) nhưng chỉ cắt density nền, không chặn vật nổi bật. Hình `e7_theta_curve.png`.
- **E12** gate mạnh hơn / trừ density prompt `objects`: S-v1 giảm tới 3.70 nhưng test tệ đi (tới 14.54); gate nào cũng đánh đổi ảnh ít vật – ảnh đông.
- **E14** CARPK: tái lập 8.62 (paper 8.61); gate E7 8.02 (p = 0.048).

**Fine-tune (PA3, PA4, PA6)**
- **E15** B2, decoder + hard negative: class gần nghĩa 37.4 → 1.2 nhưng val 13.80 → 45.25; loss gốc không giữ độ lớn số đếm ở mẫu dương.
- **E17** B2 v2, thêm loss số đếm cho mẫu dương: val 39.85, vẫn đếm thiếu (pred/GT 0.38).
- **E21** chẩn đoán B2 v2: pred/GT 1.00 trên ảnh train, 0.38 trên val, tức mất tổng quát hóa chứ không phải lỗi pipeline.
- **E16 / E18** B3 prompt tuning (CoOp), có / không loss số đếm: val ≥ 14.43, không hơn baseline.
- **E19** B1, fine-tune HSCM + Counter với backbone đóng băng: S-v1 3.35, S-v2 4.28 (p < 1e-13), test 11.30 (p = 0.92), val 14.33; số đếm bị kéo nhỏ ở mọi nhóm GT. Mới chạy 1 seed.

**Độc lập**
- **E9** hiệu chỉnh hậu kỳ: không cải thiện vì bias theo GT, không theo pred.
- **E10** t = 1 như paper: test 11.82, tệ hơn; giữ t = 0.
- **E11** nhiễu ảnh: blur σ = 2 làm MAE 7.33 → 17.31, nhiễu Gaussian 9.74; JPEG, độ sáng không ảnh hưởng.
- **E20** tập trái cây: MAE 4.47, đếm thừa 120/147 cặp. Hình `a5_examples.png`.

### 6.4 Giao thức đánh giá chung

- Chọn cấu hình theo MAE val; test và FSC-147-S chạy một lần. So với baseline nhóm tự chạy bằng Wilcoxon signed-rank từng ảnh.
- Suy luận tất định nên nhiều cấu hình được ghép offline từ CSV. Kaggle T4, seed 42.

### 6.5 Lấy lại dữ liệu

`results/` có trên GitHub; checkpoint ở Kaggle dataset `hipinhththu/t2icount-ckpt`; output notebook tải bằng `kaggle kernels output ductran696/<tên-notebook> -p kaggle_outputs/<NN_mã>`.
