# T2ICount++ — Cải tiến T2ICount cho bài toán đếm vật thể zero-shot

Đồ án môn **CS331 – Thị giác máy tính nâng cao** (UIT). Hạn nộp: **08/12/2026** (báo cáo, code, slide, demo).

Đề tài: tái lập kết quả của **T2ICount** rồi thử nhiều hướng cải tiến, mỗi hướng được đo so với baseline do nhóm tự chạy lại.

- Paper: Qian et al., *T2ICount: Enhancing Cross-modal Understanding for Zero-Shot Counting*, CVPR 2025
- Code gốc: https://github.com/cha15yq/T2ICount (commit đã dùng: `289d3fb95d435a3d19d2687c02211a40e4477e31`)
- Môi trường chạy: Kaggle, GPU T4 x1, bật Internet

> **Đọc phần [Tiến độ](#2-tiến-độ) trước** để biết dự án đang ở bước nào. Ai làm xong một bước thì cập nhật bảng đó và ghi thêm vào [Nhật ký](#6-nhật-ký-thay-đổi).
>
> **Viết báo cáo / slide:** đọc [mục 8 — Lịch sử phương pháp](#8-lịch-sử-phương-pháp--nguồn-để-viết-báo-cáo-và-slide). Mỗi thí nghiệm mới phải thêm một thẻ vào đó.

---

## 1. Cấu trúc thư mục

Ký hiệu: ✅ đã có · 🕓 dự kiến, chưa tạo

```
T2ICount_project/
├── README.md                          ✅ file này: cấu trúc + tiến độ
├── notebooks/                         ✅ mỗi notebook có ô "Kết quả" ngay dưới tiêu đề
│   ├── 00_setup_reproduce_baseline.ipynb  ✅ cài đặt, tải dữ liệu, tái lập baseline
│   ├── 01_A1_A3_stride_tta.ipynb      ✅ A1 + A3 gộp (dùng chung code)
│   ├── 02_A2_prompt_ensemble.ipynb    ✅
│   ├── 04_A4_text_sensitivity.ipynb   ✅
│   ├── 05_E7_signal_gating.ipynb      ✅ A14/E7: lọc density bằng sim / attention của model (sinh từ scripts/t2i_eval.py)
│   ├── 06_A11_A12_robustness_timestep.ipynb ✅ A12 độ bền với nhiễu ảnh + A11 timestep t = 1
│   ├── 07_E7b_A16_raw_attn_contrast.ipynb ✅ E7b gate attention thô + tập chọn có mẫu âm; A16 trừ density prompt chung
│   ├── 08_A7_A8_A13_zoom_offset.ipynb ✅ A7/A8 zoom trên test + A13 dịch lưới cửa sổ
│   ├── 09_A15_CARPK.ipynb             ✅ A15 CARPK (chéo miền) + gate E7/E7b
│   ├── 10_B2_hard_negative_decoder.ipynb ✅ B2 fine-tune decoder với hard negative
│   ├── 11_B3_prompt_tuning.ipynb      ✅ B3 học vector ngữ cảnh prompt (CoOp)
│   ├── 12_B2v2_count_loss.ipynb       ❌ B2 v2: thêm loss số đếm cho mẫu dương
│   ├── 13_B3v2_prompt_count_loss.ipynb ❌ B3 v2: prompt tuning với loss số đếm
│   ├── 14_diag_B2v2.ipynb             ✅ kiểm tra B2 v2: đếm đúng trên ảnh train, đếm thiếu trên val (ảnh/class chưa thấy)
│   ├── 15_B1_frozen_backbone.ipynb   ✅ B1: fine-tune HSCM + Counter với backbone đóng băng
│   ├── 16_A5_fruit_crossdomain.ipynb ✅ A5: đánh giá chéo miền trên tập trái cây
│   └── 17_demo_kaggle.ipynb           ✅ D4: chạy demo trên Kaggle T4, link public (phiên tương tác)
├── results/
│   ├── baseline/                      ✅ CSV từng ảnh + summary.json + compare_published.csv (commit; notebook 01, 02 tải từ GitHub)
│   ├── 12_B2v2/                       ✅ `sel_val_step1500.csv` (nguồn số pred / GT toàn val 0.38 của B2 v2)
│   ├── 13_B3v2/                       ✅ CSV/JSON output notebook 13 (không có `ctx_step*.pt`)
│   └── 14_diag_B2v2/                  ✅ CSV output notebook 14 (`summary.csv` + CSV từng mẫu)
├── kaggle_outputs/                    ✅ KHÔNG commit (.gitignore): output tải từ Kaggle của các hướng cải tiến
│   ├── 01_A1_A3/                      ✅ output notebook 01 + file log
│   ├── 02_A2/                         ✅ output notebook 02 + file log
│   ├── 04_A4/                         ✅ output notebook 04 + `*_clean.csv`, `a4_q4_orig.csv` (a4_clean.py), `a9_*.csv` (a9_semantic_distance.py)
│   ├── 05_E7/                         ✅ output notebook 05 + file log
│   ├── 06_A11_A12/                    ✅ output notebook 06 + file log
│   ├── 07_E7b_A16/                    ✅ output notebook 07 + file log
│   ├── 10_B2/, 11_B3/                 ✅ output notebook 10, 11 + file log (có file `.pt` trọng số: không commit)
│   ├── 15_B1/                         ✅ CSV, cấu hình và trọng số Decoder từ notebook 15
│   ├── 16_A5/                        ✅ output notebook 16 + file log
│   └── a10_calibration.csv            ✅ từ scripts/a10_calibration.py
├── scripts/                           ✅ code chạy local
│   ├── t2i_eval.py                    ✅ module suy luận (= ô 7 notebook 02 + predict_maps, set_timestep); ô t2i_eval.py của notebook 05/06 sinh từ file này
│   ├── a4_clean.py                    ✅ A4: lọc cặp class đồng nghĩa, tính lại chỉ số + câu hỏi 4
│   ├── a6_prompt_disagreement.py      ✅ A6: độ bất đồng giữa template làm điểm bất định (risk–coverage)
│   ├── a9_semantic_distance.py        ✅ A9: tỉ lệ đếm prompt sai theo cosine của cặp class
│   ├── a10_calibration.py             ✅ A10: hiệu chỉnh số đếm hậu kỳ (scale / isotonic)
│   ├── e7_pilot.py                    ✅ E7 pilot local: sim / attn có phân biệt prompt đúng–sai không
│   ├── e7b_pilot.py                   ✅ E7b pilot local: attention thô / chuẩn hóa toàn ảnh
│   ├── a7_a8_zoom.py                  ✅ A7/A8: chọn quy tắc zoom trên val, đọc test từ CSV notebook 08
│   ├── t2i_finetune.py                ✅ B2/B3: loss gốc, hard negative, vector ngữ cảnh prompt; ô của notebook 10–13 sinh từ file này
│   ├── d1_csv_figures.py              ✅ D1: hình từ CSV (không cần GPU)
│   └── d1_density_maps.py             ✅ D1: density map (GPU local, đối chiếu số đếm với Kaggle)
├── demo/
│   └── app.py                         ✅ D4: demo Gradio (ảnh + class → mỗi phương pháp một ô: density map + số đếm; bảng so sánh bên dưới)
└── docs/
    └── figures/                       ✅ PNG cho báo cáo / slide
```

Quy ước:
- Notebook đặt tên theo mẫu `NN_<mã hướng>_<mô_tả>.ipynb`. Mã hướng lấy từ [mục 3](#3-các-hướng-cải-tiến).
- Trên Kaggle, mỗi notebook ghi kết quả vào `/kaggle/working/results/<mã hướng>/`, gồm **CSV từng ảnh** với các cột `name, prompt, gt, pred, abs_err, ...` và file `summary.json`. Nhờ vậy có thể so sánh từng ảnh với baseline.
- Output Kaggle của các hướng cải tiến (CSV + file log) tải về `kaggle_outputs/<NN_mã hướng>/`, giữ local, **không commit**. Chỉ `results/baseline/` được commit vì các notebook tải baseline từ GitHub. Số liệu cuối cùng ghi vào [mục 5](#5-kết-quả) của README.
- **Không commit** checkpoint, ảnh dataset hay file `.ckpt`/`.pth`. Các file này được tải trực tiếp trên Kaggle (xem [mục 4](#4-cách-chạy)).

---

## 2. Tiến độ

Cập nhật lần cuối: **07/12/2026**

Trạng thái: ⬜ chưa làm · 🔄 đang làm · ✅ xong · ❌ bỏ hoặc thất bại (ghi lý do)

| # | Bước | Trạng thái | Ghi chú |
|---|---|---|---|
| 0.1 | Đọc paper, kiểm tra repo có checkpoint không | ✅ | Có checkpoint chính thức trên Google Drive |
| 0.2 | Notebook cài đặt và tải dữ liệu | ✅ | Đã tải đủ SD v1.5, checkpoint T2ICount, ảnh FSC-147 (6.146 ảnh) và annotation |
| 0.3 | Sửa lỗi tương thích thư viện | ✅ | 4 bản vá import + `transformers<5` (4.57.6) + load `datasets/dataset.py` theo đường dẫn (trùng tên gói HF `datasets`) |
| 0.4 | Load model và chạy thử 1 ảnh | ✅ | `missing=0`, `unexpected=1` (buffer `position_ids`, vô hại). VRAM đỉnh 5.5 GB, ~1 s/ảnh |
| 0.5 | **Tái lập baseline** (FSC-147 val/test, FSC-147-S v1/v2) | ✅ | Lệch tối đa 0.09 MAE so với số công bố. Xem [mục 5](#5-kết-quả) |
| A1 | Cửa sổ trượt chồng nhau | ✅ | Không hiệu quả: stride 192 chỉ −0.04 MAE val, −0.006 test, tốn 1.5× thời gian. Xem 5.3 |
| A2 | Prompt engineering / prompt ensemble | ✅ | Chọn T2 "a photo of a number of {cls}": test −0.31 MAE (p = 0.09), nhưng FSC-147-S tệ hơn rõ (p < 0.01). Xem 5.3 |
| A3 | Test-time augmentation, fp16 | ✅ | Adaptive zoom: val −1.43 MAE nhưng test chỉ −0.10 (p = 0.13). Lật ngang −0.12 val. fp16 nhanh 2.6× nhưng NaN 179/300 ảnh → **đã sửa** (bản vá (e) ô 4). Chạy lại trên T4 (05/12): 0 NaN, MAE 17.979 so với 17.978 (fp32), nhanh 2.8× |
| A4 | Đánh giá độ nhạy với text (class không có trong ảnh) | ✅ | Thẻ E6. Near đếm như prompt đúng, far bị loại (test p = 9e-136); FSC-147-S: prompt sai gần như không giảm số đếm. Đã lọc 3 cặp đồng nghĩa ở S-v1. Xem 5.3 |
| A5 | Đánh giá chéo miền trên tập trái cây | ✅ | E20. 147 cặp trên 134 ảnh; MAE 4.47, RMSE 9.79, bias +4.21. |
| A6 | Độ bất đồng giữa các template làm điểm bất định | ✅ | Thẻ E8. Phân tích: Spearman(bất đồng, lỗi tương đối) 0.60 val / 0.46 test; bỏ 20% ảnh bất định nhất: lỗi tương đối test 0.198 → 0.091. Không bắt được lỗi mà mọi template cùng mắc (markers `1123`) |
| A9 | Độ nhạy text theo khoảng cách ngữ nghĩa | ✅ | Mở rộng E6. Test: tỉ lệ trung vị vượt 0.5 tại cosine ≈ 0.19 (CI 95% 0.18–0.22); S-v1 không có ngưỡng (≈ 1 ở mọi mức) |
| A10 | Hiệu chỉnh số đếm hậu kỳ (khớp trên val) | ❌ | Scale khi pred > τ: hệ số tối ưu trên val luôn 1.00; isotonic: test 11.67 → 13.65 (tệ hơn, p ≈ 0). Bias theo GT, không theo pred |
| A11 | Timestep t = 1 (paper) so với t = 0 (code) | ❌ | Thẻ E10. t = 1 tệ hơn nhẹ nhưng có ý nghĩa: test 11.67 → 11.82 (p = 2e-6), thêm nhiễu 11.84. Giữ t = 0 như code |
| A12 | Độ bền với nhiễu ảnh (blur, JPEG, sáng/tối, thu nhỏ, nhiễu) | ✅ | Thẻ E11. 300 ảnh test (MAE sạch 7.33): blur σ=2 → 17.31, nhiễu σ=15 → 9.74 (p < 1e-6); JPEG q15, sáng/tối, thu nhỏ ½: không đổi có ý nghĩa |
| A14 | Lọc density bằng sim map / cross-attention của model (E7) | ✅ | Chọn trên val: attn > 0.15. Test 11.67 → 11.62 (p = 1e-9), S-v1 4.69 → 4.53, S-v2 5.99 → 5.71 (p < 1e-11). Có ý nghĩa thống kê nhưng **rất nhỏ**: chỉ cắt density nền (trung vị 0.005% số đếm), nhân đều ×0.992 (chọn trên val) cho test 11.51. θ lớn giúp FSC-147-S tới −37% nhưng hại val/test. Xem 5.3 |
| A14b | E7b: gate attention thô / chuẩn hóa toàn ảnh, tập chọn có mẫu âm | ❌ | Thẻ E12. Chọn `img > 0.2`: S-v1 4.37, S-v2 5.39 nhưng test 11.70 (tệ hơn); không thắng E7. Gate làm ảnh đông bị đếm thiếu |
| A16 | Trừ density của prompt chung `objects` | ❌ | Thẻ E12. `sub0.25`: S-v1 3.70, S-v2 4.81 nhưng test 14.54, val 16.28 (p < 1e-18): xóa cả vật thật |
| A7, A8, A13 | Zoom có điều kiện / median đa tỉ lệ; dịch lưới cửa sổ | ✅ | Thẻ E13. **A8 (median 3 tỉ lệ khi pred0 > 100): test 11.67 → 10.94 (p = 0.018)**, tốt nhất trên test của đồ án. A7 trùng E3 (test 11.50, p = 0.028). A13: không đổi (p > 0.7) |
| A15 | CARPK (chéo miền) | ✅ | Thẻ E14. Tái lập 8.62 / 13.48 (paper 8.61 / 13.47). Gate E7 8.02 (p = 0.048) nhưng 277/459 ảnh tệ hơn |
| B2 | Fine-tune decoder với hard negative + loss số đếm cho mẫu âm | ❌ | Thẻ E15. Chặn được lỗi class gần nghĩa (số đếm 37.4 → 1.2) nhưng đếm thiếu khắp nơi: val 13.80 → 45.25 → chọn lại checkpoint gốc, test không chạy |
| B2 v2 | B2 + loss số đếm tương đối cho mẫu dương | ❌ | Notebook 12 (07/12): val 13.80 → 39.85, vẫn đếm thiếu khắp nơi; chọn lại checkpoint gốc |
| B3 v2 | B3 + loss số đếm (mẫu dương và mẫu âm, như B2 v2) | ❌ | Notebook 13 (07/12): val 14.43–17.36, đều tệ hơn baseline 13.80; chọn lại baseline |
| Kiểm tra B2 v2 | Vì sao B2 v2 đếm thiếu trên val | ✅ | Thẻ E21. Notebook 14 (07/12): decoder B2 v2 đếm đúng trên ảnh train (pred / GT 1.00) nhưng 0.38 trên 60 ảnh val; không phải lệch đường train / đánh giá, phù hợp với lỗi tổng quát hóa sang ảnh/class chưa thấy |
| B3 | Prompt tuning (học 4 vector ngữ cảnh, model đóng băng) | ❌ | Thẻ E16. Train loss không giảm; val 13.80 → 14.43–15.65 → chọn lại baseline, test không chạy |
| B1 | Đóng băng backbone, fine-tune HSCM + Counter | ✅ | Thẻ E19. Lượt có CSV: MAE FSC-147-S v1/v2 giảm 28.7% / 28.6%. FSC-147 test 11.67 → 11.30 (p = 0.924). Xem 5.3 |
| D1 | Phân tích lỗi và trực quan hóa density map | ✅ | 13 hình ở `docs/figures/` cho E0–E6 (`scripts/d1_csv_figures.py`, `scripts/d1_density_maps.py`) |
| D2 | Báo cáo | ⬜ | |
| D3 | Slide | ⬜ | |
| D4 | Demo Gradio | ✅ | `demo/app.py`, chạy local hoặc trên Kaggle T4 qua `notebooks/17_demo_kaggle.ipynb` (link public `gradio.live`). 08/12: bám storyline slide: baseline + PA1 (A8) + PA2 (E7) + PA3 (B2, nạp `kaggle_outputs/10_B2/decoder_step1500.pt`, tự ẩn nếu không có file), hướng phụ E1 / E2 / E5 mặc định tắt; mỗi phương pháp một ô (density map, số đếm, sai số, prompt, thời gian, MAE test, ghi chú); ví dụ gắn số slide. Đo local: apples `2159` (GT 621) baseline 495.2, PA1 576.4, PA3 7.0; `81` hỏi "eggs" (lớp vắng mặt) baseline 499.0, PA1 270.0, PA2 498.6, PA3 1.2. Thời gian RTX 4050 fp32: baseline / PA2 / PA3 ~0.3–0.6 s, PA1 2.4–3.5 s khi ảnh đông; fp16 tự tắt khi GPU < 8 GB |

**Việc tiếp theo:** 08 và 09 đã chạy xong (07/12). 13 (B3 v2) và 14 (kiểm tra B2 v2) cũng đã chạy xong (07/12). PR #2 (A5) và #4 (B1) đã merge. Còn D2 (báo cáo) / D3 (slide). 06/12: làm lại cả các hướng đã bỏ ngày 05/12 (A7, A8, A13, A15) theo yêu cầu, để có kết quả đầy đủ. **Không làm B4 (exemplar) và C (đổi backbone):** cả hai cần đổi kiến trúc và train lại toàn bộ (paper train 400 epoch trên RTX A6000), không có checkpoint để bắt đầu; chỉ ghi ở hướng phát triển.

---

## 3. Các hướng cải tiến

| Mã | Hướng | Căn cứ | Chi phí |
|---|---|---|---|
| A1 | Cửa sổ trượt chồng nhau (stride 192 hoặc 256), ghép kết quả bằng trung bình | `test.py` gốc dùng stride = 384, các cửa sổ không chồng nhau | Chỉ suy luận |
| A2 | Template prompt, từ đồng nghĩa, lấy trung bình density map của nhiều prompt | Paper dùng thẳng tên class làm prompt | Chỉ suy luận |
| A3 | Test-time augmentation (lật ảnh, nhiều tỉ lệ) và chạy fp16 | Lúc train có rescale ngẫu nhiên trong [1, 2]; code gốc chạy fp32 | Chỉ suy luận |
| A4 | Nhập prompt cho class không có trong ảnh, kỳ vọng mô hình đếm ra khoảng 0 | Mở rộng ý tưởng của FSC-147-S | Chỉ suy luận |
| A5 | Đánh giá trên tập trái cây (số bbox YOLO dùng làm số lượng ground-truth) | Paper nêu hướng tương lai là dataset đa dạng hơn | Chỉ suy luận |
| A6 | Độ bất đồng giữa các prompt template làm điểm bất định (risk–coverage) | E5: template đổi số đếm rất khác nhau tùy ảnh | Không cần GPU (CSV của E5) |
| A9 | Tỉ lệ đếm prompt sai theo cosine của cặp class | Mở rộng E6 | Không cần GPU (CSV của E6) |
| A10 | Hiệu chỉnh số đếm hậu kỳ (scale khi pred > τ, isotonic) khớp trên val | Ảnh đông bị đếm thiếu có hệ thống (5.2) | Không cần GPU |
| A11 | Timestep t = 1 (như paper) thay vì t = 0 (như code) | Điểm khác paper – code (5.3) | Chỉ suy luận |
| A12 | Độ bền với nhiễu ảnh | Thông điệp "mô hình giòn" (8.2) | Chỉ suy luận |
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

## 4. Cách chạy

1. Tạo notebook trên Kaggle, chọn **Accelerator = GPU T4 x1** và **Internet = On**. Nếu chạy bằng "Save Version" thì phải bật GPU trước khi bấm Save.
2. Upload `notebooks/00_setup_reproduce_baseline.ipynb` rồi chạy từ trên xuống. Notebook tự làm các việc sau:
   - clone repo gốc và sửa import cho tương thích;
   - tải Stable Diffusion v1.5 và checkpoint T2ICount vào `/tmp/t2i`;
   - tải ảnh và annotation FSC-147;
   - tạo `/kaggle/working/t2i_eval.py`, module suy luận và đánh giá dùng chung cho mọi hướng;
   - chạy baseline và ghi kết quả vào `/kaggle/working/results/baseline/`.
3. Tải output về: baseline (notebook 00) đặt vào `results/baseline/`; các notebook khác đặt vào `kaggle_outputs/<NN_mã hướng>/` (không commit), kèm file log.

**Chạy B1 trên Kaggle**

- Import [notebook 15](notebooks/15_B1_frozen_backbone.ipynb), bật GPU T4 và Internet rồi chạy từ trên xuống. Gắn `hipinhththu/t2icount-ckpt`, `hongonthi/fscd-147` và `xuncngng/fsc147-0` trong Kaggle Input. Notebook kiểm MD5 checkpoint và đọc ảnh/density map từ Input.
- Tải kết quả từ `/kaggle/working/results/B1/<run_id>/` về `kaggle_outputs/15_B1/`. `final_config.json` ghi tên checkpoint Decoder đã chọn. Khi nạp lại, khởi tạo mô hình bằng checkpoint paper rồi nạp trọng số đó vào `model.decoder` nếu có. Giá trị `null` nghĩa là chọn epoch 0.

**Chạy local (hình D1, demo D4)** — cần GPU ~6 GB, checkpoint và ảnh tải sẵn (xem 8.6):
1. Clone repo gốc, vá bằng ô 5 notebook 00 (đặt `REPO` = đường dẫn local).
2. Venv: `python -m venv --system-site-packages <venv>` (đã có torch CUDA), rồi `pip install "transformers<5" inflect omegaconf einops kornia pytorch-lightning h5py "gradio<6" "opentelemetry-api<1.46"`.
   - `gradio<6`: gradio 6 cần `huggingface-hub>=1.0`, xung đột transformers 4.57 (cần < 1.0).
   - `opentelemetry-api<1.46`: bản 1.46 đổi `get_logger` sang tham số keyword, FastAPI 0.162 (gradio kéo về) gọi theo vị trí → lỗi 500 khi khởi động.
3. Đặt `T2I_REPO=<repo đã vá>` (và `T2I_CACHE=<thư mục checkpoint + data/FSC>` nếu khác mặc định), rồi:
   - `python scripts/d1_csv_figures.py` (không cần GPU), `python scripts/d1_density_maps.py` (thêm `PYTHONPATH=scripts`);
   - `python demo/app.py` → mở http://127.0.0.1:7860.

### Các chỗ đã sửa trong code gốc (ô 4 của notebook)

Các bản vá (a)–(d) chỉ đổi import. Bản vá (e) đổi kiểu số (dtype) khi tính attention của decoder, không đổi logic mô hình.

| File | Lý do |
|---|---|
| `ldm/models/diffusion/ddpm.py` | `rank_zero_only` đã chuyển sang `pytorch_lightning.utilities.rank_zero` |
| `ldm/models/autoencoder.py` | Gói `taming` chỉ dùng cho VQModel, cho phép thiếu |
| `ldm/modules/encoders/modules.py` | Gói `clip` (openai) không được T2ICount dùng, cho phép thiếu |
| `models/diff_unet.py` | transformers mới đã bỏ `_expand_mask`, định nghĩa lại hàm này như bản cũ |
| (ô 3) | transformers 5.x đã bỏ `CLIPTextTransformer` nên cài lại `transformers<5` |
| (ô 6) `datasets/dataset.py` | Thư mục không có `__init__.py`, bị gói HF `datasets` che mất nên load theo đường dẫn file |
| `models/decoder.py` (bản vá (e), ô 4 notebook 00) | **Sửa lỗi NaN khi chạy fp16:** tính `q @ kᵀ` và softmax bằng fp32, tắt autocast cho đoạn này. Chạy fp32 thì kết quả không đổi (đã kiểm: lệch 0.0). Notebook 01, 02 chạy trước khi có bản vá này |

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
| CARPK (459 ảnh test) | 8.61 | 13.47 | paper Bảng 3 | 8.62 | 13.48 |

Chênh lệch nhỏ ở val/test nhiều khả năng do khác phiên bản thư viện (paper dùng torch 1.11, transformers 4.19.2).

### 5.2 Phân tích lỗi baseline (từ CSV từng ảnh)

- **Lỗi tập trung ở vài ảnh rất đông.** Test: riêng 5 ảnh chiếm 33% tổng sai số tuyệt đối. Bỏ 5 ảnh đó thì MAE còn 7.82, RMSE còn 20.23. Ảnh `1123` (markers, GT 3701, dự đoán 526) gần như quyết định RMSE.
- **Ảnh đông bị đếm thiếu có hệ thống.** Nhóm GT > 500: bias −267 (val) và −413 (test). Nhóm GT 200–500 trên val: bias −57. Ứng viên: TTA phóng to ảnh (A3), vì lúc train có rescale ×[1, 2] mà lúc test thì không.
- **Một số ảnh bị bỏ sót hoàn toàn hoặc đếm nhầm vật thể.** Test: sheep `7042`, `7075` (GT ~195, dự đoán 0); legos `7171` (GT 13, dự đoán 809). Ứng viên: prompt ensemble (A2).
- **FSC-147-S (số lượng nhỏ) bị đếm thừa.** 86–88% ảnh có dự đoán > GT, bias +4.2 (v1) / +5.7 (v2) ở nhóm GT ≤ 20. Ví dụ `4058` lighters (GT 1, dự đoán 62). Liên quan độ nhạy với text (A4).
- 92% ảnh có W > 384 nên phải chia nhiều cửa sổ; không ảnh nào phải pad. Đây là căn cứ cho A1.

### 5.3 Các hướng cải tiến

#### A1 + A3 (notebook 01, 03/12/2026)

Seed 42, fp32, `chunk=4`, prompt = tên class. Output: `kaggle_outputs/01_A1_A3/` (local).

**Val** (baseline MAE 13.80 / RMSE 58.92), chọn 1 trong 44 cấu hình:

| Cấu hình | MAE | RMSE |
|---|---|---|
| A1: stride 256 | 13.83 | 58.89 |
| A1: stride 192 | 13.76 | 58.80 |
| A3: lật ngang | 13.68 | 58.33 |
| A3: adaptive zoom ×2, τ = 200 (stride 384) | 12.40 | 46.94 |
| **Chọn:** stride 192 + adaptive zoom ×2, τ = 200 | **12.37** | **46.90** |

Adaptive zoom: chạy baseline lấy `pred0`; nếu `pred0 > τ` thì phóng to ảnh ×s rồi đếm lại.

**Test và FSC-147-S, chạy một lần** với cấu hình chọn:

| Tập | MAE baseline → mới | RMSE baseline → mới | Ảnh tốt lên / tệ đi | Wilcoxon p |
|---|---|---|---|---|
| FSC-147 test | 11.67 → 11.57 | 97.63 → 94.75 | 169 / 153 | 0.13 |
| FSC-147-S v1 | 4.69 → 5.04 | 8.06 → 9.37 | 18 / 19 | 0.54 |
| FSC-147-S v2 | 5.99 → 6.25 | 10.55 → 11.39 | 25 / 26 | 0.93 |

Không thay đổi nào có ý nghĩa thống kê.

Nhận xét:
- **Stride chồng lấn (A1) gần như không có tác dụng.** Trên val, stride 384 + zoom chỉ kém cấu hình chọn 0.03 MAE. Trên test, phần đóng góp của stride 192 là −0.006 MAE. FSC-147-S tệ đi **hoàn toàn do stride 192** (zoom không kích hoạt ảnh nào), và gần như toàn bộ do **một ảnh**: `6894` phones, GT 1, dự đoán 1.4 → 65.7. Một cửa sổ chồng lấn thêm vào gây ra đếm ảo hàng loạt.
- **Adaptive zoom giúp mạnh trên val nhưng gần như không lặp lại trên test.** Nguyên nhân:
  - Val: ảnh GT 200–500 bị đếm thiếu (bias −57). Test: đếm thừa (bias +15). Zoom làm tăng số đếm nên giúp val, hại test.
  - Hiệu quả trên từng ảnh dao động mạnh. Tốt lên: sheep `7639` 271 → 55 (GT 20), sunglasses `2009` 375 → 249 (GT 198). Tệ đi: apples `2219` 386 → 19 (GT 356), markers `6658` 456 → 801 (GT 361).
  - Chọn τ trên val gây overfit.
- **Phóng to toàn bộ ảnh hại ảnh thưa.** Trên 150 ảnh val có `pred0 ≤ 50`, MAE tăng từ 2.42 lên 4.41 (×1.5) và 6.17 (×2), bias từ +0.05 lên +0.81 / +1.89. Đây là căn cứ cho thiết kế "adaptive".
- **fp16 (autocast):** trên 300 ảnh val, nhanh 2.6× (0.39 s so với 1.03 s mỗi ảnh). Trên các ảnh không lỗi, lệch tối đa 0.27 so với fp32. Nhưng **179/300 ảnh ra NaN** (tràn số fp16). **Đã sửa** bằng bản vá (e). Chạy lại notebook 01 trên T4 (05/12) có bản vá: **0/300 NaN**, MAE 17.979 (fp32: 17.978), lệch fp32 trung bình 0.017, tối đa 0.29 mỗi ảnh; 0.37 s so với 1.03 s mỗi ảnh (**nhanh 2.8×**), VRAM đỉnh 8.0 GB. Xem thẻ E4 ở mục 8.4.

#### A2 — Prompt template / ensemble (notebook 02, 03/12/2026)

Seed 42, stride 384, fp32. Output: `kaggle_outputs/02_A2/` (local). Hai bước kiểm tra trên Kaggle đều đạt: T0 qua code mới khớp baseline (lệch 0.0); ensemble ghép offline khớp chạy thật (lệch 4e-5).

**Val**, 9 ứng viên (baseline MAE 13.80 / RMSE 58.92):

| Ứng viên | MAE | RMSE |
|---|---|---|
| **T2 `a photo of a number of {cls}`** (chọn) | **13.60** | 60.20 |
| mean(T2, T1, T0) | 13.65 | 59.76 |
| T1 `a photo of {cls}` | 13.66 | 60.48 |
| median(T2, T1, T0) | 13.69 | 60.28 |
| T0 `{cls}` (baseline) | 13.80 | 58.92 |
| median(T0–T4) | 13.87 | 61.08 |
| mean(T0–T4) | 14.18 | 67.05 |
| T3 `{sing}` (số ít) | 15.22 | 78.08 |
| T4 `a photo of {a_sing}` | 15.89 | 82.19 |

**Test và FSC-147-S, chạy một lần với T2:**

| Tập | MAE baseline → T2 | RMSE baseline → T2 | Ảnh tốt lên / tệ đi | Wilcoxon p |
|---|---|---|---|---|
| FSC-147 test | 11.67 → 11.36 | 97.63 → 97.38 | 628 / 562 | 0.09 |
| FSC-147-S v1 | 4.69 → **7.44** | 8.06 → **17.00** | 90 / 105 | **0.008** (tệ hơn) |
| FSC-147-S v2 | 5.99 → **8.80** | 10.55 → **18.94** | 102 / 127 | **0.004** (tệ hơn) |

Nhận xét:
- **"a number of" đẩy mô hình đếm nhiều hơn.** Trên ảnh có ít vật thể, mô hình đếm ảo hàng loạt. FSC-147-S, nhóm GT ≤ 10: bias +4.1 → +6.8. Ví dụ phones `6894` GT 1: 1.4 → 165; bottles `7249` GT 1: 1.6 → 51. Trên test (phần lớn GT 20–500), T2 giúp nhẹ (−0.4 đến −0.6 MAE ở nhóm GT 50–500) nhưng không có ý nghĩa thống kê.
- **Số ít hóa (T3, T4) hại rõ** (val +1.4 / +2.1 MAE), nhất là birds, shirts. Lý do: model được train với tên class FSC-147 (đa số ở dạng số nhiều), đổi sang số ít là lệch phân phối.
- **Ensemble không hơn prompt đơn tốt nhất.** Mean của cả 5 bị T3/T4 kéo xuống; median bền hơn nhưng vẫn kém T2.
- **Thử dùng T2 có điều kiện** (chỉ khi `pred0 > τ`, phân tích offline, *không* dùng để chọn cấu hình): τ càng lớn thì càng ít hại FSC-147-S, nhưng phần lợi trên val/test cũng mất theo. Đánh đổi giữa ảnh thưa và ảnh đông, không có cấu hình nào thắng cả hai.
- Kết luận: prompt template có ảnh hưởng thật tới số đếm (cả tốt lẫn xấu), nhưng không cải thiện được tổng thể. Đây là bằng chứng cho độ nhạy với text, liên quan trực tiếp tới A4.

#### A4 — Độ nhạy với text: prompt sai class (notebook 04, 05/12/2026)

Seed 42, stride 384, fp32, Kaggle T4. Output: `kaggle_outputs/04_A4/` (local). Kiểm tra: T0 với prompt đúng khớp baseline trên 30 ảnh (lệch 0.0). Class sai lấy từ pool class của chính tập đó: `near` / `far` = gần / xa nhất theo cosine của `text_feat` (embedding text của chính model), `random` = ngẫu nhiên từng ảnh.

**Lỗi chọn cặp (phát hiện khi xem `neg_pairs.csv`):** pool của FSC-147-S v1 có từ đồng nghĩa / bao hàm: people ↔ folks, rose ↔ flowers, cakes ↔ cupcakes. Lượt near của S-v1 có **73/196 ảnh** hỏi bằng prompt gần như đúng (people → folks: 8.22 so với 8.52 khi prompt đúng). Số liệu S-v1 dưới đây đã **bỏ các cặp này** (`scripts/a4_clean.py` → `a4_metrics_clean.csv`, `a4_tests_clean.csv`); test không bị.

**Chỉ số** (`pred_đúng` = baseline; tỉ lệ = trung vị của pred_sai / pred_đúng từng ảnh):

| Tập | Lượt | n | Mean pred_sai | Tỉ lệ trung vị | % ảnh pred_sai < 1 | % ảnh pred_sai < pred_đúng | Spearman(pred_sai, GT) |
|---|---|---|---|---|---|---|---|
| test (mean pred_đúng 67.3) | T0 near | 1190 | 59.7 | **1.00** | 7% | 46% | 0.76 |
| | T0 random | 1190 | 39.0 | 0.79 | 29% | 63% | 0.34 |
| | T0 far | 1190 | 18.1 | **0.006** | 55% | 87% | 0.10 |
| | T2 random | 1190 | 48.1 | 0.97 | 21% | 56% | 0.50 |
| S-v1 (mean pred_đúng 8.8–9.0) | T0 near | 123 | 14.7 | 1.04 | 15% | 46% | 0.30 |
| | T0 random | 193 | 19.1 | 1.01 | 22% | 50% | 0.04 |
| | T0 far | 196 | 20.0 | 0.84 | 29% | 57% | 0.02 |
| | T2 random | 193 | 24.4 | 1.18 | 16% | 40% | 0.07 |

**Kiểm định cặp (Wilcoxon, cùng ảnh):**

| Tập | Câu hỏi | n | Mean a / b | % ảnh a > b | p |
|---|---|---|---|---|---|
| test | Q2: near > far? | 1190 | 59.7 / 18.1 | 81% | **9e-136** |
| test | Q3: T2 > T0 (cùng class random)? | 1190 | 48.1 / 39.0 | 48% (trung vị chênh 0) | **3e-15** |
| S-v1 | Q2: near > far? | 123 | 14.7 / 12.9 | 56% | 0.26 |
| S-v1 | Q3: T2 > T0? | 193 | 24.4 / 19.1 | 57% | **2e-6** |

**Câu hỏi 4 trên S-v1** (`a4_q4_orig.csv`): ảnh FSC-147-S lấy từ FSC-147 nhưng gán class khác, thường số lượng nhỏ (ảnh `81`: class S-v1 "people", GT 1; class FSC-147 gốc "tomatoes"). Spearman của pred_sai với GT S-v1 ≈ 0 (far 0.02, random 0.04), với **số vật của class FSC-147 gốc** 0.14–0.28. Ngược lại, prompt đúng tương quan với GT S-v1 (0.59) chứ không với số vật gốc (0.09).

Nhận xét:
- **Q1:** mô hình hiếm khi trả về 0 cho class vắng mặt. Trên test, chỉ 7% (near), 29% (random), 55% (far) ảnh đếm < 1.
- **Q2:** class gần nghĩa bị đếm gần như prompt đúng (tỉ lệ 1.00; hỏi "strawberries" trên ảnh táo `6281`: 634 so với 669). Class xa nghĩa phần lớn bị loại (tỉ lệ 0.006). ⇒ Mô hình phân biệt *loại* vật thể ở mức thô theo embedding text, không phân biệt được class gần nghĩa.
- **Q3:** "a number of" làm đếm ảo nặng hơn (p rất nhỏ ở cả hai tập), khớp E5.
- **Q4:** trên ảnh ít vật thể, prompt sai gần như không làm giảm số đếm (tỉ lệ ≈ 1, kể cả far 0.84), mean pred_sai (14–24) còn **cao hơn** prompt đúng (≈ 9). Số đếm sai theo vật chiếm ưu thế trong ảnh (cà chua ở `81`: 499 khi hỏi "eggs"), tương quan yếu–vừa. ⇒ Giải thích phần lớn lỗi đếm thừa ở FSC-147-S (mục 5.2) và vì sao prompt T2 hại FSC-147-S.
- **Hạn chế:** FSC-147 chỉ gán một class mỗi ảnh nên class "sai" đôi khi có thật trong ảnh; pool class có đồng nghĩa (đã lọc 3 cặp, có thể còn cặp bao hàm khác chưa phát hiện).

#### A9 — Tỉ lệ đếm prompt sai theo khoảng cách ngữ nghĩa (05/12/2026, không cần GPU)

`scripts/a9_semantic_distance.py`, từ `a4_long.csv` (T0, đã lọc cặp đồng nghĩa). Trục x = cosine `text_feat` của (class đúng, class sai), cột `sim` của A4. Bin rộng 0.05, bỏ bin < 15 cặp. Ngưỡng = cosine mà trung vị pred_sai/pred_đúng vượt 0.5 (nội suy), CI 95% bootstrap theo ảnh (1000 lần, seed 42). Output: `kaggle_outputs/04_A4/a9_ratio_by_sim.csv`, `a9_threshold.csv`.

| Tập | Cặp dùng | n cặp | Ngưỡng cosine (tỉ lệ = 0.5) | CI 95% |
|---|---|---|---|---|
| test | near + random + far | 3570 | **0.195** | 0.18–0.22 |
| test | chỉ random | 1190 | 0.184 | 0.17–0.21 |
| S-v1 | near + random + far | 512 | không ổn định (23% mẫu bootstrap không cắt 0.5) | — |

- Test: cosine ≤ 0.15 → tỉ lệ trung vị ≤ 0.01 (bị loại); cosine ≥ 0.25 → 0.97–1.02 (đếm như prompt đúng). Chuyển trạng thái **rất hẹp, quanh 0.2**. Chỉ dùng lượt random cho cùng ngưỡng (0.18), nên không phải do far lặp lại vài class.
- S-v1: tỉ lệ ≈ 0.9–1.1 ở mọi bin từ 0.15 trở lên: ảnh có vật chiếm ưu thế thì khoảng cách ngữ nghĩa gần như không còn tác dụng.

#### A10 — Hiệu chỉnh số đếm hậu kỳ (05/12/2026, không cần GPU) ❌

`scripts/a10_calibration.py`, khớp trên val baseline, áp lên test baseline. Output: `kaggle_outputs/a10_calibration.csv`.

| Cách | Tham số chọn trên val | MAE val | MAE test | RMSE test | p (Wilcoxon, test) |
|---|---|---|---|---|---|
| baseline | — | 13.80 | 11.67 | 97.63 | — |
| nhân a khi pred > τ (τ ∈ {50, 100, 200, 300, 500}, a ∈ [1.00, 1.60]) | a = 1.00 với mọi τ | 13.80 | 11.67 | 97.63 | — |
| isotonic log1p(pred) → log1p(GT) | — | 13.77 | **13.65** | 96.61 | ≈ 0 (tệ hơn) |

Nhận xét: đếm thiếu ở ảnh đông là bias **theo GT**, không theo pred: nhóm pred lớn trên val gồm cả ảnh đếm thiếu lẫn ảnh đếm thừa, nên không có hệ số chung. Isotonic kéo dự đoán về trung bình có điều kiện, làm hại ảnh ít vật (MAE test tăng 2 điểm). Củng cố bài học E3: không có tín hiệu nào chỉ từ `pred0` sửa được ảnh đông.

#### A6 — Độ bất đồng giữa template làm điểm bất định (05/12/2026, không cần GPU, phân tích)

`scripts/a6_prompt_disagreement.py`. Điểm bất định u (thang log1p, chuẩn hóa theo cỡ số đếm): val `u5` = std của log1p(pred) qua T0–T4; test chỉ có T0 (baseline) và T2 (final notebook 02) nên `u2` = |log1p T0 − log1p T2|. Đường risk–coverage: giữ x% ảnh có u nhỏ nhất, đo lỗi của baseline T0 trên phần giữ lại. Đối chứng "pred0 lớn" (bỏ ảnh có số đếm lớn trước) để tách hiệu ứng thang đo. AURC = diện tích trung bình dưới đường (nhỏ hơn = tốt). Output: `kaggle_outputs/02_A2/a6_aurc.csv`.

| Tập | Lỗi | Điểm | AURC | Lỗi ở độ phủ 80% | Lỗi 100% | Spearman(u, lỗi) |
|---|---|---|---|---|---|---|
| val | tương đối | u5 (T0–T4) | **0.067** | 0.092 | 0.201 | 0.60 |
| val | tương đối | pred0 lớn | 0.161 | 0.161 | 0.201 | — |
| val | tương đối | oracle | 0.034 | 0.054 | 0.201 | — |
| test | tương đối | u2 (T0–T2) | **0.075** | 0.091 | 0.198 | 0.46 |
| test | tương đối | pred0 lớn | 0.115 | 0.126 | 0.198 | — |
| test | MAE | u2 | 7.68 | 8.98 | 11.67 | 0.42 |
| test | MAE | pred0 lớn | **3.88** | 4.44 | 11.67 | — |

(lỗi tương đối = |pred − GT| / max(GT, 1); ngẫu nhiên ≈ lỗi 100% ở mọi độ phủ.)

Nhận xét:
- Với **lỗi tương đối**, độ bất đồng giữa template tốt hơn rõ việc chỉ nhìn cỡ số đếm, ở cả val và test (chỉ 2 template). Bỏ 20% ảnh bất định nhất: lỗi tương đối test 0.198 → 0.091.
- Với **MAE tuyệt đối**, bỏ ảnh đông trước thắng, vì MAE do vài ảnh đông chi phối.
- **Điểm mù:** markers `1123` (GT 3701, pred 526, T2 524) có u gần 0: lỗi mà mọi template cùng mắc thì độ bất đồng không bắt được (bước nhảy ở độ phủ ~30% trên hình MAE test).
- Đây là phân tích độ tin cậy, không phải cải tiến MAE (không chọn ngưỡng, không đổi dự đoán).

#### A14 / E7 — Gate density bằng tín hiệu nội tại của model (notebook 05, 05/12/2026)

Seed 42, stride 384, fp32, Kaggle T4. Output: `kaggle_outputs/05_E7/` (local). Kiểm tra: `den` của `predict_maps` khớp baseline trên cả 4 tập (lệch 0.0). Một lượt mỗi ảnh lưu số đếm của mọi ứng viên; chọn theo MAE val trong 69 ứng viên (gate pixel attn > θ, sim > θ, gate cả ảnh `sim_max ≥ s`, kết hợp).

**Pilot local** (`scripts/e7_pilot.py`, RTX 4050, 193 ảnh S-v1 + 100 ảnh val, prompt đúng vs random): AUROC phân biệt prompt đúng/sai: `sim_max` 0.94 (val) / 0.71 (S-v1), số đếm 0.86 / 0.48, `attn` trung bình có trọng số 0.79 / 0.59.

**Cấu hình chọn trên val:** `attn > 0.15` (val 13.80 → 13.72, p = 0.30 trên val).

| Tập | n | MAE base → mới | RMSE base → mới | Tốt lên / tệ đi | p (Wilcoxon) |
|---|---|---|---|---|---|
| val | 1286 | 13.80 → 13.72 | 58.92 → 59.35 | 374 / 386 | 0.30 |
| test | 1190 | 11.67 → **11.62** | 97.63 → 97.72 | 484 / 339 | **1.1e-9** |
| S-v1 | 196 | 4.69 → **4.53** | 8.06 → 7.88 | 77 / 7 | **3.2e-12** |
| S-v2 | 230 | 5.99 → **5.71** | 10.55 → 10.23 | 97 / 5 | **4.0e-16** |

**Đối chứng:** nhân đều số đếm với hệ số k chọn trên val (k = 0.992): test 11.51 (tốt hơn gate, p = 1e-4), S-v1 4.64, S-v2 5.92 (gate tốt hơn, p ≤ 0.002).

**Theo ngưỡng** (`candidates.csv`, hình `e7_theta_curve.png`, chỉ để phân tích): θ = 0.4 giảm MAE S-v1 37% (4.69 → 2.94), S-v2 42%, nhưng tăng val 64% và test 51%. Gate cả ảnh theo `sim_max` và gate pixel theo `sim` đều hại val/test nặng (sim > 0: test 24.1).

Nhận xét:
- Theo quy tắc báo cáo, đây là kết quả **có ý nghĩa thống kê** trên test và cả hai bản FSC-147-S. Nhưng mức cải thiện rất nhỏ (−0.05 MAE test, 0.5%). Wilcoxon nhạy với các thay đổi nhỏ nhưng đều đặn.
- Gate θ = 0.15 chỉ cắt **density nền** có attention thấp (trung vị 0.005% số đếm mỗi ảnh; bias test +1.08 → +0.84). Nó **không** sửa lỗi E6 (đếm vật nổi bật): legos `7171` 809 → 802. Lý do: attention được min-max theo từng cửa sổ, nên vật chiếm ưu thế luôn có attention cao dù không đúng class.
- Đối chứng nhân hệ số cho thấy trên test phần lớn lợi ích tương đương một hiệu chỉnh bias nhỏ. Trên FSC-147-S, gate tốt hơn nhân hệ số, vì ở đó density nền chiếm tỉ trọng lớn hơn so với số đếm nhỏ.
- Đánh đổi theo θ lặp lại mô thức E3/E5: cái giúp ảnh ít vật / prompt lệch thì hại ảnh đông. Val gần như không có ca lệch class nên chọn θ nhỏ; muốn tận dụng θ lớn cần một tập chọn có ca lệch class (không có trong FSC-147).

#### A14b / E7b + A16 — Gate attention thô, tập chọn có mẫu âm; trừ density prompt chung (notebook 07, 06/12/2026) ❌

Seed 42, fp32, Kaggle T4. Output: `kaggle_outputs/07_E7b_A16/`. Density khớp baseline trên cả 4 tập (lệch 0.0). Sửa hai lý do E7 chỉ cắt được nền: (1) gate theo attention **thô** (không min-max theo cửa sổ, `raw > θ`) hoặc min-max **trên toàn ảnh** (`img > θ`); (2) **tập chọn = val + 400 ảnh train hỏi bằng class sai** (cosine < 0.3, không chung từ; GT = 0). A16: thêm 1 lượt prompt `objects`, đếm Σ max(0, den − α·den_objects). Pilot local (`scripts/e7b_pilot.py`, 100 ảnh val + 193 S-v1): `raw > 0.03` S-v1 4.75 → 3.46, val 2.80 → 2.85.

| Cấu hình (cách chọn) | val | test | S-v1 | S-v2 |
|---|---|---|---|---|
| baseline | 13.80 | 11.67 | 4.69 | 5.99 |
| E7 `attn>0.15` (val, notebook 05) | 13.72 | **11.62** | 4.53 | 5.71 |
| E7b `img>0.2` (val + mẫu âm) [chính] | 14.03 (p = 0.33) | 11.70 (p = 3e-4, tệ hơn) | **4.37** | **5.39** |
| E7b `img>0.1` (chỉ val) | 13.74 | 11.63 (p = 1e-10) | 4.62 | 5.85 |
| A16 `sub0.25` (cả hai cách) | 16.28 | 14.54 | **3.70** | **4.81** |
| `raw>0.03` (không được chọn) | 31.96 | 19.74 | 3.42 | 3.44 |

(p: Wilcoxon cặp với baseline; FSC-147-S của các cấu hình được chọn đều p < 1e-9.)

Nhận xét:
- Không cấu hình nào thắng E7 cả ở val/test lẫn FSC-147-S. Thêm mẫu âm vào tập chọn chỉ đẩy ngưỡng lên, chuyển lợi ích từ test sang FSC-147-S.
- **Vì sao pilot sai:** chia theo GT, gate giảm đếm thừa ở ảnh ít vật nhưng **tăng đếm thiếu ở ảnh đông** (vật nhỏ → attention thô trên mỗi pixel thấp). `raw > 0.03` trên val: bias nhóm GT > 300 là −470 (baseline −178), nhóm 100–300 là −70 (baseline −7). 100 ảnh val của pilot phần lớn ít vật nên không lộ ra.
- Mẫu âm (prompt sai): số đếm trung bình 22.2; cấu hình chính chỉ giảm còn 19.9. Muốn ≤ 5 phải `raw > 0.04` (val 45.7).
- A16 giúp FSC-147-S nhiều nhất (v1 −21%) nhưng hại val/test 18–25%: phép trừ xóa cả vật thật, đúng rủi ro A4 (class gần nghĩa và prompt chung kích hoạt cùng vùng).
- Kết luận: gate suy luận không tách được "vật đúng class" với "vật nổi bật"; mọi biến thể đều là đánh đổi ảnh ít vật – ảnh đông. Đây là căn cứ cho B2 (train với hard negative).

#### A11 — Timestep t = 1 như paper (notebook 06, 06/12/2026) ❌

Toàn bộ val + test, t = 1 chỉ đổi timestep embedding (a) hoặc thêm nhiễu q_sample đúng lịch SD v1.5, ᾱ₁ = 0.9983, seed cố định (b). Output: `kaggle_outputs/06_A11_A12/`.

| Biến thể | Tập | MAE base → mới | RMSE base → mới | Trung vị / max \|Δpred\| | p (Wilcoxon) |
|---|---|---|---|---|---|
| t = 1 | val | 13.80 → 13.81 | 58.92 → 58.69 | 0.06 / 33.8 | 0.002 |
| t = 1 | test | 11.67 → 11.82 | 97.63 → 98.07 | 0.06 / 56.0 | 2e-6 |
| t = 1 + nhiễu | val | 13.80 → 13.82 | 58.92 → 58.75 | 0.10 / 53.1 | 0.001 |
| t = 1 + nhiễu | test | 11.67 → 11.84 | 97.63 → 98.11 | 0.10 / 56.7 | 5e-4 |

Nhận xét: khác biệt paper/code **có ảnh hưởng nhưng nhỏ, và theo hướng xấu**: checkpoint được train với code t = 0 nên t = 0 là đúng. Phần lớn ảnh gần như không đổi (trung vị |Δ| ≈ 0.06), lệch tập trung ở vài ảnh đông.

#### A12 — Độ bền với nhiễu ảnh (notebook 06, 06/12/2026, phân tích)

300 ảnh test (seed 42; MAE sạch 7.33, bias sạch +2.90), Wilcoxon cặp |lỗi| với ảnh sạch.

| Nhiễu | MAE | Bias | Trung vị \|Δ\| tương đối | Ảnh lệch > 20% | p |
|---|---|---|---|---|---|
| Gaussian blur σ = 2 | **17.31** | −14.59 | 11.2% | 32.7% | 5e-10 |
| Nhiễu Gaussian σ = 15 | **9.74** | +6.29 | 3.3% | 6.7% | 7e-7 |
| Tối ×0.6 | 7.86 | +2.90 | 1.7% | 4.0% | 0.25 |
| Thu nhỏ ½ rồi phóng lại | 7.63 | −0.35 | 2.9% | 6.3% | 0.29 |
| Sáng ×1.4 | 7.49 | +2.65 | 1.2% | 3.3% | 0.76 |
| JPEG q = 15 | 7.42 | +0.33 | 2.9% | 5.7% | 0.69 |

Nhận xét:
- Bền với nén JPEG, độ sáng và mất chi tiết vừa phải (thu nhỏ ½).
- **Blur** làm đếm thiếu, nặng dần theo độ đông (trung vị Δ tương đối: −4% ở GT ≤ 50, −16% ở 50–300, −20% ở > 300): vật nhỏ nhòe vào nhau.
- **Nhiễu Gaussian** làm đếm thừa đều (+2 đến +4% ở mọi nhóm GT): hạt nhiễu bị coi là vật.

#### B2 — Fine-tune decoder với hard negative (notebook 10, 06/12/2026) ❌

Seed 42, Kaggle T4. Output: `kaggle_outputs/10_B2/`. Dữ liệu và loss y như train gốc (`ObjectCount` train: ghép ảnh, crop, rescale, ~25% mẫu âm class ngẫu nhiên; reg + 0.01·RRC×2), thêm mỗi batch 2 **hard negative** (ảnh train hỏi bằng class gần nghĩa, cosine `text_feat` ∈ [0.25, 0.40], không chung từ; GT = 0) và loss số đếm 0.02·|Σpred/60| cho mẫu GT = 0. Chỉ train decoder (UNet/VAE/CLIP đóng băng), AdamW lr 1e-5, 1500 bước, batch 4 + 2. GT density train lấy từ Kaggle dataset `xuncngng/fsc147-0` (md5 trùng bản Drive). Chọn trên val + 200 ảnh **val** hỏi class gần nghĩa (GT = 0).

| Bước | MAE val | Số đếm class gần nghĩa (TB / trung vị) | MAE tập chọn |
|---|---|---|---|
| 0 (checkpoint gốc) | **13.80** | 37.4 / 12.1 | **16.98** |
| 750 | 45.25 | 1.2 / 0.0 | 39.32 |
| 1500 | 40.99 | 1.4 / 0.0 | 35.66 |

Nhận xét:
- Chọn bước 0 → không thay đổi; theo giao thức, test/FSC-147-S không chạy.
- Phần mẫu âm thành công: 96.5% ảnh hỏi class gần nghĩa ra < 1 (trước: trung bình 37). Tức lỗi E6 **có thể sửa bằng train**.
- Nhưng model **đếm thiếu ở mọi nhóm GT** (bias val −45; trung vị pred mới / pred gốc 0.30 ở bước 750; nhóm GT ≤ 20 bias −5.9, > 300 bias −531).
- Nguyên nhân: loss gốc gồm MS-SSIM trên vùng GT > ngưỡng và TV trên density **chuẩn hóa theo tổng**, nên không phạt sai **độ lớn** số đếm ở mẫu dương. Thêm loss chỉ cho mẫu âm tạo lực kéo số đếm xuống mà không có lực giữ lại → B2 v2.

#### B3 — Prompt tuning kiểu CoOp (notebook 11, 06/12/2026) ❌

Seed 42, Kaggle T4. Output: `kaggle_outputs/11_B3/`. Prompt `x x x x {cls}`, embedding 4 token `x` thay bằng 4 vector học được (khởi tạo từ "a photo of a"), mọi trọng số đóng băng; hook `token_embedding` của CLIP, viết lại `extract_feat` để CLIP có gradient, tắt gradient checkpointing của UNet khi học. Loss gốc, 800 bước, batch 2, AdamW lr 2e-3.

| | Baseline T0 | Bước 0 ("a photo of a") | 400 | 800 |
|---|---|---|---|---|
| MAE val | **13.80** | 14.43 | 15.65 | 14.88 |

Nhận xét:
- Chọn baseline T0 → không thay đổi; test không chạy.
- Train loss **không giảm** (≈ 0.105 suốt 800 bước) dù vector ngữ cảnh đổi (‖Δctx‖ 0.9 → 2.1): loss gốc chủ yếu so hình dạng density, không nhắm số đếm, nên tối ưu prompt theo nó không kéo MAE xuống.
- Riêng tiền tố "a photo of a" đã làm val tệ hơn (14.43), khớp E5.

#### Kiểm tra B2 v2 — vì sao đếm thiếu trên val (notebook 14, 07/12/2026) ✅

Seed 0 cho việc lấy mẫu, Kaggle T4. Output: `kaggle_outputs/14_diag_B2v2/`. So decoder gốc với decoder B2 v2 bước 1500 trên cùng dữ liệu: (A) 80 crop train dương, forward như lúc train; (B) 60 ảnh train và 60 ảnh val, cửa sổ trượt 384 như lúc đánh giá; (C) như B trên ảnh train, phóng to ×2.

| Kiểm tra | Tổng pred / tổng GT (gốc → B2 v2) | Trung vị pred / GT | Sai số tương đối | MAE |
|---|---|---|---|---|
| A. Crop train | 1.10 → 0.99 | 1.02 → 0.98 | 0.114 → 0.068 | 3.12 → 1.75 |
| B. Ảnh train đầy đủ | 1.05 → **1.00** | 1.00 → 0.99 | 0.051 → 0.040 | 3.62 → 2.22 |
| B. Ảnh val đầy đủ | 0.96 → **0.38** | 1.00 → 0.54 | 0.131 → 0.463 | 6.52 → 31.28 |
| C. Ảnh train ×2 | 1.19 → 0.95 | 1.05 → 0.95 | 0.323 → 0.101 | 10.08 → 4.58 |

Nhận xét:
- Pipeline đúng: decoder gốc trên 60 ảnh val khớp baseline (lệch tối đa 5·10⁻⁵).
- Decoder B2 v2 đếm **đúng** trên ảnh train ở cả đường train (A) lẫn đường đánh giá (B), nên **không** có lệch giữa đường train và đường đánh giá, cũng không có lệch tỉ lệ (C) hay lỗi lưu/nạp decoder.
- Cùng decoder đó trên 60 ảnh val chỉ ra 38% GT (gần với tỉ lệ trên toàn val 1286 ảnh, `sel_val_step1500.csv` notebook 12: 0.384). Ảnh train và ảnh val khác nhau ở **cả ảnh lẫn class**, nên kết quả phù hợp với lỗi tổng quát hóa sang ảnh/class chưa thấy, nhưng cũng phù hợp với giả thuyết decoder nhớ ảnh train. Phép kiểm tra này chưa tách được hai khả năng; muốn tách cần thêm ảnh mới thuộc class đã train (FSC-147 chia class rời nhau giữa các split, và B2 v2 đã thấy gần hết ảnh train, nên chưa có sẵn tập như vậy). Một cách giải thích khả dĩ: fine-tune với nhiều mẫu âm (~25% mẫu âm gốc + 2/6 hard negative mỗi batch) làm decoder "dè dặt" với class chưa thấy. Dù theo khả năng nào, sửa loss trên tập train không cứu được.
- Chạy decoder ở chế độ train cho kết quả y hệt chế độ eval, đúng như dự đoán vì decoder chỉ dùng `LayerNorm`, không có BatchNorm hay Dropout (`models/decoder.py`). Đây chỉ là kiểm tra xác nhận.

#### B3 v2 — Prompt tuning với loss số đếm (notebook 13, 07/12/2026) ❌

Seed 42, Kaggle T4. Output: `kaggle_outputs/13_B3v2/`. Như B3 (4 vector ngữ cảnh, khởi tạo "a photo of a", mọi trọng số đóng băng, 800 bước, batch 2, AdamW lr 2e-3), loss thêm `lam_pos` = 1 và `lam_neg` = 0.02 như B2 v2.

| | Baseline T0 | Bước 0 ("a photo of a") | 400 | 800 |
|---|---|---|---|---|
| MAE val | **13.80** | 14.43 | 17.36 | 15.68 |
| Bias val | | −5.95 | −10.08 | −8.37 |
| Ảnh tốt hơn / tệ hơn baseline | | 623 / 663 | 543 / 741 | 588 / 698 |

Nhận xét:
- Chọn baseline T0 → không thay đổi; test không chạy.
- Khác B2/B2 v2, model **không** sụp số đếm: trung vị pred / pred baseline 0.994. Phần tệ đi chủ yếu ở ảnh đông: nhóm GT > 300 bias −208 (bước 0) → −249 (bước 800); nhóm GT ≤ 20 lại tốt hơn nhẹ (MAE baseline 3.24 → 3.03 ở bước 800).
- Train loss dao động, không giảm rõ (TB mỗi 100 bước: 0.32, 0.53, 0.93, 0.45, 0.38, 0.32, 0.45, 0.29), vector ngữ cảnh vẫn đổi (‖Δctx‖ 0.8 → 2.5). Loss số đếm tương đối `/(GT + 1)` cho ảnh đông trọng số nhỏ, nên tối ưu theo nó không giữ được ảnh đông.
- Cùng loss số đếm nhưng B3 v2 không đếm thiếu khắp nơi như B2 v2. Điều này phù hợp với giả thuyết việc B2 v2 đếm thiếu (tổng pred / tổng GT 0.38, toàn val 1286 ảnh, `sel_val_step1500.csv` notebook 12) gắn với việc train decoder chứ không phải với loss số đếm; nhưng so sánh bị nhiễu vì prompt tuning có ít tham số hơn rất nhiều (4 vector ngữ cảnh so với toàn bộ decoder). Notebook 14 kiểm tra riêng phía decoder.

#### B2 v2 — B2 + loss số đếm cho mẫu dương (notebook 12, 07/12/2026) ❌

Seed 42, Kaggle T4. Output: `kaggle_outputs/12_B2v2/`. Giống B2, thêm `lam_pos · |count − GT| / (GT + 1)` cho mẫu dương (`lam_pos` = 1).

| Bước | MAE val | Số đếm class gần nghĩa (TB / trung vị) | MAE tập chọn |
|---|---|---|---|
| 0 (checkpoint gốc) | **13.80** | 37.4 / 12.1 | **16.98** |
| 750 | 42.34 | 1.39 / 0.0 | 36.83 |
| 1500 | 39.85 | 1.54 / 0.0 | 34.70 |

Bias val theo nhóm GT ở bước 1500 (B2 cùng bước trong ngoặc): ≤ 20: −4.7 (−5.8); 20–50: −18.7 (−21.7); 50–100: −41.9 (−47.3); 100–300: −87.0 (−95.3); > 300: −491 (−519).

Nhận xét:
- Chọn bước 0 → không thay đổi; test không chạy.
- Loss số đếm mẫu dương chỉ bớt đếm thiếu một chút: trên toàn val (1286 ảnh, `sel_val_step1500.csv`), tổng số đếm bằng 38% tổng GT (trung vị pred / GT 0.62); nhóm GT > 300 chỉ còn 17%.
- Loss train cuối (TB 100 bước) là 0.168 so với 0.077 của B2. Từ hiệu này ta **ước lượng gián tiếp** sai số tương đối trên crop train còn ~9% (train log không ghi riêng loss mẫu dương, và phần reg loss của hai lần chạy cũng khác nhau). Notebook 14 đo trực tiếp: 6.8%. Model fit số đếm trên ảnh train nhưng đếm thiếu trên val, nguyên nhân ở mục "Kiểm tra B2 v2" bên trên.

#### A7 / A8 / A13 — Zoom có điều kiện, median đa tỉ lệ, dịch lưới cửa sổ (notebook 08, 07/12/2026) ✅

Seed 42, fp32, Kaggle T4, stride 384. Output: `kaggle_outputs/08_A7_A8_A13/`. Sanity 30 ảnh test khớp baseline (lệch 0.0); offset 0 của A13 khớp baseline (lệch 0.0). Notebook 08 chỉ tính zoom ×1.5 / ×2 trên test cho ảnh pred0 > 50 (475 ảnh); quy tắc chọn trên val bằng `scripts/a7_a8_zoom.py` (val zoom lấy từ notebook 01), test chỉ đọc cấu hình đã chọn.

| Quy tắc (chọn trên val trong từng họ) | MAE val | MAE test | RMSE test | Ảnh đổi / tốt hơn / tệ hơn (test) | Wilcoxon p (test) |
|---|---:|---:|---:|---:|---:|
| Baseline | 13.80 | 11.67 | 97.63 | | |
| E3-384: zoom ×2 nếu pred0 > 200 (tham chiếu) | 12.40 | 11.57 | 94.75 | 67 / 42 / 25 | 0.048 |
| A7: E3-384 thêm điều kiện d = log1p(T2) − log1p(T0) > −0.2 | 12.40 | 11.50 | 94.66 | 66 / 42 / 24 | 0.028 |
| **A8: median {pred0, ×1.5, ×2} nếu pred0 > 100** | 12.54 | **10.94** | 96.93 | 171 / 97 / 74 | **0.018** |

A13 (300 ảnh test, dịch lưới cửa sổ ngang): offset 0 / 96 / 192 / 288 px → MAE 7.33 / 7.31 / 7.32 / 7.34 (p = 0.72 / 0.74 / 0.83). Độ lệch tương đối giữa các offset: trung vị 0.3%, p95 4.3%.

A8 theo nhóm GT trên test: GT ≤ 50 (741 ảnh) 4.96 → 4.79; 51–200 (393) 12.45 → 11.49, bias +3.7 → +2.5; > 200 (56) 95.0 → 88.5 nhưng bias −46.3 → −51.9. Bias toàn test +1.08 → +0.28. FSC-147-S gần như không bị ảnh hưởng (1 ảnh mỗi bản có pred0 > 100).

Nhận xét:
- **A8 là kết quả test tốt nhất của đồ án** (−0.73 MAE, −6.3%, p = 0.018), tốt hơn E7 (11.62) và E3 (11.57). Lấy median của 3 tỉ lệ thay vì tin một tỉ lệ: khi zoom giúp (vật nhỏ, ảnh đông) median nghiêng về ảnh phóng to; khi zoom làm đếm thừa thì median giữ gần pred0.
- Thận trọng: val chọn A7/E3 tốt hơn A8 (12.40 so với 12.54), nên nếu chọn **một** cấu hình duy nhất trên val giữa các họ thì sẽ là A7, không phải A8. Ba họ đều được báo trên test; hiệu chỉnh Bonferroni cho 3 phép so sánh, p của A8 thành 0.053. Báo cáo nên ghi A8 là "kết quả tốt nhất trong các họ đã định trước", kèm cảnh báo này.
- A7 (thêm tín hiệu bất đồng T2/T0) chọn δ = −0.2, gần như không lọc thêm (66 so với 67 ảnh đổi): tín hiệu prompt không giúp quyết định zoom.
- Nhóm GT > 200 vẫn đếm thiếu và còn thiếu hơn với A8; MAE nhóm này giảm nhờ một số ảnh đếm thừa lớn được kéo về.
- A13: số đếm gần như không phụ thuộc cách đặt lưới cửa sổ, khớp với E1 (stride 192 không giúp).

#### A15 — CARPK: đánh giá chéo miền + gate E7/E7b (notebook 09, 07/12/2026) ✅

Seed 42, fp32, Kaggle T4. Dữ liệu `huynhphucthinh/carpk-yolo` (459 ảnh test 1280×720, GT 2–188, TB 103.5 xe), prompt `cars`, cửa sổ 384 stride 384 như `test.py` nhánh CARPK. Output: `kaggle_outputs/09_A15_CARPK/`. Gate **không chọn lại trên CARPK**: E7 `attn>0.15` là cấu hình đã chọn trên val FSC-147; các ngưỡng khác chỉ để phân tích.

| Cấu hình | MAE | RMSE | bias | Tốt hơn / tệ hơn / hòa | Wilcoxon p |
|---|---:|---:|---:|---:|---:|
| Baseline (công bố 8.61 / 13.47) | **8.62** | **13.48** | −0.28 | | |
| E7 `attn>0.15` (chọn trên val FSC-147) | 8.02 | 11.85 | −0.95 | 152 / 277 / 30 | 0.048 |
| `attn>0.2` (phân tích) | 7.58 | 10.88 | −1.71 | 152 / 307 / 0 | 0.005 |
| `raw>0.015` (phân tích) | 7.04 | 10.24 | −2.27 | 148 / 274 / 37 | 0.61 |
| `raw>0.03` (phân tích) | 18.99 | 24.41 | −18.70 | | 7e-36 |

Nhận xét:
- **Tái lập khớp paper** (lệch 0.01 MAE / RMSE): ô CARPK ở bảng 5.1 đã điền.
- E7 giảm MAE 7% và RMSE 12%, p = 0.048 (sát ngưỡng). Nhưng **đa số ảnh tệ hơn nhẹ** (277 so với 152): gate chỉ cắt 0.65% tổng số đếm, kéo bias từ −0.28 xuống −0.95; MAE giảm nhờ một số ảnh đếm thừa nhiều được sửa mạnh. Không nên gọi là cải tiến rõ ràng, chỉ là "giữ được, có lợi nhỏ" khi chuyển miền.
- Gate attention thô lại cho thấy đánh đổi như E7b: ngưỡng nhỏ có lợi, từ `raw>0.025` trở lên đếm thiếu nặng (xe nhỏ nhìn từ drone có attention thô mỗi pixel thấp, giống ảnh đông ở E12).
- Cấu hình E7b chính (`img>0.2`, min-max toàn ảnh) chưa được tính trong notebook 09; không chạy lại vì không đổi kết luận.

#### A5 — Đánh giá chéo miền trên ảnh trái cây (notebook 16, 07/12/2026)

Split `val` của [Fruit Detection YOLO](https://www.kaggle.com/datasets/itsmeaman03/fruit-detection-yolo) có 134 ảnh, 9 lớp, 311 bounding box và 147 cặp ảnh–lớp có GT ≥ 1. Mỗi lượt suy luận dùng toàn bộ ảnh và tên lớp làm prompt. GT là số bounding box của lớp mục tiêu. Lần chạy tham chiếu dùng Kaggle T4 x2, seed 42, fp32, stride 384, chunk 4 và ảnh resize về chiều cao 384 px, giữ tỉ lệ.

| Chỉ số | Giá trị |
|---|---:|
| MAE / RMSE | 4.47 / 9.79 |
| Bias (dự đoán − GT) | +4.21 |
| Cặp đếm thừa | 120/147 (81.6%) |
| MAE nếu luôn đoán 1 quả | 1.12 |
| MAE lớp dứa | 24.39 |
| Tỉ trọng tổng sai số tuyệt đối của lớp dứa | 51.9% |
| MAE khi bỏ lớp dứa | 2.37 |

- **Lớp trùng với FSC-147:** train có `bananas`, `oranges`; val có `kiwis`, `peaches`; test có `apples`. `avocados`, `guavas`, `mangoes` và `pineapples` vắng mặt trong cả ba split.
- **Ca sai lớn nhất:** `mixed_14.jpg`, prompt `bananas`, GT 1, dự đoán 45.56. Đây là một trong 8 ảnh có nhiều lớp; ca này phù hợp với hiện tượng đếm vật nổi bật ngoài lớp được hỏi quan sát ở E6.
- **Giới hạn của tập đánh giá:** GT trung vị 1, với 107/147 cặp có GT bằng 1 hoặc 2; FSC-147 có ít nhất 7 vật thể được đánh dấu mỗi ảnh. Mốc luôn đoán 1 hưởng lợi từ phân bố này.

Để chạy lại, gắn bản v1 của `hongonthi/fscd-147` và `itsmeaman03/fruit-detection-yolo` trong Kaggle Input. Notebook đọc ảnh và nhãn từ `/kaggle/input`. Sanity check 30 ảnh FSC-147 test khớp baseline (độ lệch lớn nhất 0.0000).

Notebook: [16_A5_fruit_crossdomain.ipynb](notebooks/16_A5_fruit_crossdomain.ipynb). Output tại `/kaggle/working/results/A5/`; lưu bản tải về trong `kaggle_outputs/16_A5/`.

#### B1 — Fine-tune HSCM + Counter với backbone đóng băng (notebook 15, 06/12/2026)

Khởi tạo từ checkpoint paper và chỉ cập nhật `model.decoder` (HSCM + Counter). Cache đầu vào Decoder theo 512 crop cố định ở fp32, batch size 1, AdamW, learning rate 1e-5, seed 42. Fine-tune 3 epoch mỗi cấu hình với loss hồi quy density và trọng số RRC 0.01 hoặc 0.00.

Loại ảnh FSC-147-S v1/v2 khỏi tập train, nguồn mosaic và tập con 256 ảnh validation dùng để chọn checkpoint B1. Checkpoint paper có lịch sử huấn luyện riêng. Chọn theo MAE trên tập con validation, dùng RMSE để phân hạng khi hòa. Baseline của đồ án vẫn là checkpoint gốc.

| Ứng viên trên 256 ảnh chọn | MAE | RMSE |
|---|---:|---:|
| Checkpoint gốc (epoch 0) | 13.33 | **44.02** |
| B1 RRC = 0.01, epoch 1 | **12.90** | 45.37 |
| B1 RRC = 0.00, epoch 1 | 13.20 | 45.52 |

**Lượt chính có CSV** (`51f2c56a2ca0`) chọn RRC = 0.01 ở epoch 1. So với epoch 0, MAE trên tập chọn giảm 0.43 và RMSE tăng từ 44.02 lên 45.37. Val đầy đủ chứa 256 ảnh dùng để chọn checkpoint.

| Tập | n | MAE baseline → B1 | RMSE baseline → B1 | Tốt hơn / tệ hơn / hòa | Wilcoxon p |
|---|---:|---:|---:|---:|---:|
| FSC-147 val | 1286 | 13.80 → 14.33 | 58.92 → 63.04 | 630 / 654 / 2 | 0.405 |
| FSC-147 test | 1190 | 11.67 → 11.30 | 97.63 → 97.71 | 596 / 591 / 3 | 0.924 |
| FSC-147-S v1 | 196 | 4.69 → 3.35 | 8.06 → 6.19 | 149 / 46 / 1 | 1.07e-14 |
| FSC-147-S v2 | 230 | 5.99 → 4.28 | 10.55 → 8.34 | 181 / 48 / 1 | 5.82e-20 |

**Hai lượt cùng seed 42.** Lượt lặp có output trong notebook chọn RRC = 0.00 ở epoch 1 (MAE chọn 12.93, RMSE 45.42). Theo thứ tự lượt lặp / lượt chính, MAE S-v1 là **3.24 / 3.35**, S-v2 **4.12 / 4.28**, test **11.33 / 11.30** (Wilcoxon **p = 0.52 / 0.92**). Cả hai lượt giảm MAE trên FSC-147-S và có MAE val cao hơn checkpoint gốc. Train trên GPU không tái lập chính xác giữa hai lượt dù cùng seed và mã cấu hình. RRC được chọn có thể thay đổi giữa các lượt. Cần thêm seed để kiểm tra độ ổn định ngoài seed 42.

**Chẩn đoán từ lượt chính.** Các bảng dưới đây dùng CSV từng ảnh của lượt RRC = 0.01. Bias = dự đoán − GT. Đếm thiếu khi dự đoán < GT.

| Tập | MAE gốc → B1 | Bias gốc → B1 | Tỉ lệ đếm thiếu gốc → B1 trên FSC-147-S |
|---|---:|---:|---:|
| FSC-147 val | 13.80 → 14.33 | -4.86 → -7.60 | — |
| FSC-147 test | 11.67 → 11.30 | +1.08 → -0.49 | — |
| FSC-147-S v1 | 4.69 → 3.35 | +4.19 → +2.47 | 13.8% → 27.0% |
| FSC-147-S v2 | 5.99 → 4.28 | +5.59 → +3.64 | 11.7% → 23.5% |

Trên **1030 ảnh val ngoài tập chọn**, MAE 13.92 → 14.69, RMSE 62.07 → 66.71 và bias -5.23 → -7.93.

| Tập | Nhóm GT | n | MAE gốc → B1 | Bias gốc → B1 |
|---|---|---:|---:|---:|
| FSC-147 val | ≤10 | 149 | 2.54 → 2.15 | +2.21 → +1.80 |
| FSC-147 val | 11–50 | 751 | 4.35 → 3.97 | +1.95 → +1.14 |
| FSC-147 val | 51–200 | 313 | 13.99 → 14.44 | -0.92 → -3.93 |
| FSC-147 val | >200 | 73 | 133.22 → 145.35 | -106.15 → -132.45 |
| FSC-147 test | ≤10 | 60 | 1.06 → 1.05 | +0.23 → +0.09 |
| FSC-147 test | 11–50 | 681 | 5.30 → 4.80 | +3.52 → +2.99 |
| FSC-147 test | 51–200 | 393 | 12.45 → 12.24 | +3.73 → +2.83 |
| FSC-147 test | >200 | 56 | 95.03 → 94.71 | -46.31 → -66.73 |

Nhân đều dự đoán gốc ×0.7 cho MAE 3.33 / 4.20 trên S-v1/v2, so với 3.35 / 4.28 của B1 trong gói. Trên FSC-147 test, ×0.7 cho MAE 21.95, còn B1 là 11.30 (Wilcoxon p = 0.924 so với checkpoint gốc). Trên S-v1/v2, bias dương giảm và tỷ lệ đếm thiếu gần gấp đôi. Bias giảm ở mọi nhóm GT trên val/test và nhóm GT > 200 đếm thiếu sâu hơn. Các số này cho thấy B1 có xu hướng giảm số đếm. Một hệ số cố định ×0.7 cho kết quả rất khác trên test. Cần dự đoán từng ảnh của lượt RRC = 0.00 để kiểm tra trực tiếp cơ chế trên lượt hiển thị trong notebook, và cần thêm seed để đánh giá độ ổn định.

`ObjectCount` có khoảng 25% mẫu âm (prompt lớp khác, density bằng 0). Việc B2 đếm thiếu mạnh khi dùng mẫu âm là lý do nên kiểm tra giả thuyết này bằng ablation. Hai lượt B1 đều dùng 512 ảnh train, một crop cố định mỗi ảnh và 256 ảnh chọn checkpoint, với seed 42.

### Những điểm code gốc khác paper (cần nêu trong báo cáo)

- Paper ghi trích đặc trưng ở timestep **t = 1**, còn code dùng **t = 0** và không thêm nhiễu (`models/reg_model.py`). Vì vậy suy luận hoàn toàn tất định.
- Lệnh train trong README dùng weight decay **5e-5**, còn paper ghi **1e-4**.
- FSC-147-S có hai phiên bản: v1 (196 ảnh) và v2 (230 ảnh).
- Metric được in ra với nhãn "MSE" nhưng thực chất là RMSE.

---

## 6. Nhật ký thay đổi

Ghi mới nhất ở trên cùng: `ngày — người — việc đã làm — kết quả hoặc file liên quan`.

- **07/12/2026** — Quang Phúc — Đánh giá A5 trên 147 cặp ảnh–lớp; MAE 4.47, RMSE 9.79, bias +4.21.

- **07/12/2026** — Notebook 14 (kiểm tra B2 v2) chạy xong trên Kaggle T4: decoder B2 v2 đếm đúng trên ảnh train (tổng pred / tổng GT 1.00) nhưng 0.38 trên 60 ảnh val: không phải lệch đường train / đánh giá, phù hợp với lỗi tổng quát hóa sang ảnh/class chưa thấy. Sửa con số "đếm thiếu ~90%" thành tỉ lệ đo trên toàn val (0.38, toàn val 1286 ảnh, `sel_val_step1500.csv` notebook 12). Ghi rõ dataset checkpoint `hipinhththu/t2icount-ckpt` ở notebook 13, 14 và mục 8.6.

- **07/12/2026** — Notebook 08 (A7/A8/A13) chạy xong trên Kaggle T4; chạy `scripts/a7_a8_zoom.py`. A8 median đa tỉ lệ: test 11.67 → 10.94 (p = 0.018), tốt nhất trên test, nhưng val chọn A7 (= E3, test 11.50). A13 dịch lưới: không đổi.

- **07/12/2026** — Notebook 09 (A15 CARPK) chạy xong trên Kaggle T4 (lần đầu 08/09 lỗi ở ô 5b do Drive chặn tải checkpoint; vá ô 5b lấy checkpoint từ Kaggle dataset `hipinhththu/t2icount-ckpt`, kiểm md5). Baseline CARPK 8.62 / 13.48 khớp paper; gate E7 8.02 (p = 0.048), 277/459 ảnh tệ hơn. Notebook 08 chạy xong sau đó.

- **07/12/2026** — Bổ sung notebook 15 (B1). Dùng lượt RRC = 0.01 có CSV từng ảnh làm kết quả chính: MAE FSC-147-S v1/v2 3.35 / 4.28, test 11.30 (p = 0.924).

- **07/12/2026** — Notebook 13 (B3 v2) chạy xong trên Kaggle T4: val 14.43 / 17.36 / 15.68 (bước 0 / 400 / 800), đều tệ hơn baseline 13.80; chọn baseline, test không chạy. Không sụp số đếm như B2 v2 (trung vị pred / pred baseline 0.994), tệ đi chủ yếu ở ảnh GT > 300. Viết notebook 14 kiểm tra B2 v2.
- **07/12/2026** — Notebook 12 (B2 v2) chạy xong trên Kaggle T4: val 13.80 → 42.34 / 39.85 (bước 750 / 1500), số đếm class gần nghĩa 37.4 → 1.4–1.5; chọn lại checkpoint gốc, test không chạy. Vẫn đếm thiếu nhiều trên val (tổng pred / tổng GT 0.38) dù loss train cho thấy đã fit số đếm trên crop. Notebook 13: ô 5b lấy `best_model_paper.pth` từ Kaggle Input trước, vì link Drive bị chặn do quá lượt tải.

- **06/12/2026** — Notebook 10 (B2) và 11 (B3) chạy xong trên Kaggle T4, cả hai chọn lại baseline trên val nên test không chạy. B2: số đếm class gần nghĩa 37.4 → 1.2 nhưng val 13.80 → 45.25 (đếm thiếu). B3: train loss không giảm, val 14.43–15.65. Viết notebook 13 (B3 v2: B3 + cùng loss số đếm). Viết notebook 12 (B2 v2: thêm `lam_pos · |count − GT| / (GT + 1)` cho mẫu dương, `scripts/t2i_finetune.py`), smoke test local, xếp hàng Kaggle. Đẩy lại 08 (bản đã vá ô 5d) và 09; cả hai nằm QUEUED > 3.5 giờ nên hủy, đổi thứ tự: 12, 13 trước, 08, 09 sau.
- **06/12/2026** — Notebook 06 (A11 + A12) và 07 (E7b + A16) chạy xong trên Kaggle T4. A11: t = 1 tệ hơn nhẹ (test 11.82, p = 2e-6) → giữ t = 0. A12: blur σ=2 MAE 7.33 → 17.31, nhiễu σ=15 → 9.74; JPEG/sáng/tối/thu nhỏ không đổi có ý nghĩa. E7b/A16: không thắng E7, gate làm ảnh đông bị đếm thiếu. Viết và smoke test notebook 10 (B2) và 11 (B3), `scripts/t2i_finetune.py`; đẩy 08–11 lên Kaggle (chờ slot GPU). Ô 5d của notebook 06–11 lấy ảnh từ Kaggle dataset `hongonthi/fscd-147` vì link Drive bị giới hạn lượt tải.
- **05/12/2026** — Chạy notebook 05 (E7) trên Kaggle T4: khớp baseline 0.0 cả 4 tập. Chọn attn > 0.15 trên val; test 11.62 (p = 1e-9), S-v1 4.53, S-v2 5.71. Đối chứng nhân ×0.992 cho test 11.51 → lợi ích chủ yếu là cắt density nền. Thêm hình `e7_theta_curve.png`.
- **05/12/2026** — A6, A9, A10 (không cần GPU): A9 ngưỡng cosine 0.19 trên test; A6 bỏ 20% ảnh bất định nhất → lỗi tương đối 0.198 → 0.091; A10 thất bại (isotonic test 13.65). Pilot E7 local (293 ảnh): `sim_max` AUROC 0.94 val / 0.71 S-v1, gate pixel theo sim hại val, theo attn ≈ 0.2 hơi lợi. Push notebook 05 (E7) và 06 (A11 + A12), smoke test local trước khi push. Thêm `predict_maps`, `set_timestep` vào `scripts/t2i_eval.py` (t = 0 vẫn khớp baseline). Giải nén toàn bộ ảnh FSC-147 vào cache local.
- **05/12/2026** — Chạy notebook 04 (A4) trên Kaggle T4. Prompt đúng khớp baseline (lệch 0.0). Phát hiện pool class S-v1 có đồng nghĩa (people ↔ folks…) → lọc 73 ảnh near bằng `scripts/a4_clean.py`. Test: near tỉ lệ 1.00, far 0.006, p = 9e-136. Thêm 2 hình E6.
- **05/12/2026** — D4: demo Gradio `demo/app.py` (gradio 5.50). Ảnh upload được đưa về cao 384 như FSC-147. Đo trên RTX 4050 6 GB: fp32 0.62 s/ảnh; fp16 6 s/ảnh (VRAM 6.8 GB tràn sang RAM) và làm các lượt fp32 sau chậm tới 5.8 s, kể cả khi đã `empty_cache` → app tắt fp16 khi GPU < 8 GB.
- **05/12/2026** — D1: 11 hình ở `docs/figures/`. Density map chạy local (RTX 4050, fp32, `chunk=1`), 12 lượt khớp Kaggle (lệch ≤ 0.28). Phát hiện: phones `6894` bị đếm quân cờ vây (stride 192, T2); legos `7171` đếm chấm trên tấm đế; zoom ×2 làm model ngừng đếm táo ở `2219`.
- **05/12/2026** — Chạy lại notebook 01 trên Kaggle T4 (có bản vá fp16 (e)). fp32 khớp lần chạy 03/12 (lệch 0.0 mọi CSV, MAE test 11.57). fp16 có vá: 0/300 NaN, MAE 17.979 (fp32 17.978), nhanh 2.8×. Đã push notebook A4 (đang chạy).
- **04/12/2026** — Cập nhật 3 notebook trong `notebooks/`: ô 4 của 01, 02 đồng bộ với 00 (có bản vá fp16 (e), đọc/ghi UTF-8); thêm ô "Kết quả" dưới tiêu đề; bỏ các hướng dẫn kiểu debug. Logic fp32 không đổi.
- **04/12/2026** — Quyết định không làm notebook tổng hợp (adaptive zoom và T2 đều không có ý nghĩa thống kê). Thứ tự còn lại: A4 → D1 → D4 → D2/D3.
- **03/12/2026** — Sửa lỗi NaN fp16: nguyên nhân là `q @ kᵀ` tràn fp16 trong `Attention` của `models/decoder.py` (không phải U-Net). Thêm bản vá (e) vào ô 4 notebook 00. Kiểm chứng local trên 300 ảnh val: NaN 179 → 0, MAE 17.977 (fp32: 17.979); fp32 không đổi.
- **03/12/2026** — Thêm mục 8 (lịch sử phương pháp, nguồn cho báo cáo và slide).
- **03/12/2026** — Chạy notebook 02 (A2). T2 "a photo of a number of {cls}": test −0.31 MAE (p = 0.09), FSC-147-S tệ hơn có ý nghĩa (p < 0.01). Output local ở `kaggle_outputs/02_A2/`.
- **03/12/2026** — Chạy notebook 01 (A1 + A3). Test: MAE 11.67 → 11.57, không có ý nghĩa thống kê (p = 0.13). Stride 192 không giúp; fp16 bị NaN. Output giữ local ở `kaggle_outputs/01_A1_A3/`.
- **03/12/2026** — Viết notebook 02 (A2), so độc lập với baseline. Template có mask trỏ đúng token class trong câu; chỉ template + số ít (`inflect`), không dùng từ đồng nghĩa.
- **03/12/2026** — Viết notebook 01 (A1 + A3). Chọn cấu hình trên val bằng cách ghép offline từ CSV, test chạy một lần, kiểm định Wilcoxon so với baseline.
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

---

## 8. Lịch sử phương pháp — nguồn để viết báo cáo và slide

Mục này ghi lại **vì sao** làm từng thí nghiệm, làm **thế nào**, ra **kết quả gì** và rút ra **điều gì**, theo đúng thứ tự thời gian. Mục đích: sau này đọc README là đủ để viết báo cáo (D2) và slide (D3) mà không cần mở lại notebook. Mỗi khi xong một thí nghiệm mới, thêm một thẻ vào 8.4 và một dòng vào 8.3.

### 8.1 Hướng dẫn cho người (hoặc Claude) viết báo cáo / slide

1. **Nguồn số liệu chuẩn:** bảng ở [mục 5](#5-kết-quả). Mục 8 chỉ trích lại số chính; nếu lệch nhau thì tin mục 5 và sửa mục 8. Chép số y nguyên, giữ 2 chữ số thập phân, không tự làm tròn lại.
2. **Báo cáo kết quả theo test, không theo val.** Val chỉ để chọn cấu hình. Mỗi kết quả test phải đi kèm p-value Wilcoxon và số ảnh tốt lên / tệ đi. Nếu p ≥ 0.05 thì viết "không có ý nghĩa thống kê", không viết "cải thiện".
3. **Luôn ghi rõ FSC-147-S v1 (196 ảnh, bản trong paper) hay v2 (230 ảnh, bản README repo).**
4. **Kết quả âm tính là kết quả.** Trình bày theo khung: giả thuyết → thiết kế → kết quả → vì sao không như kỳ vọng → bài học. Không giấu, không làm nhẹ.
5. **Không bịa hình hay số.** Hình phải vẽ từ file liệt kê trong mục "Hình gợi ý" của từng thẻ. CSV từng ảnh có các cột `name, prompt, gt, pred, abs_err, H, W, padded, sec`.
6. **Vị trí dữ liệu:** `results/baseline/` có trên GitHub; `kaggle_outputs/<NN_mã>/` **chỉ có ở máy local** (không commit). Nếu làm việc trên bản clone mới thì phải tải lại output Kaggle (xem 8.6).
7. Thuật ngữ: giữ tiếng Anh cho thuật ngữ kỹ thuật (density map, prompt, stride, TTA, autocast…), kèm giải thích tiếng Việt lần đầu xuất hiện.

### 8.2 Mạch câu chuyện của đồ án

1. **Bài toán:** đếm vật thể zero-shot theo text (class-agnostic counting). Cho ảnh và tên class, mô hình xuất density map; tổng density map là số lượng.
2. **Mô hình gốc T2ICount (CVPR 2025):** dùng Stable Diffusion v1.5 làm backbone trích đặc trưng (một bước denoise ở t = 0), module HSCM gộp đặc trưng nhiều tầng, Decoder có attention ảnh–text, Regressor xuất density map. Ảnh lớn được cắt thành cửa sổ 384×384.
3. **Bước 1 — Tái lập (E0):** chạy checkpoint chính thức trên Kaggle T4. Khớp số công bố (lệch ≤ 0.09 MAE). Phải vá 7 chỗ tương thích thư viện (mục 4).
4. **Bước 2 — Phân tích lỗi baseline:** 4 kiểu lỗi (mục 5.2): ảnh rất đông bị đếm thiếu; vài ảnh bỏ sót / đếm nhầm vật thể; ảnh ít vật thể bị đếm thừa; ảnh rộng phải chia nhiều cửa sổ.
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

### 8.3 Dòng thời gian

| Mã | Ngày | Phương pháp | Kết quả trên test (MAE baseline 11.67) | Kết luận | Notebook → output |
|---|---|---|---|---|---|
| E0 | 02–03/12 | Tái lập baseline | 11.67 (công bố 11.76) | ✅ tái lập được | `notebooks/00_setup_reproduce_baseline.ipynb` → `results/baseline/` |
| E1 | 03/12 | A1: stride chồng lấn 256 / 192 | Đóng góp −0.006 | ❌ không hiệu quả | `notebooks/01_A1_A3_stride_tta.ipynb` → `kaggle_outputs/01_A1_A3/` |
| E2 | 03/12 | A3: TTA lật ngang | Chỉ đo trên val: −0.12 | ❌ lợi rất nhỏ, tốn 2× | như E1 |
| E3 | 03/12 | A3: adaptive zoom ×2 khi `pred0 > 200` (+ stride 192) | 11.57 (p = 0.13) | ⚠️ val tốt, test không chuyển được | như E1 |
| E4 | 03/12 | A3: fp16 (autocast) + sửa NaN | Chỉ đo 300 ảnh val: NaN 179 → 0 sau bản vá; trên T4 MAE 17.979 so với 17.978 (fp32), nhanh 2.8× | ✅ sửa xong, đã kiểm trên T4 (05/12) | như E1; kiểm chứng local (RTX 4050) và Kaggle T4 |
| E5 | 03/12 | A2: prompt template / ensemble | T2: 11.36 (p = 0.09); FSC-147-S tệ hơn có ý nghĩa | ❌ đánh đổi ảnh thưa – ảnh đông | `notebooks/02_A2_prompt_ensemble.ipynb` → `kaggle_outputs/02_A2/` |
| E6 | 04–05/12 | A4: prompt sai class (near / random / far) | Phân tích, không có MAE. Near đếm như prompt đúng (tỉ lệ 1.00), far bị loại (0.006), p = 9e-136; FSC-147-S: prompt sai gần như không giảm số đếm | 🔍 mô hình không phân biệt class gần nghĩa; ảnh ít vật thì đếm vật nổi bật | `notebooks/04_A4_text_sensitivity.ipynb` → `kaggle_outputs/04_A4/` + `scripts/a4_clean.py`, `scripts/a9_semantic_distance.py` (A9) |
| E7 | 05/12 | A14: gate density bằng sim map / cross-attention của model | 11.62 (p = 1e-9); S-v1 4.53, S-v2 5.71 (p < 1e-11) | ⚠️ có ý nghĩa thống kê nhưng rất nhỏ; chỉ cắt density nền, không sửa đếm vật nổi bật |  `notebooks/05_E7_signal_gating.ipynb` → `kaggle_outputs/05_E7/`; pilot `scripts/e7_pilot.py` |
| E8 | 05/12 | A6: độ bất đồng giữa template làm điểm bất định | Phân tích, không đổi MAE. Bỏ 20% ảnh bất định nhất: lỗi tương đối 0.198 → 0.091 | 🔍 bắt được lỗi do prompt, không bắt được lỗi mọi template cùng mắc | `scripts/a6_prompt_disagreement.py` (CSV của E5) |
| E9 | 05/12 | A10: hiệu chỉnh số đếm hậu kỳ (scale / isotonic) | Scale: a = 1.00 (không đổi); isotonic 13.65 (tệ hơn) | ❌ bias theo GT, không theo pred | `scripts/a10_calibration.py` |
| E10 | 05–06/12 | A11: timestep t = 1 (như paper) | 11.82 (p = 2e-6); có nhiễu 11.84 | ❌ tệ hơn nhẹ; giữ t = 0 như code | `notebooks/06_A11_A12_robustness_timestep.ipynb` → `kaggle_outputs/06_A11_A12/` |
| E11 | 05–06/12 | A12: độ bền với nhiễu ảnh (300 ảnh test) | Sạch 7.33; blur 17.31, nhiễu σ15 9.74 (p < 1e-6); JPEG, sáng/tối, thu nhỏ: không đổi có ý nghĩa | 🔍 giòn với blur và nhiễu, bền với phần còn lại | như E10 |
| E12 | 05–06/12 | A14b/E7b: gate attention thô + tập chọn có mẫu âm; A16: trừ density prompt chung | E7b 11.70 (tệ hơn), S-v1 4.37; A16 14.54, S-v1 3.70 | ❌ không thắng E7; ảnh đông bị đếm thiếu | `notebooks/07_E7b_A16_raw_attn_contrast.ipynb` → `kaggle_outputs/07_E7b_A16/`; pilot `scripts/e7b_pilot.py` |
| E13 | 06–07/12 | A7/A8: zoom có điều kiện / median đa tỉ lệ; A13: dịch lưới cửa sổ | A8 10.94 (p = 0.018); A7 11.50 (p = 0.028); A13 7.31–7.34 (p > 0.7) | ✅ A8 tốt nhất trên test, nhưng val chọn A7; A13 không đổi | `notebooks/08_A7_A8_A13_zoom_offset.ipynb` + `scripts/a7_a8_zoom.py` → `kaggle_outputs/08_A7_A8_A13/` |
| E14 | 06–07/12 | A15: CARPK (chéo miền) + gate E7 | Baseline 8.62 / 13.48 (paper 8.61 / 13.47); E7 8.02 (p = 0.048), 277/459 ảnh tệ hơn | ✅ tái lập khớp; gate lợi nhỏ, không rõ ràng | `notebooks/09_A15_CARPK.ipynb` → `kaggle_outputs/09_A15_CARPK/` |
| E15 | 06/12 | B2: fine-tune decoder với hard negative | Không chạy test (chọn checkpoint gốc): val 13.80 → 45.25; số đếm class gần nghĩa 37.4 → 1.2 | ❌ chặn được class gần nghĩa nhưng đếm thiếu khắp nơi | `notebooks/10_B2_hard_negative_decoder.ipynb` → `kaggle_outputs/10_B2/`; code `scripts/t2i_finetune.py` |
| E16 | 06/12 | B3: prompt tuning (CoOp) | Không chạy test (chọn baseline): val 14.43–15.65 | ❌ train loss không giảm | `notebooks/11_B3_prompt_tuning.ipynb` → `kaggle_outputs/11_B3/` |
| E17 | 06–07/12 | B2 v2: B2 + loss số đếm cho mẫu dương | Không chạy test (chọn checkpoint gốc): val 13.80 → 39.85; số đếm class gần nghĩa 37.4 → 1.5 | ❌ vẫn đếm thiếu trên val (pred / GT toàn val 0.38) dù fit số đếm trên crop train | `notebooks/12_B2v2_count_loss.ipynb` → `kaggle_outputs/12_B2v2/` |
| E18 | 06–07/12 | B3 v2: prompt tuning với loss số đếm | Không chạy test (chọn baseline): val 14.43 / 17.36 / 15.68 (bước 0 / 400 / 800) | ❌ ảnh đông bị đếm thiếu thêm; không sụp số đếm như B2 v2 | `notebooks/13_B3v2_prompt_count_loss.ipynb` → `kaggle_outputs/13_B3v2/` |
| E19 | 06/12 | B1: fine-tune HSCM + Counter, đóng băng backbone | Lượt có CSV: FSC-147-S v1/v2 3.35 / 4.28, test 11.30 (p = 0.924) | ✅ trên FSC-147-S, chưa có ý nghĩa trên test | `notebooks/15_B1_frozen_backbone.ipynb` → `kaggle_outputs/15_B1/` |
| E20 | 07/12 | A5: đánh giá chéo miền trên tập trái cây | Fruit Detection YOLO val: MAE 4.47, RMSE 9.79, bias +4.21 | 🔍 đếm thừa ở 120/147 cặp | `notebooks/16_A5_fruit_crossdomain.ipynb` → `kaggle_outputs/16_A5/` |
| E21 | 07/12 | Kiểm tra B2 v2: đường train vs đường đánh giá | Không chạy test (chẩn đoán): pred / GT trên ảnh train 1.00, trên 60 ảnh val 0.38 | ✅ không phải lệch train / đánh giá; phù hợp với lỗi tổng quát hóa sang ảnh/class chưa thấy | `notebooks/14_diag_B2v2.ipynb` → `kaggle_outputs/14_diag_B2v2/` |

### 8.4 Thẻ thí nghiệm

#### E0 — Tái lập baseline

- **Mục tiêu:** có baseline do nhóm tự chạy để mọi cải tiến so cùng môi trường; kiểm tra paper có tái lập được không.
- **Thiết lập:** checkpoint `best_model_paper.pth`, SD v1.5, stride 384, fp32, `chunk=4`, seed 42. Kaggle T4, torch 2.11 + cu130, transformers 4.57.6. ~1.02 s/ảnh, VRAM đỉnh 5.5 GB. Toàn bộ 4 tập mất ~49 phút.
- **Vấn đề kỹ thuật đã gặp** (chi tiết ở [mục 4](#4-cách-chạy)):
  - Lần chạy đầu vô tình dùng CPU (`torch+cpu`).
  - transformers 5.x bỏ `CLIPTextTransformer`.
  - 4 import lỗi thời (`rank_zero_only`, `taming`, `clip`, `_expand_mask`).
  - Thư mục `datasets/` của repo bị gói HuggingFace `datasets` che tên.
  - torch ≥ 2.6 mặc định `weights_only=True` khi load checkpoint.
- **Kết quả:** val 13.80 / 58.92; test 11.67 / 97.63; S-v1 4.69 / 8.06; S-v2 5.99 / 10.55 (MAE / RMSE). Lệch số công bố tối đa 0.09 MAE.
- **Phát hiện khi đọc code** (khác paper): code dùng t = 0, paper ghi t = 1; weight decay 5e-5 so với 1e-4; nhãn "MSE" thực chất là RMSE; FSC-147-S có 2 phiên bản.
- **Phân tích lỗi:** mục 5.2. Đây là căn cứ chọn E1–E5.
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

- **Động lực (mục 5.2):** ảnh GT > 500 bị đếm thiếu nặng (bias −267 trên val, −413 trên test). Lúc train, ảnh được rescale ngẫu nhiên ×[1, 2] (density chia cho scale², nên tổng không đổi); lúc test thì không → vật thể nhỏ trong ảnh đông có thể nhỏ hơn mức mô hình quen.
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
  | **fp16 có vá, Kaggle T4** (chạy lại notebook 01, 05/12) | **0** | **17.979** (fp32: 17.978) |

  fp16 có vá lệch fp32 trung bình 0.016, tối đa 0.36 mỗi ảnh. Trên các ảnh từng NaN, lệch tối đa 0.22.
- **Tốc độ (Kaggle T4, 05/12, có vá):** trung vị 0.369 s/ảnh so với 1.033 s (fp32), **nhanh 2.8×**; VRAM đỉnh 8.0 GB. Lệch fp32 trung bình 0.017, tối đa 0.29 mỗi ảnh. Các lượt fp32 khác của notebook 01 khớp lần chạy 03/12 (lệch 0.0 mọi CSV), cấu hình chọn và MAE test 11.57 giữ nguyên. Nguồn: `kaggle_outputs/01_A1_A3/fp16_check.json`.
- **Máy local:** trên RTX 4050 6 GB, fp16 *chậm hơn* fp32 (6.5 s so với 0.57 s mỗi ảnh) vì autocast giữ thêm bản trọng số fp16, VRAM đỉnh 6.6 GB vượt 6 GB nên tràn sang RAM. Đây là giới hạn của máy local, không phải của bản vá. Số 2.6× (bản không vá, 03/12) và 2.8× (bản có vá, 05/12) đều đo trên T4 16 GB.
- **Hình đã có:** `docs/figures/e4_seagulls_fp16.png` (seagulls `190`: density map fp32 và fp16 có vá gần như trùng). **Lưu ý:** CSV fp16 *không vá* (03/12) đã bị ghi đè bởi lần chạy lại 05/12, nên không vẽ lại được bảng NaN theo class; dùng số đã ghi ở trên (seagulls 36/37, flamingos 34/35, birds 49/57, pills 0/3).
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

- **Động lực:** E5 cho thấy đổi cách viết prompt làm ảnh ít vật bị đếm ảo nặng; FSC-147-S bị đếm thừa ở 86–88% ảnh (mục 5.2). Câu hỏi: mô hình có thật sự "nghe" tên class không?
- **Thiết kế:** đưa tên class **không có trong ảnh**; hiểu đúng thì phải đếm ≈ 0. Ba cách chọn class sai: near / far (gần / xa nhất theo cosine của `text_feat`, tức embedding text *của chính model*), random. Thêm T2 × random để nối E5. Chạy trên FSC-147 test (1190) và FSC-147-S v1 (196). Đây là phân tích, không chọn cấu hình nên không dùng val.
- **Chi phí:** 4 lượt × 2 tập ≈ 1.6 giờ T4.
- **Sự cố và cách xử lý:** xem `neg_pairs.csv` thì thấy pool S-v1 có đồng nghĩa / bao hàm (people ↔ folks, rose ↔ flowers, cakes ↔ cupcakes), làm 73/196 ảnh lượt near thực chất là prompt đúng. Lọc bỏ các cặp này khi phân tích (`scripts/a4_clean.py`), không chạy lại. Bài học: chọn class "sai" bằng embedding cần kiểm tra bằng mắt.
- **Kết quả chính** (chi tiết ở 5.3):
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

- **Động lực:** kiểm tra thông điệp "mô hình giòn" (8.2) với các biến đổi ảnh thường gặp, ngoài độ phân giải và prompt.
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
- **Hình đã có:** Phần đối chiếu hiện trình bày bằng bảng trong mục 5.3.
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

### 8.5 Giao thức đánh giá chung (dùng cho phần Phương pháp của báo cáo)

- **Chọn trên val, test chạy một lần.** Mọi siêu tham số (stride, scale, τ, template, cách gộp) chọn theo MAE val. Test và FSC-147-S chỉ chạy một lần với cấu hình đã chọn.
- **So với baseline nhóm tự chạy,** cùng môi trường, ở mức từng ảnh.
- **Kiểm định Wilcoxon signed-rank** (kiểm định cặp, phi tham số) trên `abs_err` từng ảnh, kèm số ảnh tốt lên / tệ đi. Chọn Wilcoxon vì sai số lệch rất nặng (vài ảnh đông chi phối MAE/RMSE), nên không giả định phân phối chuẩn.
- **Kiểm tra trước mỗi thí nghiệm:** cấu hình mặc định qua code mới phải khớp baseline trên 30 ảnh (đã đạt lệch 0.0 ở cả notebook 01 và 02).
- **Ghép offline:** vì suy luận tất định (t = 0, không nhiễu, cuDNN deterministic) và số đếm là tổng density map (tuyến tính), nhiều cấu hình được tính từ CSV mà không chạy lại GPU. Mỗi lần dùng đều có kiểm tra khớp với chạy thật.
- **Môi trường:** Kaggle T4 16 GB, seed 42, `chunk=4`. Thời gian ghi trong cột `sec` của CSV và `summary.json`.

### 8.6 Lấy lại dữ liệu khi làm việc trên máy khác

- `results/baseline/` có sẵn trên GitHub.
- Checkpoint `best_model_paper.pth` (bản công bố của tác giả): gắn Kaggle dataset `hipinhththu/t2icount-ckpt` làm Input. Ô 5b của notebook 13, 14 lấy file từ Kaggle Input trước, không có mới tải từ Google Drive (link Drive hay bị chặn do quá lượt tải).
- Output các notebook khác tải bằng Kaggle CLI:
  `kaggle kernels output ductran696/<tên-notebook> -p kaggle_outputs/<NN_mã>`.
  Trên Windows cần đặt `PYTHONUTF8=1` (tránh lỗi encoding làm file log rỗng). Nếu token không nằm ở `~/.kaggle/` thì đặt thêm `KAGGLE_CONFIG_DIR`.
- Sau khi tải: giữ file log và nội dung `results/<mã>/`, xóa bản clone `T2ICount/`, `t2i_eval.py`, `__pycache__`.

### 8.7 Khung báo cáo và slide gợi ý

**Báo cáo:**
1. Giới thiệu: bài toán, động lực, đóng góp.
2. Nghiên cứu liên quan: class-agnostic counting, text-guided counting, diffusion features.
3. Phương pháp T2ICount: tóm tắt kiến trúc (8.2 ý 2).
4. Tái lập: môi trường, vấn đề tương thích, kết quả (E0), khác biệt code – paper.
5. Phân tích lỗi baseline (5.2).
6. Các hướng cải tiến: mỗi hướng một tiểu mục theo thẻ E1–E5 và E19/B1 (động lực → phương pháp → kết quả → phân tích).
7. Phân tích độ nhạy với text (E6 + A9): thiết kế class sai near / random / far, kết quả, ngưỡng cosine ≈ 0.19, lỗi chọn cặp đồng nghĩa và cách xử lý. Độ bất đồng giữa template làm tín hiệu tin cậy (E8). Hiệu chỉnh hậu kỳ thất bại (E9).
8. Giao thức đánh giá (8.5).
9. Thảo luận: thông điệp chính (8.2 ý 7), hạn chế (overfit val, kích thước val nhỏ ở ảnh đông, B1 mới chạy một seed, FSC-147 một class mỗi ảnh).
10. Kết luận và hướng phát triển (đánh giá B1 với nhiều seed, C, cơ chế chống đếm ảo).

**Slide (~12–15 trang):**
1. Tiêu đề.
2. Bài toán.
3. Kiến trúc T2ICount.
4. Tái lập: bảng khớp số.
5. Phân tích lỗi: 4 kiểu lỗi.
6. Tổng quan 6 thí nghiệm (bảng 8.3).
7. E3 adaptive zoom: ý tưởng + đối chứng ảnh thưa.
8. E3: vì sao val không chuyển sang test.
9. E5 prompt: mask template + bảng kết quả.
10. E5: ví dụ "a number of" gây đếm ảo.
11. E4 fp16: tràn số và bản vá.
12. E6 prompt sai: near / far (`e6_neg_types.png`) + ví dụ táo / cà chua (`e6_wrong_prompt.png`) + ngưỡng cosine (`e6_ratio_vs_sim.png`); E8 risk–coverage (`e5_risk_coverage.png`).
13. Bảng tổng kết test + p-value.
14. Bài học và hướng phát triển.
15. Demo.
