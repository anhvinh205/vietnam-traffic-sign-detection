# Kiểm tra dữ liệu sau khi chia tập

Bản chia tập thay thế phiên bản được lưu tại [data/backups/20261224_014342_137939](../../data/backups/20261224_014342_137939/). Ảnh gốc và annotation gốc trong `data/raw/` được giữ nguyên.

## Kết quả

| Bộ | Tập | Ảnh | Tỷ lệ ảnh | Box | Số lớp | Nhóm độc lập theo quy tắc chia |
|---|---|---:|---:|---:|---:|---:|
| academic | train | 1801 | 70.02% | 2855 | 23 | 80 |
| academic | val | 382 | 14.85% | 612 | 23 | 27 |
| academic | test | 389 | 15.12% | 611 | 23 | 27 |
| zalo2020 | train | 3101 | 69.83% | 6230 | 7 | 23 |
| zalo2020 | val | 673 | 15.15% | 1340 | 7 | 6 |
| zalo2020 | test | 667 | 15.02% | 1350 | 7 | 9 |

## Đối soát nhãn và ảnh

- **Academic** có 2.604 ảnh gốc, loại 9 bản sao và tạm giữ ngoài tập 23 ảnh. Từ 3.835 box gốc, thêm 343 box trên 229 ảnh, loại 36 box theo bảng sửa, tạm giữ 56 box và giảm 8 box sau gộp. Còn 4.078 box. Có 45 lần đổi lớp. Các biển xe tải thân liền ngoài phạm vi 23 lớp được bỏ khỏi nhãn, vẫn giữ biển hợp lệ cùng ảnh.
- **Zalo 2020** có 4.500 ảnh gốc, loại 38 bản sao, tạm giữ 18 ảnh và bỏ 3 ảnh không còn biển hợp lệ. Từ 11.000 box gốc, loại 4 box theo bảng sửa, tạm giữ 91 box và giảm 1.985 box sau gộp. Còn 8.920 box. Trong 43 lần đổi lớp, 2 lần thuộc ảnh sau đó được cách ly.
- Số box giảm sau gộp tính riêng với các quyết định xóa box trong bảng sửa. Nhãn từ những bản sao được gom trước khi loại trùng. 35 ảnh trùng MD5 và 12 bản sao khác mã hóa đã được loại khỏi hai bộ.
- Không phát hiện file ảnh trùng, nhãn YOLO trùng, box ngoài ảnh, khác biệt tọa độ YOLO và COCO trên 0,001 pixel, hoặc lớp bị thiếu ở bất kỳ tập nào.

## Kiểm tra rò rỉ

Áp dụng cùng bảng phân cảnh cho cả bản cũ và mới, số cảnh academic có mặt ở nhiều tập giảm từ 59/137 xuống 0/137. Sau khi nối thêm các cảnh tương tự còn 134 nhóm để chia tập. Mỗi tiền tố video và mỗi tuyến trong 38 tuyến Zalo chỉ xuất hiện ở một tập.

| Bộ | Cặp tập | dHash nhỏ nhất | pHash nhỏ nhất | Tương quan lớn nhất |
|---|---|---:|---:|---:|
| academic | train / val | 8 | 10 | 0.8862 |
| academic | train / test | 10 | 12 | 0.8526 |
| academic | val / test | 12 | 14 | 0.8572 |
| zalo2020 | train / val | 6 | 10 | 0.8718 |
| zalo2020 | train / test | 6 | 10 | 0.9111 |
| zalo2020 | val / test | 9 | 12 | 0.8956 |

Ngưỡng nối nhóm là dHash ≤ 5, pHash ≤ 6 hoặc tương quan ảnh xám thu nhỏ cao hơn 0,92 với academic và 0,95 với Zalo. Các phép kiểm tra này có thể bỏ sót cảnh thay đổi góc nhìn lớn hoặc biển nhỏ chưa được gắn nhãn. Các ảnh khó phân loại nằm trong [danh sách academic](../../configs/academic_quarantine.csv) và [danh sách Zalo](../../configs/zalo2020_quarantine.csv).

## Phân bố theo lớp

Mỗi ô ghi **số box / số nhóm chứa lớp**. Số nhóm giúp đánh giá độ đa dạng của mẫu. Nhiều frame trong cùng cảnh có thể cùng mô tả một biển. Đặc biệt, lớp STOP trong test chỉ có 7 box thuộc một nhóm, nên kết quả riêng lớp này có độ bất định cao. Khi đánh giá, dùng mô hình chưa học các ảnh test mới trong lần huấn luyện trước.

### academic

| ID YOLO | Lớp | Train | Val | Test |
|---:|---|---:|---:|---:|
| 0 | I.434a_Bus_station | 133 / 4 | 9 / 2 | 15 / 1 |
| 1 | W.201a_Dangerous_turn_left | 106 / 10 | 17 / 1 | 22 / 4 |
| 2 | W.201b_Dangerous_turn_right | 88 / 7 | 33 / 3 | 22 / 1 |
| 3 | P.124a_No_U_turn | 81 / 5 | 18 / 1 | 14 / 1 |
| 4 | P.102_No_entry | 147 / 9 | 25 / 4 | 46 / 2 |
| 5 | P.108a_No_semi_trailer | 38 / 1 | 35 / 1 | 12 / 1 |
| 6 | P.123a_No_left_turn | 91 / 4 | 17 / 1 | 16 / 1 |
| 7 | P.131a_No_parking | 137 / 6 | 39 / 4 | 27 / 1 |
| 8 | P.123b_No_right_turn | 96 / 5 | 14 / 2 | 28 / 1 |
| 9 | P.130_No_stopping | 252 / 15 | 55 / 5 | 48 / 5 |
| 10 | R.302a_Keep_right | 140 / 7 | 20 / 3 | 46 / 2 |
| 11 | W.224_Pedestrian_crossing | 145 / 14 | 33 / 4 | 27 / 4 |
| 12 | R.303_Roundabout | 79 / 5 | 17 / 3 | 16 / 2 |
| 13 | W.245a_Slow_down | 195 / 10 | 36 / 3 | 61 / 2 |
| 14 | P.127_Speed_limit_40 | 116 / 6 | 26 / 4 | 17 / 3 |
| 15 | P.127_Speed_limit_50 | 136 / 2 | 31 / 2 | 28 / 2 |
| 16 | P.127_Speed_limit_60 | 336 / 4 | 44 / 2 | 46 / 4 |
| 17 | R.122_Stop | 84 / 3 | 29 / 1 | 7 / 1 |
| 18 | W.209_Traffic_light | 68 / 3 | 20 / 1 | 18 / 1 |
| 19 | P.115_Weight_limit | 72 / 2 | 28 / 1 | 27 / 1 |
| 20 | W.207a_Minor_road_both | 69 / 6 | 14 / 1 | 17 / 2 |
| 21 | W.207c_Minor_road_left | 74 / 5 | 15 / 2 | 17 / 2 |
| 22 | W.207b_Minor_road_right | 172 / 24 | 37 / 4 | 34 / 6 |

[Manifest academic](../../data/processed/academic/split_manifest.csv) có SHA-256 `fb7744febf85ce07171705f8c5cbbbfbfd5b6586b27e4e7220a4abf08526ee24`.

### zalo2020

| ID YOLO | Lớp | Train | Val | Test |
|---:|---|---:|---:|---:|
| 0 | P.102_Cam_nguoc_chieu | 769 / 18 | 153 / 6 | 193 / 8 |
| 1 | Cam_dung_va_do | 1365 / 23 | 299 / 6 | 268 / 8 |
| 2 | Cam_re | 332 / 20 | 67 / 6 | 77 / 7 |
| 3 | P.127_Gioi_han_toc_do | 602 / 12 | 105 / 3 | 84 / 4 |
| 4 | Cam_con_lai | 1005 / 22 | 183 / 6 | 304 / 7 |
| 5 | Nguy_hiem | 1605 / 22 | 395 / 6 | 300 / 8 |
| 6 | Hieu_lenh | 552 / 16 | 138 / 5 | 124 / 7 |

[Manifest zalo2020](../../data/processed/zalo2020/split_manifest.csv) có SHA-256 `cb008b6c13e27a58ddc5a7aa3501f8e6592cf8b7b08dc4ee9bc13b95881efe68`.
