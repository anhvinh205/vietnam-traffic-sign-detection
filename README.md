# vn-traffic-sign-detection

Hệ thống phát hiện và nhận diện biển báo giao thông Việt Nam (YOLO26, biến thể P2 cho vật thể nhỏ, SAHI) và chuẩn hóa cảnh báo theo QCVN 41:2024/BGTVT.

## Cấu trúc thư mục

```text
vn-traffic-sign-detection/
├── configs/                  # Cấu hình dataset YAML, SAHI & ánh xạ QCVN 41:2024/BGTVT
├── data/                     # Dữ liệu local (đã chặn trong .gitignore)
│   ├── raw/                  # Dữ liệu gốc từ Kaggle / Zenodo
│   ├── processed/            # Dữ liệu đã lọc trùng & chia split cố định
│   └── demo_samples/         # Video dashcam & ảnh kiểm thử thực tế
├── models/                   # Trọng số .pt / .onnx (đã chặn trong .gitignore)
├── src/                      # Detector, SAHI, Temporal smoothing, QCVN mapper, Visualizer
├── eval/                     # Audit dataset, COCO size metrics, Error analysis & Ablation
├── notebooks/                # EDA/split, train Colab Pro, biểu đồ Ablation
├── app/                      # Streamlit dashboard (Standard vs SAHI)
├── assets/                   # Icon biển báo, sơ đồ kiến trúc
└── outputs/                  # Biểu đồ (figures/) & video dự phòng (videos/)
```

## Chuẩn bị và kiểm tra dữ liệu

Chạy tại thư mục gốc với Python 3.10 trở lên và các thư viện trong `requirements.txt`.

```powershell
python eval/audit_dataset.py
python eval/verify_dataset.py
```

Lệnh đầu dựng dữ liệu từ `data/raw/` vào thư mục tạm. Sau khi cả hai bộ qua kiểm tra, chương trình chuyển bản cũ vào `data/backups/<thời điểm>/` và xuất bản mới vào `data/processed/`. Lệnh thứ hai đọc lại ảnh, nhãn YOLO, COCO và danh sách chia tập trên đĩa. Các báo cáo nằm trong `outputs/figures/audit_summary.json` và `outputs/figures/split_verification.json`.

### Quy tắc làm sạch

- `configs/*_label_fixes.csv` ghi các sửa đổi theo tên ảnh, split gốc, mã annotation và mã lớp **gốc**. Trong `academic`, mã annotation chỉ duy nhất trong từng split.
- `configs/academic_additions.csv` lưu các biển bổ sung theo tọa độ pixel COCO `x, y, w, h`. Hai cột đầu của box là góc trên trái. Mã lớp YOLO và COCO xuất ra bắt đầu từ 0.
- `configs/*_quarantine.csv` liệt kê các ảnh tạm loại khỏi cả ba tập do biển mờ, bị che hoặc còn mâu thuẫn. Ảnh gốc vẫn nằm trong `data/raw/`.
- Các bản sao trùng nội dung và các cặp đã kiểm tra tại `configs/reviewed_image_pairs.csv` dùng chung một ảnh đại diện. Chương trình gom nhãn từ các bản sao trước khi gộp box. Với hai bộ hiện tại, các cặp cùng lớp có IoU từ 0,40 đã được rà soát để gộp bằng trung vị tọa độ. Cặp khác lớp đạt ngưỡng sẽ dừng quá trình xuất để kiểm tra.

### Chia tập và sử dụng

Mục tiêu theo số ảnh là 70% train, 15% val, 15% test. Mỗi cảnh trong `configs/academic_scene_groups.csv`, tiền tố video và mỗi `street_id` của Zalo nằm trọn trong một tập. Các nhóm còn được nối khi khoảng cách dHash ≤ 5, pHash ≤ 6 hoặc tương quan ảnh thu nhỏ trên 0,92 với academic và 0,95 với Zalo. Tỷ lệ có thể lệch nhẹ do giữ nguyên nhóm. Mỗi tập phải có đủ lớp.

Mỗi bộ trong `data/processed/` có `split_manifest.csv` ghi ảnh thuộc tập nào, `image_audit.csv` ghi quyết định cho mọi ảnh gốc và `merged_boxes.csv` ghi các box được gộp. Dùng `configs/data_academic.yaml` và `configs/data_zalo_7cls.yaml` cho hai bài toán riêng. Chọn mô hình bằng val và giữ test cho đánh giá cuối. Khi đổi split, cần huấn luyện lại từ checkpoint chưa học bộ cũ để tránh ảnh test mới đã có trong train cũ.
