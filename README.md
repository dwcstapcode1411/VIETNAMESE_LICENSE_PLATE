# 🚗 Nhận Diện Biển Số Xe Việt Nam

Hệ thống nhận diện và đọc biển số xe Việt Nam sử dụng **Computer Vision** và **Machine Learning** thuần túy (không dùng deep learning), cho phép xử lý cả ảnh tĩnh lẫn video trực tiếp.

---

## 📋 Mục lục

- [Tổng quan](#-tổng-quan)
- [Kiến trúc pipeline](#-kiến-trúc-pipeline)
- [Cấu trúc dự án](#-cấu-trúc-dự-án)
- [Yêu cầu hệ thống](#-yêu-cầu-hệ-thống)
- [Cài đặt](#-cài-đặt)
- [Hướng dẫn sử dụng](#-hướng-dẫn-sử-dụng)
- [Chi tiết từng module](#-chi-tiết-từng-module)
- [Định dạng biển số hỗ trợ](#-định-dạng-biển-số-hỗ-trợ)
- [Kết quả](#-kết-quả)

---

## 🔍 Tổng quan

| Thông tin | Chi tiết |
|-----------|----------|
| **Ngôn ngữ** | Python 3.x |
| **Thư viện chính** | OpenCV, NumPy |
| **Phương pháp phát hiện** | Canny Edge + Contour Detection |
| **Phương pháp nhận diện ký tự** | HOG Feature + SVM Classifier |
| **Đầu vào** | Ảnh (JPG/PNG) hoặc Video (MP4) |
| **Đầu ra** | Chuỗi biển số + ảnh kết quả + file `result.txt` |

---

## 🔧 Kiến trúc Pipeline

```
Ảnh / Video Frame
      │
      ▼
┌─────────────────────┐
│   1. TIỀN XỬ LÝ    │  HSV Value → TopHat/BlackHat → Gaussian Blur
│    (Preprocess.py)  │  → Adaptive Threshold
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  2. PHÁT HIỆN       │  Canny Edge → Dilation → FindContours
│     BIỂN SỐ         │  → Lọc contour 4 cạnh → Tính góc nghiêng
│                     │  → Cắt & Xoay thẳng biển số
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  3. TÁCH KÝ TỰ      │  Morphological Dilation → FindContours
│                     │  → Lọc theo diện tích & tỉ lệ
│                     │  → Phân biệt dòng 1 / dòng 2
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  4. NHẬN DIỆN       │  HOG Feature Extraction → SVM Predict
│     KÝ TỰ           │  → Chuyển ASCII → chuỗi biển số
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  5. HẬU XỬ LÝ      │  Sửa lỗi OCR theo quy tắc biển số VN
│   (Postprocess.py)  │  [Video] PlateVoter voting qua nhiều frame
└─────────┬───────────┘
          │
          ▼
      Kết quả
  (Terminal + result.txt + ảnh)
```

---

## 📁 Cấu trúc dự án

```
VIETNAMESE_LICENSE_PLATE-master/
│
├── Image_test2.py          # Nhận diện biển số từ ảnh tĩnh
├── Video_test2.py          # Nhận diện biển số từ video
│
├── Preprocess.py           # Tiền xử lý ảnh (tăng tương phản, threshold)
├── Postprocess.py          # Hậu xử lý (sửa lỗi OCR, PlateVoter voting)
├── Train_SVM.py            # Huấn luyện mô hình SVM từ dataset
│
├── svm_model.xml           # Mô hình SVM đã huấn luyện sẵn
├── classifications.txt     # Nhãn ký tự (dataset)
├── flattened_images.txt    # Ảnh ký tự đã flatten (dataset)
├── training_chars.png      # Ảnh tập huấn luyện ký tự
│
├── data/
│   ├── image/              # Ảnh đầu vào để test
│   │   ├── 1.jpg
│   │   ├── 3.jpg
│   │   └── ...
│   └── video/              # Video đầu vào để test
│       └── video1.mp4
│
├── result/                 # Thư mục lưu kết quả
│   ├── result.txt          # File kết quả nhận diện (ghi đè mỗi lần chạy)
│   └── *.jpg               # Ảnh kết quả có vẽ khung biển số
│
├── requirements.txt        # Danh sách thư viện cần cài
└── .venv/                  # Môi trường ảo Python
```

---

## 💻 Yêu cầu hệ thống

- Python **3.8+**
- OpenCV **4.x** (với hỗ trợ GUI nếu muốn hiển thị cửa sổ ảnh)
- NumPy

---

## ⚙️ Cài đặt

**1. Clone hoặc tải dự án về:**
```bash
git clone <repo_url>
cd VIETNAMESE_LICENSE_PLATE-master
```

**2. Tạo môi trường ảo và kích hoạt:**
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # Linux/macOS
```

**3. Cài đặt thư viện:**
```bash
pip install -r requirements.txt
```

---

## 🚀 Hướng dẫn sử dụng

### Nhận diện từ ảnh

1. Mở file `Image_test2.py`
2. Thay đổi đường dẫn ảnh ở dòng cấu hình:
   ```python
   IMAGE_PATH = "data/image/ten_anh.jpg"
   ```
3. Chạy:
   ```bash
   python Image_test2.py
   ```

**Output:**
```
 Biển số 1 là: 66P1 - 89575

 Biển số 2 là: 75H1 - 35792
```
Kết quả cũng được lưu vào `result/result.txt` và ảnh tổng lưu vào `result/`.

---

### Nhận diện từ video

1. Mở file `Video_test2.py`
2. Thay đổi đường dẫn video:
   ```python
   VIDEO_PATH = 'data/video/ten_video.mp4'
   ```
3. Chạy:
   ```bash
   python Video_test2.py
   ```
4. Nhấn **`Q`** để dừng video sớm.

**Output:**
```
--- Xong video ---
Tổng số biển phát hiện: 122
Tổng số khung hình    : 104
Tỉ lệ tìm thấy       : 117.3%

Biển số cuối cùng của video 'video1.mp4' là: 59V1-84625
```

---

### Huấn luyện lại mô hình SVM

> Chỉ cần nếu muốn dùng dataset tự thu thập.

```bash
python Train_SVM.py
```

Yêu cầu có 2 file:
- `classifications.txt` — nhãn từng ký tự (mã ASCII)
- `flattened_images.txt` — ảnh ký tự 20×30 đã flatten

---

## 📦 Chi tiết từng module

### `Preprocess.py`
Tiền xử lý ảnh đầu vào để làm nổi bật biển số:

| Bước | Kỹ thuật | Mục đích |
|------|---------|---------|
| 1 | Chuyển HSV, lấy kênh Value | Tránh nhiễu màu sắc |
| 2 | TopHat + BlackHat morphology | Tăng tương phản cực đại |
| 3 | Gaussian Blur 5×5 | Khử nhiễu |
| 4 | Adaptive Gaussian Threshold | Tạo ảnh nhị phân |

---

### `Postprocess.py`
Sửa lỗi nhận diện dựa trên quy tắc biển số Việt Nam:

**Bảng sửa lỗi ký tự:**

| Ký tự nhận diện | Sửa thành số | Sửa thành chữ |
|-----------------|-------------|--------------|
| B | 8 | — |
| D, O | 0 | — |
| I | 1 | — |
| Z | 2 | — |
| S | 5 | — |
| G | 6 | — |
| A | 4 | — |

**`PlateVoter`** (chỉ dùng trong Video):
- Lưu lịch sử tối đa 20 kết quả gần nhất
- Vote theo tần suất xuất hiện → trả về biển số ổn định nhất

---

### `Train_SVM.py`
Huấn luyện mô hình nhận diện ký tự:

- Feature extraction: **HOG** (Histogram of Oriented Gradients) trên ảnh 20×30
  - Block: 10×10, Stride: 5×5, Cell: 5×5, Bins: 9
- Classifier: **SVM tuyến tính** (`SVM_C_SVC` + `SVM_LINEAR`)
- Output: `svm_model.xml`

---

## 📝 Định dạng biển số hỗ trợ

| Loại | Ví dụ | Mô tả |
|------|-------|-------|
| **Biển ngang 1 dòng — 7 ký tự** | `51G79984` | 2 số (mã tỉnh) + 1 chữ (seri) + 4-5 số |
| **Biển ngang 1 dòng — 8 ký tự** | `51H04073` | 2 số + 1 chữ + 5 số |
| **Biển vuông 2 dòng** | `66P1 - 89575` | Dòng 1: mã tỉnh + seri, Dòng 2: số xe |

> **Lưu ý:** Hệ thống phân biệt biển 1 dòng / 2 dòng dựa trên tọa độ Y của từng ký tự so với chiều cao biển số.

---

## 📊 Kết quả

| Ảnh test | Kết quả nhận diện |
|----------|------------------|
| `3.jpg` (3 biển) | 66P1 - 89575 / 75H1 - 35792 / 84B1 - 36217 |
| `19.jpg` | 51H04073 |
| `20.jpg` | 51G68882 |
| `video1.mp4` | 59V1-84625 (sau voting) |

---

## ⚠️ Lưu ý

- File `result/result.txt` bị **ghi đè** sau mỗi lần chạy `Image_test2.py`
- File `result/result.txt` được **cộng thêm** sau khi chạy `Video_test2.py`
- Nếu OpenCV được cài ở chế độ **headless** (không GUI), các cửa sổ `imshow` sẽ báo lỗi nhưng kết quả terminal và file vẫn hoạt động bình thường
- Kích thước ảnh đầu vào luôn được chuẩn hoá về **1920×1080** trước khi xử lý
