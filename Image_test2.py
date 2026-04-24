import sys
import io
import os
import math

import cv2
import numpy as np

import Preprocess
import Postprocess

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# ── Cấu hình ──────────────────────────────────────────────────────────────────
IMAGE_PATH       = "data/image/19.jpg"
MIN_CHAR         = 0.01
MAX_CHAR         = 0.09
IMG_W            = 20
IMG_H            = 30

# ── Tải SVM và HOG ────────────────────────────────────────────────────────────
svm = cv2.ml.SVM_load("svm_model.xml")
hog = cv2.HOGDescriptor((IMG_W, IMG_H), (10, 10), (5, 5), (5, 5), 9, 1, -1, 0, 0.2, 1, 64)

# ── Đọc và tiền xử lý ảnh ────────────────────────────────────────────────────
img = cv2.imread(IMAGE_PATH)
img = cv2.resize(img, (1920, 1080))

gray, thresh = Preprocess.preprocess(img)
canny        = cv2.Canny(thresh, 250, 255)
dilated      = cv2.dilate(canny, np.ones((3, 3), np.uint8), iterations=1)

# ── Ghi đè file kết quả ───────────────────────────────────────────────────────
with open("result/result.txt", "w", encoding="utf-8") as f:
    f.write(f"=== Kết quả nhận diện biển số: {os.path.basename(IMAGE_PATH)} ===\n\n")

# ── Tìm và lọc contour biển số ────────────────────────────────────────────────
contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
contours     = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

plate_cnts = []
for c in contours:
    peri  = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.06 * peri, True)
    if len(approx) == 4:
        plate_cnts.append(approx)

if not plate_cnts:
    print("Không tìm thấy biển số nào")
    cv2.waitKey(0)
    sys.exit()

# ── Nhận diện từng biển số ────────────────────────────────────────────────────
for plate_no, plate_cnt in enumerate(plate_cnts, start=1):
    cv2.drawContours(img, [plate_cnt], -1, (0, 255, 0), 3)

    # Tính góc nghiêng
    pts   = [[plate_cnt[i, 0, 0], plate_cnt[i, 0, 1]] for i in range(4)]
    pts.sort(key=lambda p: p[1], reverse=True)
    x1, y1 = pts[0]
    x2, y2 = pts[1]
    doi   = abs(y1 - y2)
    ke    = abs(x1 - x2)
    angle = math.atan(doi / ke) * (180.0 / math.pi) if ke != 0 else 0.0

    # Cắt và xoay thẳng biển số
    mask = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(mask, [plate_cnt], 0, 255, -1)
    xs, ys      = np.where(mask == 255)
    topx, topy  = xs.min(), ys.min()
    botx, boty  = xs.max(), ys.max()

    roi       = img[topx:botx, topy:boty]
    roi_thresh = thresh[topx:botx, topy:boty]
    center    = ((botx - topx) / 2, (boty - topy) / 2)
    rot_angle = -angle if x1 < x2 else angle
    M         = cv2.getRotationMatrix2D(center, rot_angle, 1.0)
    size      = (boty - topy, botx - topx)

    roi        = cv2.warpAffine(roi, M, size)
    roi_thresh = cv2.warpAffine(roi_thresh, M, size)
    roi        = cv2.resize(roi, (0, 0), fx=3, fy=3)
    roi_thresh = cv2.resize(roi_thresh, (0, 0), fx=3, fy=3)

    # Tách ký tự
    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated_roi = cv2.morphologyEx(roi_thresh, cv2.MORPH_DILATE, kernel)
    cont, _  = cv2.findContours(dilated_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(roi, cont, -1, (100, 255, 255), 2)

    height = roi.shape[0] if roi.ndim == 2 else roi.shape[0]
    width  = roi.shape[1]
    roiarea = height * width

    char_x_ind = {}
    char_x     = []
    for ind, cnt in enumerate(cont):
        x, y, w, h = cv2.boundingRect(cnt)
        area       = w * h
        ratio      = w / h
        if (MIN_CHAR * roiarea < area < MAX_CHAR * roiarea) and (0.25 < ratio < 0.7):
            if x in char_x:
                x += 1
            char_x.append(x)
            char_x_ind[x] = ind

    if not char_x:
        continue

    # Nhận diện ký tự bằng HOG + SVM
    char_x = sorted(char_x)
    first_line  = ""
    second_line = ""

    for x_pos in char_x:
        x, y, w, h = cv2.boundingRect(cont[char_x_ind[x_pos]])
        cv2.rectangle(roi, (x, y), (x + w, y + h), (0, 255, 0), 2)

        char_img  = cv2.resize(dilated_roi[y:y + h, x:x + w], (IMG_W, IMG_H))
        feature   = np.array([hog.compute(char_img).flatten()], np.float32)
        _, result = svm.predict(feature)
        char      = chr(int(result[0][0]))
        cv2.putText(roi, char, (x, y + 50), cv2.FONT_HERSHEY_DUPLEX, 2, (255, 255, 0), 3)

        if y < height / 2:
            first_line  += char
        else:
            second_line += char

    # Hậu xử lý định dạng biển số VN
    first_line, second_line = Postprocess.format_vietnamese_plate(first_line, second_line)
    if not first_line and not second_line:
        continue

    # In kết quả
    result_str = f"{first_line} - {second_line}" if second_line else first_line
    print(f"\n Biển số {plate_no} là: {result_str}\n")

    with open("result/result.txt", "a", encoding="utf-8") as f:
        f.write(f"Biển số {plate_no}: {result_str}\n")

    roi = cv2.resize(roi, None, fx=0.75, fy=0.75)
    cv2.imshow(str(plate_no), cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))

# ── Hiển thị ảnh tổng và lưu ─────────────────────────────────────────────────
img_display = cv2.resize(img, None, fx=0.5, fy=0.5)
cv2.imwrite(f"result/{os.path.basename(IMAGE_PATH)}", img)
cv2.imshow("Bien so xe", img_display)
cv2.waitKey(0)
