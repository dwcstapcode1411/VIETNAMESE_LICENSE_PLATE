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
VIDEO_PATH = 'data/video/video1.mp4'
MIN_CHAR   = 0.01
MAX_CHAR   = 0.09
IMG_W      = 20
IMG_H      = 30

# ── Tải SVM và HOG ────────────────────────────────────────────────────────────
svm = cv2.ml.SVM_load("svm_model.xml")
hog = cv2.HOGDescriptor((IMG_W, IMG_H), (10, 10), (5, 5), (5, 5), 9, 1, -1, 0, 0.2, 1, 64)

voter        = Postprocess.PlateVoter(max_history=20)
total_frames = 0
plates_found = 0

# ── Đọc video từng frame ──────────────────────────────────────────────────────
cap = cv2.VideoCapture(VIDEO_PATH)
while cap.isOpened():
    ret, img = cap.read()
    if not ret or img is None:
        break
    total_frames += 1

    # Tiền xử lý ảnh
    gray, thresh = Preprocess.preprocess(img)
    canny        = cv2.Canny(thresh, 250, 255)
    dilated      = cv2.dilate(canny, np.ones((3, 3), np.uint8), iterations=1)

    # Tìm và lọc contour biển số
    contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours     = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    plate_cnts = []
    for c in contours:
        peri   = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.06 * peri, True)
        x, y, w, h = cv2.boundingRect(approx.copy())
        ratio  = w / h
        if len(approx) == 4 and (0.8 <= ratio <= 1.5 or 4.5 <= ratio <= 6.5):
            plate_cnts.append(approx)

    if not plate_cnts:
        imgcopy = cv2.resize(img, None, fx=0.5, fy=0.5)
        cv2.imshow('Bien so', imgcopy)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    # Nhận diện từng biển số trong frame
    for plate_cnt in plate_cnts:

        # Tính góc nghiêng
        pts = [[plate_cnt[i, 0, 0], plate_cnt[i, 0, 1]] for i in range(4)]
        pts.sort(key=lambda p: p[1], reverse=True)
        x1, y1 = pts[0]
        x2, y2 = pts[1]
        doi    = abs(y1 - y2)
        ke     = abs(x1 - x2)
        angle  = math.atan(doi / ke) * (180.0 / math.pi) if ke != 0 else 0.0

        # Cắt và xoay thẳng biển số
        mask = np.zeros(gray.shape, np.uint8)
        cv2.drawContours(mask, [plate_cnt], 0, 255, -1)
        xs, ys     = np.where(mask == 255)
        topx, topy = xs.min(), ys.min()
        botx, boty = xs.max(), ys.max()

        roi        = img[topx:botx + 1, topy:boty + 1]
        roi_thresh = thresh[topx:botx + 1, topy:boty + 1]
        center     = ((botx - topx) / 2, (boty - topy) / 2)
        rot_angle  = -angle if x1 < x2 else angle
        M          = cv2.getRotationMatrix2D(center, rot_angle, 1.0)
        size       = (boty - topy, botx - topx)

        roi        = cv2.warpAffine(roi, M, size)
        roi_thresh = cv2.warpAffine(roi_thresh, M, size)
        roi        = cv2.resize(roi, (0, 0), fx=3, fy=3)
        roi_thresh = cv2.resize(roi_thresh, (0, 0), fx=3, fy=3)

        # Tách ký tự
        kernel      = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated_roi = cv2.morphologyEx(roi_thresh, cv2.MORPH_DILATE, kernel)
        cont, _     = cv2.findContours(dilated_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        height  = roi.shape[0]
        roiarea = roi.shape[0] * roi.shape[1]

        char_x_ind = {}
        char_x     = []
        for ind, cnt in enumerate(cont):
            area       = cv2.contourArea(cnt)
            x, y, w, h = cv2.boundingRect(cnt)
            ratio      = w / h
            if (MIN_CHAR * roiarea < area < MAX_CHAR * roiarea) and (0.25 < ratio < 0.7):
                if x in char_x:
                    x += 1
                char_x.append(x)
                char_x_ind[x] = ind

        # Nhận diện ký tự (chỉ xử lý nếu đủ số ký tự hợp lệ)
        if len(char_x) not in range(7, 10):
            continue

        cv2.drawContours(img, [plate_cnt], -1, (0, 255, 0), 3)
        char_x      = sorted(char_x)
        first_line  = ""
        second_line = ""

        for x_pos in char_x:
            x, y, w, h = cv2.boundingRect(cont[char_x_ind[x_pos]])
            cv2.rectangle(roi, (x, y), (x + w, y + h), (0, 255, 0), 2)

            char_img  = cv2.resize(dilated_roi[y:y + h, x:x + w], (IMG_W, IMG_H))
            feature   = np.array([hog.compute(char_img).flatten()], np.float32)
            _, result = svm.predict(feature)
            char      = chr(int(result[0][0]))
            cv2.putText(roi, char, (x, y + 50), cv2.FONT_HERSHEY_DUPLEX, 2, (0, 255, 255), 3)

            if y < height / 2:
                first_line  += char
            else:
                second_line += char

        # Hậu xử lý và vote
        first_line, second_line = Postprocess.format_vietnamese_plate(first_line, second_line)
        plate_str = first_line + ("-" + second_line if second_line else "")

        voter.add(plate_str)
        best_vote = voter.get_best_prediction()

        # Hiển thị kết quả lên frame
        cv2.putText(img, "Target: " + best_vote, (topy, topx - 15), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 255), 2)
        cv2.putText(img, plate_str, (topy, topx + 15), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 255), 1)

        out_name = os.path.splitext(os.path.basename(VIDEO_PATH))[0] + '.jpg'
        cv2.imwrite(f'result/{out_name}', img)
        plates_found += 1

        cv2.imshow("Bien so cat", cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))

    imgcopy = cv2.resize(img, None, fx=0.5, fy=0.5)
    cv2.imshow('Bien so', imgcopy)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ── Thống kê và lưu kết quả cuối ─────────────────────────────────────────────
print("\n--- Xong video ---")
print(f"Tổng số biển phát hiện: {plates_found}")
print(f"Tổng số khung hình    : {total_frames}")
if total_frames > 0:
    print(f"Tỉ lệ tìm thấy       : {100 * plates_found / total_frames:.1f}%")

final_plate = voter.get_best_prediction()
video_name  = os.path.basename(VIDEO_PATH)
if final_plate:
    output = f"Biển số cuối cùng của video '{video_name}' là: {final_plate}\n"
    print(f"\n{output}")
    with open("result/result.txt", "a", encoding="utf-8") as f:
        f.write(output)
else:
    print(f"\nKhông phát hiện được biển số nào trong video '{video_name}'\n")
