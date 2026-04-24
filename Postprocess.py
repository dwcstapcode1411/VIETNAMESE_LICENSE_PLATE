import re
from collections import Counter

# Từ điển các kí tự thường bị nhận diện nhầm
CHAR_TO_NUM = {'B': '8', 'D': '0', 'O': '0', 'I': '1', 'Z': '2', 'S': '5', 'G': '6', 'A': '4'}
NUM_TO_CHAR = {'8': 'B', '0': 'D', '1': 'I', '2': 'Z', '5': 'S', '6': 'G', '4': 'A'}

def correct_char(char, is_digit_expected):
    """Sửa lỗi 1 ký tự dựa trên kỳ vọng nó là số hay chữ."""
    char = char.upper()
    if is_digit_expected:
        return CHAR_TO_NUM.get(char, char)
    else:
        return NUM_TO_CHAR.get(char, char)

def format_vietnamese_plate(line1, line2=""):
    """
    Sửa lỗi OCR dựa theo định dạng biển số VN thường gặp.
    Hỗ trợ cả biển số ngang (1 dòng) và vuông (2 dòng).
    """
    if not line2:
        # Biển số 1 dòng (ngang)
        res_line1 = ""
        for i, char in enumerate(line1):
            if i == 0 or i == 1:
                res_line1 += correct_char(char, True) # Mã tỉnh phải là số
            elif i == 2:
                # Ký tự thứ 3 (seri) thường là chữ (đôi khi có con số như 51G1)
                res_line1 += correct_char(char, False)
            else:
                # Kể từ ký tự thứ 3/4 trở đi thường toàn là số (4 hoặc 5 số cuối)
                res_line1 += correct_char(char, True)
        return res_line1, ""
        
    # Xử lý dòng 1 (Biển 2 dòng)
    res_line1 = ""
    for i, char in enumerate(line1):
        if i == 0 or i == 1:
            res_line1 += correct_char(char, True)
        elif i == 2:
            res_line1 += correct_char(char, False)
        else:
            res_line1 += correct_char(char, True)
            
    # Xử lý dòng 2 (Biển 2 dòng)
    res_line2 = ""
    for char in line2:
        res_line2 += correct_char(char, True)

    return res_line1, res_line2

class PlateVoter:
    def __init__(self, max_history=15):
        self.history = []
        self.max_history = max_history
        
    def add(self, plate_string):
        self.history.append(plate_string)
        if len(self.history) > self.max_history:
            self.history.pop(0)
            
    def get_best_prediction(self):
        if not self.history:
            return ""
        # Tính toán tần suất xuất hiện của chuỗi kết quả
        counter = Counter(self.history)
        return counter.most_common(1)[0][0]