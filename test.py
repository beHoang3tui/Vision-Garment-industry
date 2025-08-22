import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk
import pillow_heif
import svgpathtools
import svgwrite
from scipy.spatial import cKDTree
import os
import json
from datetime import datetime
import time
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

def extract_contour(img, px2mm, lower_color, upper_color):
    # Chuyển ảnh sang không gian màu HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Tạo mặt nạ cho khoảng màu được chỉ định
    mask = cv2.inRange(hsv, lower_color, upper_color)
    
    # Làm sạch mặt nạ bằng phép toán hình thái học
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)  # Xóa nhiễu nhỏ
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # Lấp các lỗ nhỏ

    # Tìm contours trong mặt nạ
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    # Kiểm tra xem có contour nào được tìm thấy không
    if not contours:
        raise ValueError("Không tìm thấy contour nào cho khoảng màu được chỉ định")
    
    # Chọn contour lớn nhất theo diện tích
    cnt = max(contours, key=cv2.contourArea)
    
    # Lấy hộp bao quanh
    bbox = cv2.boundingRect(cnt)
    
    # Lưu contour gốc (pixel) để vẽ
    cnt_pixel = cnt.squeeze()
    
    # Chuyển đổi contour sang milimet để trả về
    cnt_mm = cnt_pixel * px2mm
    
    return cnt_mm, bbox, cnt_pixel

# Ví dụ: Trích xuất contour cho vật thể màu trắng
image_path = 'images/case3/IMG_3211.HEIC'
if image_path.lower().endswith(".heic"):
    heif_file = pillow_heif.read_heif(image_path)
    img = Image.frombytes(heif_file.mode, heif_file.size, heif_file.data)
else:
    img = Image.open(image_path)
img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
px2mm = 0.06563  # Hệ số chuyển đổi pixel sang milimet
lower_white = np.array([0, 0, 200])  # Giới hạn dưới cho màu trắng
upper_white = np.array([180, 50, 255])  # Giới hạn trên cho màu trắng

try:
    # Lấy contour (mm), hộp bao, và contour gốc (pixel)
    contour_mm, bbox, contour_pixel = extract_contour(img, px2mm, lower_white, upper_white)
    
    # Vẽ contour và hộp bao quanh để kiểm tra
    img_with_contour = img.copy()
    # Sử dụng contour_pixel (chưa nhân px2mm) để vẽ
    cv2.drawContours(img_with_contour, [contour_pixel.reshape(-1, 1, 2).astype(np.int32)], -1, (0, 255, 0), 2)
    x, y, w, h = bbox
    cv2.rectangle(img_with_contour, (x, y), (x+w, y+h), (255, 0, 0), 2)
    
    # Hiển thị kết quả
    cv2.imshow("Kết quả", img_with_contour)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
except ValueError as e:
    print(e)