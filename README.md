# Hướng dẫn sử dụng dự án Vision-Garment-industry

## 1. Clone repository

```bash
git clone https://github.com/beHoang3tui/Vision-Garment-industry.git
cd Vision-Garment-industry
```

## 2. Cài đặt môi trường

Chạy các lệnh sau để cài đặt các gói cần thiết từ file setup:

```bash
pip install -r setup.txt
```

## 3. Chạy chương trình chính

Chạy file `main.py`:

```bash
python main.py
```


## 4. Thuật toán chính

- Phân đoạn ảnh:

HSV Thresholding: Dựa trên không gian màu HSV, xử lý wrap-around.
Adaptive Thresholding: Ngưỡng thích ứng (mean/Gaussian).
Otsu Thresholding: Ngưỡng tự động dựa trên histogram.
Canny Edge Detection: Phát hiện biên, kết hợp morphological operations.
Color Difference (Lab): Phân đoạn dựa trên khoảng cách màu trong không gian Lab.


Morphological Operations:

Opening: Loại bỏ nhiễu nhỏ.
Closing: Lấp đầy lỗ trong mask.


- Xử lý contour:

Contour Detection: cv2.findContours để tìm contour lớn nhất.
Resampling: Nội suy tuyến tính dựa trên chiều dài contour.
Bounding Box: Tính hình chữ nhật bao quanh.


- Căn chỉnh hình học:

ICP: Tối ưu căn chỉnh bằng cách lặp lại tìm điểm gần nhất và tính transformation (SVD).
cKDTree: Tìm khoảng cách gần nhất giữa các tập hợp điểm.


- Đánh giá sai lệch:

Tính khoảng cách Euclidean và các chỉ số thống kê (mean, max, min, std).
Đánh giá tỷ lệ điểm trong ngưỡng để xác định chất lượng.