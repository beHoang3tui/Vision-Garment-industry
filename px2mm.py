import cv2
import numpy as np

# Cấu hình bàn cờ

checkerboard_size = (3,6)   # số góc nội bộ
square_size_mm = 10.0        # kích thước 1 ô (mm)

# Đọc ảnh BMP
img = cv2.imread("images/Image_20250820204918577.bmp")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Tìm góc bàn cờ
ret, corners = cv2.findChessboardCorners(gray, checkerboard_size, None)

if ret:
    # Tăng độ chính xác góc tìm được
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)

    # --- Tính px/mm trung bình ---
    distances = []
    # theo hàng ngang
    for i in range(0, len(corners)-1):
        if (i+1) % checkerboard_size[0] != 0:  # tránh nhảy sang hàng mới
            d = np.linalg.norm(corners[i][0] - corners[i+1][0])
            distances.append(d)
    # theo cột dọc
    for i in range(0, len(corners)-checkerboard_size[0]):
        d = np.linalg.norm(corners[i][0] - corners[i+checkerboard_size[0]][0])
        distances.append(d)

    avg_pixel_dist = np.mean(distances)
    px_per_mm = avg_pixel_dist / square_size_mm

    print(f"Khoảng cách pixel trung bình: {avg_pixel_dist:.2f} px")
    print(f"Tỷ lệ px/mm: {px_per_mm:.3f} px/mm")

    # Hiển thị để kiểm tra
    cv2.drawChessboardCorners(img, checkerboard_size, corners, ret)
    cv2.imshow("Checkerboard", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

else:
    print("Không tìm thấy bàn cờ trong ảnh.")
