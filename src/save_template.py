import cv2
import numpy as np
import svgwrite
from scipy.interpolate import splprep, splev
import os

def save_contour_as_svg(image_path, svg_out, px2mm=0.05, smoothing=True, simplify=True):
    """
    Trích xuất contour từ ảnh và lưu thành SVG với nhiều phương pháp robust
    
    Args:
        image_path: Đường dẫn ảnh đầu vào
        svg_out: Đường dẫn file SVG đầu ra
        px2mm: Tỷ lệ chuyển đổi pixel sang mm
        smoothing: Có áp dụng smoothing không
        simplify: Có đơn giản hóa contour không
    """
    
    # Kiểm tra file tồn tại
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Không tìm thấy file: {image_path}")
    
    # Load ảnh
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Không thể đọc ảnh: {image_path}")
    
    print(f"Đang xử lý ảnh: {image_path}")
    print(f"Kích thước ảnh: {img.shape}")
    
    # Tìm contour bằng nhiều phương pháp
    contour = _extract_best_contour(img)
    
    if contour is None or len(contour) < 10:
        raise ValueError("Không thể trích xuất contour từ ảnh")
    
    # Đảm bảo contour có format (N, 2)
    if len(contour.shape) == 3:
        contour = contour.squeeze()
    
    print(f"Tìm thấy contour với {len(contour)} điểm")
    
    # Chuyển đổi pixel sang mm
    contour_mm = contour.astype(np.float64) * px2mm
    
    # Đơn giản hóa contour nếu cần
    if simplify:
        contour_mm = _simplify_contour(contour_mm)
        print(f"Sau simplify: {len(contour_mm)} điểm")
    
    # Smooth contour nếu cần
    if smoothing:
        contour_mm = _smooth_contour(contour_mm)
        print(f"Đã áp dụng smoothing")
    
    # Tạo SVG
    _create_svg_file(contour_mm, svg_out)
    print(f"✅ Đã lưu template SVG: {svg_out}")
    
    return contour_mm

def _extract_best_contour(img):
    """Trích xuất contour tốt nhất bằng nhiều phương pháp"""
    
    # Phương pháp 1: Phát hiện ảnh màu vs xám
    is_grayscale = _is_truly_grayscale(img)
    
    contours_list = []
    
    # Method 1: Otsu thresholding
    try:
        contour1 = _extract_contour_otsu(img, is_grayscale)
        if contour1 is not None:
            contours_list.append(('otsu', contour1))
    except:
        pass
    
    # Method 2: Adaptive thresholding 
    try:
        contour2 = _extract_contour_adaptive(img, is_grayscale)
        if contour2 is not None:
            contours_list.append(('adaptive', contour2))
    except:
        pass
    
    # Method 3: HSV-based (cho ảnh màu)
    if not is_grayscale:
        try:
            contour3 = _extract_contour_hsv(img)
            if contour3 is not None:
                contours_list.append(('hsv', contour3))
        except:
            pass
    
    # Method 4: Edge-based
    try:
        contour4 = _extract_contour_edge(img, is_grayscale)
        if contour4 is not None:
            contours_list.append(('edge', contour4))
    except:
        pass
    
    # Method 5: Color clustering (cho ảnh màu phức tạp)
    if not is_grayscale:
        try:
            contour5 = _extract_contour_kmeans(img)
            if contour5 is not None:
                contours_list.append(('kmeans', contour5))
        except:
            pass
    
    if not contours_list:
        return None
    
    # Chọn contour tốt nhất
    best_contour = _select_best_contour(contours_list, img.shape)
    return best_contour

def _is_truly_grayscale(img):
    """Kiểm tra ảnh có thực sự là grayscale không"""
    if len(img.shape) == 2:
        return True
    
    # Tính độ bão hòa màu
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    mean_saturation = np.mean(saturation)
    
    return mean_saturation < 30

def _extract_contour_otsu(img, is_grayscale):
    """Trích xuất contour bằng Otsu thresholding"""
    if is_grayscale:
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Áp dụng Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Otsu thresholding
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Xác định foreground/background
    if np.mean(gray) > 127:  # Nền sáng
        binary = cv2.bitwise_not(binary)
    
    # Morphological operations
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    
    # Tìm contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        return largest_contour.squeeze()
    
    return None

def _extract_contour_adaptive(img, is_grayscale):
    """Trích xuất contour bằng adaptive thresholding"""
    if is_grayscale:
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Adaptive thresholding
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 11, 2)
    
    # Xác định foreground/background
    if np.mean(gray) > 127:
        binary = cv2.bitwise_not(binary)
    
    # Morphological operations
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        return largest_contour.squeeze()
    
    return None

def _extract_contour_hsv(img):
    """Trích xuất contour bằng HSV thresholding (tự động phát hiện màu chủ đạo)"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Tính histogram để tìm màu chủ đạo
    hist_h = cv2.calcHist([hsv], [0], None, [180], [0, 180])
    hist_s = cv2.calcHist([hsv], [1], None, [256], [0, 256])
    hist_v = cv2.calcHist([hsv], [2], None, [256], [0, 256])
    
    # Tìm peak trong histogram (bỏ qua background)
    dominant_h = np.argmax(hist_h[10:170]) + 10  # Tránh đỏ thuần (0) và background
    dominant_s = np.argmax(hist_s[30:]) + 30     # Tránh màu không bão hòa
    dominant_v = np.argmax(hist_v[50:200]) + 50  # Tránh quá sáng/tối
    
    # Tạo range cho màu chủ đạo
    lower = np.array([max(0, dominant_h - 20), max(30, dominant_s - 50), max(50, dominant_v - 50)])
    upper = np.array([min(179, dominant_h + 20), 255, min(255, dominant_v + 50)])
    
    mask = cv2.inRange(hsv, lower, upper)
    
    # Morphological operations
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        return largest_contour.squeeze()
    
    return None

def _extract_contour_edge(img, is_grayscale):
    """Trích xuất contour bằng edge detection"""
    if is_grayscale:
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Canny edge detection với tham số adaptive
    v = np.median(blurred)
    lower = int(max(0, (1.0 - 0.33) * v))
    upper = int(min(255, (1.0 + 0.33) * v))
    
    edges = cv2.Canny(blurred, lower, upper)
    
    # Dilate để nối các edge
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=1)
    
    # Tìm contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    if contours:
        # Chọn contour có diện tích lớn nhất và hình dạng hợp lý
        valid_contours = [c for c in contours if cv2.contourArea(c) > 1000]
        if valid_contours:
            largest_contour = max(valid_contours, key=cv2.contourArea)
            return largest_contour.squeeze()
    
    return None

def _extract_contour_kmeans(img):
    """Trích xuất contour bằng K-means clustering"""
    # Reshape ảnh thành vector
    data = img.reshape((-1, 3))
    data = np.float32(data)
    
    # K-means clustering
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    k = 3  # 3 clusters: background, object, shadow/noise
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    
    # Reshape lại thành ảnh
    labels = labels.reshape(img.shape[:2])
    
    # Tìm cluster của object (thường không phải cluster lớn nhất - background)
    unique, counts = np.unique(labels, return_counts=True)
    
    # Sắp xếp theo size, chọn cluster thứ 2 lớn nhất
    sorted_indices = np.argsort(counts)
    object_label = unique[sorted_indices[-2]] if len(sorted_indices) > 1 else unique[sorted_indices[-1]]
    
    # Tạo binary mask
    mask = (labels == object_label).astype(np.uint8) * 255
    
    # Morphological operations
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        return largest_contour.squeeze()
    
    return None

def _select_best_contour(contours_list, img_shape):
    """Chọn contour tốt nhất dựa trên các tiêu chí"""
    if not contours_list:
        return None
    
    best_contour = None
    best_score = 0
    
    img_area = img_shape[0] * img_shape[1]
    
    for method, contour in contours_list:
        if contour is None or len(contour) < 10:
            continue
        
        try:
            # Đảm bảo contour có đúng format cho OpenCV
            if len(contour.shape) == 2 and contour.shape[1] == 2:
                contour_cv = contour.reshape(-1, 1, 2).astype(np.float32)
            else:
                contour_cv = contour.astype(np.float32)
            
            # Tính các metrics
            area = cv2.contourArea(contour_cv)
            perimeter = cv2.arcLength(contour_cv, True)
            
            # Tỷ lệ diện tích hợp lý (5-70% ảnh)
            area_ratio = area / img_area
            area_score = 1.0 if 0.05 <= area_ratio <= 0.7 else 0.5
            
            # Compactness (4π×Area/Perimeter²)
            compactness = (4 * np.pi * area) / (perimeter * perimeter) if perimeter > 0 else 0
            compactness_score = min(compactness, 1.0)  # Normalize
            
            # Smoothness (inverse of perimeter roughness)
            hull = cv2.convexHull(contour_cv)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            
            # Tính tổng điểm
            score = area_score * 0.4 + compactness_score * 0.3 + solidity * 0.3
            
            print(f"Method {method}: area_ratio={area_ratio:.3f}, compactness={compactness:.3f}, solidity={solidity:.3f}, score={score:.3f}")
            
            if score > best_score:
                best_score = score
                best_contour = contour
                
        except Exception as e:
            print(f"Error evaluating contour from method {method}: {e}")
            continue
    
    return best_contour

def _simplify_contour(contour, epsilon_factor=0.002):
    """Đơn giản hóa contour bằng Douglas-Peucker algorithm"""
    try:
        # Đảm bảo contour có đúng format cho OpenCV
        if len(contour.shape) == 2 and contour.shape[1] == 2:
            # Reshape thành format (N, 1, 2) cho OpenCV
            contour_cv = contour.reshape(-1, 1, 2).astype(np.float32)
        else:
            contour_cv = contour.astype(np.float32)
        
        perimeter = cv2.arcLength(contour_cv, True)
        epsilon = epsilon_factor * perimeter
        simplified = cv2.approxPolyDP(contour_cv, epsilon, True)
        
        # Trả về format (N, 2)
        if len(simplified.shape) == 3:
            return simplified.squeeze()
        else:
            return simplified if len(simplified) > 3 else contour
            
    except Exception as e:
        print(f"Warning: Simplification failed: {e}")
        return contour

def _smooth_contour(contour, smoothing_factor=0.1, num_points=None):
    """Làm mượt contour bằng spline interpolation"""
    try:
        if len(contour) < 4:
            return contour
        
        # Đảm bảo contour đóng
        if not np.allclose(contour[0], contour[-1]):
            contour = np.vstack([contour, contour[0]])
        
        # Spline interpolation
        tck, u = splprep([contour[:, 0], contour[:, 1]], 
                        s=smoothing_factor * len(contour), 
                        per=True)
        
        # Số điểm sau smooth
        if num_points is None:
            num_points = len(contour)
        
        u_new = np.linspace(0, 1, num_points)
        x_smooth, y_smooth = splev(u_new, tck)
        
        return np.column_stack([x_smooth, y_smooth])
        
    except:
        return contour

def _create_svg_file(contour, svg_path):
    """Tạo file SVG từ contour"""
    # Tạo thư mục nếu chưa có
    os.makedirs(os.path.dirname(svg_path), exist_ok=True)
    
    # Tính bounding box
    min_x, min_y = np.min(contour, axis=0)
    max_x, max_y = np.max(contour, axis=0)
    
    width = max_x - min_x + 20  # Padding
    height = max_y - min_y + 20
    
    # Tạo SVG
    dwg = svgwrite.Drawing(svg_path, size=(f"{width}mm", f"{height}mm"), 
                          viewBox=f"{min_x-10} {min_y-10} {width} {height}")
    
    # Thêm contour như polyline
    points = [tuple(p) for p in contour]
    dwg.add(dwg.polyline(points=points, fill="none", stroke="black", stroke_width="0.1mm"))

    
    dwg.save()

# Ví dụ sử dụng với các tùy chọn khác nhau
if __name__ == "__main__":
    # Sử dụng cơ bản
    save_contour_as_svg("images/case7/1.png", "images/case7/tmpl1.svg", px2mm=0.06536)
    
    # Với smoothing và simplification
    save_contour_as_svg("images/case7/1.png", "images/case7/tmpl1_smooth.svg", 
                       px2mm=0.06536, smoothing=True, simplify=True)
    
    # Không smooth (giữ nguyên chi tiết)
    save_contour_as_svg("images/case7/1.png", "images/case7/tmpl1_detailed.svg", 
                       px2mm=0.06536, smoothing=False, simplify=False)