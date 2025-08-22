import cv2
import numpy as np
from scipy import ndimage


def load_template(template_path):
    """Load và xử lý template"""
    template = cv2.imread(template_path)
    if template is None:
        raise ValueError(f"Không load được template: {template_path}")
    
    # Chuyển sang grayscale
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    
    # Tìm contour của template để lấy thông tin kích thước và hình dáng
    blur = cv2.GaussianBlur(template_gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        raise ValueError("Không tìm thấy object trong template!")
    
    # Lấy contour lớn nhất
    main_contour = max(contours, key=cv2.contourArea)
    
    # Lấy thông tin kích thước và góc của template
    rect = cv2.minAreaRect(main_contour)
    (cx, cy), (w, h), angle = rect
    
    # Chuẩn hóa góc
    if w < h:
        angle = angle + 90
        w, h = h, w
    
    template_info = {
        'template': template,
        'template_gray': template_gray,
        'width': w,
        'height': h,
        'angle': angle,
        'contour': main_contour,
        'area': cv2.contourArea(main_contour)
    }
    
    return template_info


def rotate_image(image, angle, center=None):
    """Xoay ảnh theo góc cho trước"""
    h, w = image.shape[:2]
    if center is None:
        center = (w // 2, h // 2)
    
    # Ma trận xoay
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, 
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rotated


def match_template_with_rotation(image_gray, template_gray, angles=None):
    """Template matching với nhiều góc xoay"""
    if angles is None:
        angles = range(0, 360, 10)  # Kiểm tra mỗi 10 độ
    
    best_match = None
    best_val = -1
    best_angle = 0
    
    h, w = template_gray.shape
    
    for angle in angles:
        # Xoay template
        rotated_template = rotate_image(template_gray, angle)
        
        # Template matching
        result = cv2.matchTemplate(image_gray, rotated_template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        
        if max_val > best_val:
            best_val = max_val
            best_match = max_loc
            best_angle = angle
    
    return best_match, best_val, best_angle


def template_based_detection(image_path, template_path, 
                           similarity_threshold=0.6,
                           size_tolerance=0.3,
                           angle_step=10,
                           show_all_contours=True):
    """
    Phát hiện object dựa trên template
    
    Args:
        image_path: Đường dẫn ảnh cần phân tích
        template_path: Đường dẫn ảnh template
        similarity_threshold: Ngưỡng độ tương đồng (0-1)
        size_tolerance: Dung sai kích thước (0-1)
        angle_step: Bước nhảy góc khi kiểm tra xoay
        show_all_contours: Có vẽ tất cả contours không
    """
    
    # Load ảnh chính
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Không load được ảnh: {image_path}")
    
    # Load template
    template_info = load_template(template_path)
    
    output = image.copy()
    output_all = image.copy()  # Ảnh hiển thị tất cả contours
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Tìm contours trong ảnh chính
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    detected_objects = []
    all_candidates = []  # Lưu tất cả candidates để debug
    
    print(f"Tìm thấy {len(contours)} contours")
    print(f"Template size: {template_info['width']:.1f} x {template_info['height']:.1f}")
    
    for i, cnt in enumerate(contours):
        # Lọc theo diện tích
        area = cv2.contourArea(cnt)
        if area < 1e3:  # Bỏ qua object quá nhỏ
            continue
        
        # Lấy thông tin object
        rect = cv2.minAreaRect(cnt)
        (cx, cy), (w, h), angle = rect
        
        # Chuẩn hóa góc
        original_angle = angle
        if w < h:
            angle = angle + 90
            w, h = h, w
        
        # Vẽ TẤT CẢ contours lên ảnh debug
        box = cv2.boxPoints(rect)
        box = box.astype(int)
        cv2.drawContours(output_all, [box], 0, (128, 128, 128), 1)  # Màu xám cho tất cả
        cv2.circle(output_all, (int(cx), int(cy)), 3, (128, 128, 128), -1)
        
        # Hiển thị ID contour
        cv2.putText(output_all, f"{i}", (int(cx), int(cy)),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (128, 128, 128), 1)
        
        # Kiểm tra kích thước có tương đồng với template không
        template_w, template_h = template_info['width'], template_info['height']
        
        size_ratio_w = abs(w - template_w) / template_w
        size_ratio_h = abs(h - template_h) / template_h
        
        # Lưu thông tin candidate
        candidate_info = {
            'id': i,
            'center': (int(cx), int(cy)),
            'size': (w, h),
            'angle': angle,
            'area': area,
            'size_ratio_w': size_ratio_w,
            'size_ratio_h': size_ratio_h,
            'size_match': size_ratio_w <= size_tolerance and size_ratio_h <= size_tolerance,
            'similarity': 0.0,
            'template_match': False
        }
        
        # Nếu kích thước không phù hợp, vẽ màu vàng và bỏ qua
        if size_ratio_w > size_tolerance or size_ratio_h > size_tolerance:
            cv2.drawContours(output_all, [box], 0, (0, 255, 255), 2)  # Vàng: size không match
            candidate_info['reject_reason'] = f"Size mismatch: W{size_ratio_w:.2f}, H{size_ratio_h:.2f}"
            all_candidates.append(candidate_info)
            continue
        
        # Vẽ màu cam cho những object có size phù hợp
        cv2.drawContours(output_all, [box], 0, (0, 165, 255), 2)  # Cam: size match, chờ template matching
        
        # Crop vùng chứa object để so sánh với template
        # Tìm bounding box
        x_min, y_min = np.min(box, axis=0)
        x_max, y_max = np.max(box, axis=0)
        
        # Đảm bảo không vượt quá biên ảnh
        x_min = max(0, x_min - 10)
        y_min = max(0, y_min - 10)
        x_max = min(gray.shape[1], x_max + 10)
        y_max = min(gray.shape[0], y_max + 10)
        
        # Crop vùng object
        roi = gray[y_min:y_max, x_min:x_max]
        
        if roi.size == 0:
            candidate_info['reject_reason'] = "ROI empty"
            all_candidates.append(candidate_info)
            continue
        
        # Resize roi về kích thước gần với template
        template_h_int, template_w_int = int(template_info['template_gray'].shape[0]), int(template_info['template_gray'].shape[1])
        try:
            roi_resized = cv2.resize(roi, (template_w_int, template_h_int))
        except:
            candidate_info['reject_reason'] = "Resize failed"
            all_candidates.append(candidate_info)
            continue
        
        # Template matching với xoay
        angles = range(0, 360, angle_step)
        best_match, similarity, best_angle = match_template_with_rotation(
            roi_resized, template_info['template_gray'], angles)
        
        candidate_info['similarity'] = similarity
        
        # Kiểm tra độ tương đồng
        if similarity >= similarity_threshold:
            candidate_info['template_match'] = True
            detected_objects.append({
                'center': (int(cx), int(cy)),
                'angle': angle,
                'similarity': similarity,
                'size': (w, h),
                'contour': cnt
            })
            
            # Vẽ kết quả MATCH - màu xanh lá
            cv2.drawContours(output, [box], 0, (0, 255, 0), 3)
            cv2.drawContours(output_all, [box], 0, (0, 255, 0), 3)
            cv2.circle(output, (int(cx), int(cy)), 5, (0, 0, 255), -1)
            cv2.circle(output_all, (int(cx), int(cy)), 5, (0, 0, 255), -1)
            
            # Hiển thị thông tin
            text = f"MATCH x:{int(cx)}, y:{int(cy)}, A:{angle:.1f}, S:{similarity:.2f}"
            cv2.putText(output, text, (int(cx) - 100, int(cy) - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            cv2.putText(output_all, text, (int(cx) - 100, int(cy) - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        else:
            # Vẽ kết quả KHÔNG MATCH - màu đỏ
            cv2.drawContours(output_all, [box], 0, (0, 0, 255), 2)  # Đỏ: similarity thấp
            candidate_info['reject_reason'] = f"Low similarity: {similarity:.3f}"
            
            # Hiển thị thông tin
            text = f"NO_MATCH S:{similarity:.2f}"
            cv2.putText(output_all, text, (int(cx) - 60, int(cy) + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        all_candidates.append(candidate_info)
    
    # In thông tin debug
    print(f"\n=== PHÂN TÍCH TẤT CẢ CANDIDATES ===")
    for candidate in all_candidates:
        status = "✓ MATCH" if candidate['template_match'] else "✗ REJECT"
        reason = candidate.get('reject_reason', 'Unknown')
        print(f"ID {candidate['id']:2d}: {status:8s} | Center: {candidate['center']} | "
              f"Size: {candidate['size'][0]:.1f}x{candidate['size'][1]:.1f} | "
              f"Similarity: {candidate['similarity']:.3f} | Reason: {reason}")
    
    # Hiển thị kết quả
    cv2.imshow("Original", image)
    cv2.imshow("Template", template_info['template'])
    cv2.imshow("Threshold", thresh)
    cv2.imshow("All Detected Contours (Debug)", output_all)  # Tất cả contours
    cv2.imshow("Template Matching Results", output)  # Chỉ matches
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    return detected_objects


def advanced_template_matching(image_path, template_path,
                             similarity_threshold=0.6,
                             scale_range=(0.5, 2.0),
                             scale_steps=10,
                             angle_step=15):
    """
    Template matching nâng cao với scale và rotation
    """
    
    # Load ảnh và template
    image = cv2.imread(image_path)
    template = cv2.imread(template_path)
    
    if image is None or template is None:
        raise ValueError("Không load được ảnh hoặc template!")
    
    image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    
    output = image.copy()
    detected_objects = []
    
    # Tạo các scale khác nhau
    scales = np.linspace(scale_range[0], scale_range[1], scale_steps)
    angles = range(0, 360, angle_step)
    
    template_h, template_w = template_gray.shape
    
    for scale in scales:
        # Resize template
        new_w = int(template_w * scale)
        new_h = int(template_h * scale)
        
        if new_w < 10 or new_h < 10 or new_w > image_gray.shape[1] or new_h > image_gray.shape[0]:
            continue
            
        scaled_template = cv2.resize(template_gray, (new_w, new_h))
        
        for angle in angles:
            # Xoay template
            rotated_template = rotate_image(scaled_template, angle)
            
            # Template matching
            try:
                result = cv2.matchTemplate(image_gray, rotated_template, cv2.TM_CCOEFF_NORMED)
                locations = np.where(result >= similarity_threshold)
                
                for pt in zip(*locations[::-1]):
                    similarity = result[pt[1], pt[0]]
                    
                    # Tính tâm object
                    cx = pt[0] + rotated_template.shape[1] // 2
                    cy = pt[1] + rotated_template.shape[0] // 2
                    
                    # Kiểm tra trùng lặp với các detection trước
                    is_duplicate = False
                    for existing in detected_objects:
                        dist = np.sqrt((cx - existing['center'][0])**2 + (cy - existing['center'][1])**2)
                        if dist < 50:  # Ngưỡng khoảng cách tối thiểu
                            is_duplicate = True
                            break
                    
                    if not is_duplicate:
                        detected_objects.append({
                            'center': (cx, cy),
                            'angle': angle,
                            'similarity': similarity,
                            'scale': scale,
                            'size': (new_w, new_h),
                            'top_left': pt
                        })
                        
                        # Vẽ bounding box
                        cv2.rectangle(output, pt, (pt[0] + new_w, pt[1] + new_h), (0, 255, 0), 2)
                        cv2.circle(output, (cx, cy), 5, (0, 0, 255), -1)
                        
                        # Hiển thị thông tin
                        text = f"S:{similarity:.2f}, A:{angle}, Sc:{scale:.1f}"
                        cv2.putText(output, text, (cx - 60, cy - 15),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                        
            except cv2.error:
                continue
    
    # Sắp xếp theo độ tương đồng
    detected_objects.sort(key=lambda x: x['similarity'], reverse=True)
    
    # Hiển thị kết quả
    cv2.imshow("Original", image)
    cv2.imshow("Template", template)
    cv2.imshow("Template Matching Results", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    return detected_objects


def shape_based_template_matching(image_path, template_path,
                                similarity_threshold=0.8,
                                contour_similarity_threshold=0.1,
                                show_all_contours=True):
    """
    Template matching dựa trên shape/contour
    """
    
    # Load ảnh
    image = cv2.imread(image_path)
    template = cv2.imread(template_path)
    
    if image is None or template is None:
        raise ValueError("Không load được ảnh hoặc template!")
    
    # Xử lý template
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    blur_template = cv2.GaussianBlur(template_gray, (5, 5), 0)
    _, thresh_template = cv2.threshold(blur_template, 60, 255, cv2.THRESH_BINARY)
    
    contours_template, _ = cv2.findContours(thresh_template, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_template:
        raise ValueError("Không tìm thấy contour trong template!")
    
    template_contour = max(contours_template, key=cv2.contourArea)
    
    # Xử lý ảnh chính
    output = image.copy()
    output_all = image.copy()  # Ảnh debug với tất cả contours
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    detected_objects = []
    all_candidates = []
    
    print(f"Tìm thấy {len(contours)} contours trong ảnh")
    print(f"Template contour area: {cv2.contourArea(template_contour):.1f}")
    
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < 1e3:
            continue
        
        # Lấy thông tin object
        rect = cv2.minAreaRect(cnt)
        (cx, cy), (w, h), angle = rect
        
        if w < h:
            angle = angle + 90
        
        # Vẽ TẤT CẢ contours
        box = cv2.boxPoints(rect)
        box = box.astype(int)
        cv2.drawContours(output_all, [box], 0, (128, 128, 128), 1)  # Xám cho tất cả
        cv2.circle(output_all, (int(cx), int(cy)), 3, (128, 128, 128), -1)
        cv2.putText(output_all, f"{i}", (int(cx), int(cy)),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (128, 128, 128), 1)
        
        # So sánh shape sử dụng matchShapes
        try:
            shape_distance = cv2.matchShapes(template_contour, cnt, cv2.CONTOURS_MATCH_I1, 0)
        except:
            shape_distance = 999.0
        
        candidate_info = {
            'id': i,
            'center': (int(cx), int(cy)),
            'size': (w, h),
            'angle': angle,
            'area': area,
            'shape_distance': shape_distance,
            'shape_match': shape_distance < contour_similarity_threshold,
            'similarity': 0.0,
            'final_match': False
        }
        
        # Nếu shape không match, vẽ màu vàng
        if shape_distance >= contour_similarity_threshold:
            cv2.drawContours(output_all, [box], 0, (0, 255, 255), 2)  # Vàng: shape không match
            candidate_info['reject_reason'] = f"Shape mismatch: {shape_distance:.3f}"
            all_candidates.append(candidate_info)
            continue
        
        # Vẽ màu cam cho shape match
        cv2.drawContours(output_all, [box], 0, (0, 165, 255), 2)  # Cam: shape match, chờ template
        
        # Template matching để xác nhận
        roi_rect = cv2.boundingRect(cnt)
        x, y, roi_w, roi_h = roi_rect
        
        # Đảm bảo ROI không vượt biên
        x = max(0, x)
        y = max(0, y)
        roi_w = min(roi_w, gray.shape[1] - x)
        roi_h = min(roi_h, gray.shape[0] - y)
        
        roi = gray[y:y+roi_h, x:x+roi_w]
        
        if roi.size > 0:
            # Resize ROI về kích thước template
            template_h, template_w = template_gray.shape
            try:
                roi_resized = cv2.resize(roi, (template_w, template_h))
                
                # Template matching
                result = cv2.matchTemplate(roi_resized, template_gray, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(result)
                
                candidate_info['similarity'] = max_val
                
                if max_val >= similarity_threshold:
                    candidate_info['final_match'] = True
                    detected_objects.append({
                        'center': (int(cx), int(cy)),
                        'angle': angle,
                        'similarity': max_val,
                        'shape_similarity': shape_distance,
                        'size': (w, h),
                        'contour': cnt
                    })
                    
                    # Vẽ kết quả FINAL MATCH - màu xanh lá
                    cv2.drawContours(output, [box], 0, (0, 255, 0), 3)
                    cv2.drawContours(output_all, [box], 0, (0, 255, 0), 3)
                    cv2.circle(output, (int(cx), int(cy)), 5, (0, 0, 255), -1)
                    cv2.circle(output_all, (int(cx), int(cy)), 5, (0, 0, 255), -1)
                    
                    # Hiển thị thông tin
                    text = f"FINAL_MATCH x:{int(cx)}, y:{int(cy)}, A:{angle:.1f}"
                    text2 = f"Sim:{max_val:.2f}, Shape:{shape_distance:.3f}"
                    cv2.putText(output, text, (int(cx) - 100, int(cy) - 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    cv2.putText(output, text2, (int(cx) - 100, int(cy) - 15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    cv2.putText(output_all, text, (int(cx) - 100, int(cy) - 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    cv2.putText(output_all, text2, (int(cx) - 100, int(cy) - 15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                else:
                    # Vẽ màu đỏ cho similarity thấp
                    cv2.drawContours(output_all, [box], 0, (0, 0, 255), 2)
                    candidate_info['reject_reason'] = f"Low template similarity: {max_val:.3f}"
                    
                    text = f"LOW_SIM: {max_val:.2f}"
                    cv2.putText(output_all, text, (int(cx) - 50, int(cy) + 15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                
            except Exception as e:
                candidate_info['reject_reason'] = f"Template matching error: {str(e)}"
        else:
            candidate_info['reject_reason'] = "Empty ROI"
        
        all_candidates.append(candidate_info)
    
    # In thông tin debug chi tiết
    print(f"\n=== PHÂN TÍCH SHAPE-BASED CANDIDATES ===")
    for candidate in all_candidates:
        status = "✓ FINAL_MATCH" if candidate['final_match'] else "✗ REJECT"
        reason = candidate.get('reject_reason', 'Unknown')
        print(f"ID {candidate['id']:2d}: {status:12s} | Center: {candidate['center']} | "
              f"Area: {candidate['area']:.1f} | Shape: {candidate['shape_distance']:.3f} | "
              f"Template Sim: {candidate['similarity']:.3f} | Reason: {reason}")
    
    # Hiển thị kết quả
    cv2.imshow("Original", image)
    cv2.imshow("Template", template)
    cv2.imshow("Image Threshold", thresh)
    cv2.imshow("Template Threshold", thresh_template)
    cv2.imshow("All Contours Analysis (Debug)", output_all)  # Tất cả contours với màu phân loại
    cv2.imshow("Shape-based Template Matching", output)  # Chỉ final matches
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    return detected_objects


if __name__ == "__main__":
    image_path = "images/Image_20250819164054900.bmp"
    template_path = "images/Image_20250819164137347.bmp"  # Đường dẫn đến template
    
    print("=== Template Matching cơ bản ===")
    try:
        results1 = template_based_detection(image_path, template_path)
        print(f"Tìm thấy {len(results1)} object:")
        for i, obj in enumerate(results1):
            print(f"Object {i+1}: Tâm {obj['center']}, Góc {obj['angle']:.1f}°, Similarity {obj['similarity']:.3f}")
    except Exception as e:
        print(f"Lỗi: {e}")
    
    print("\n=== Shape-based Template Matching ===")
    try:
        results2 = shape_based_template_matching(image_path, template_path)
        print(f"Tìm thấy {len(results2)} object:")
        for i, obj in enumerate(results2):
            print(f"Object {i+1}: Tâm {obj['center']}, Góc {obj['angle']:.1f}°, "
                  f"Similarity {obj['similarity']:.3f}, Shape {obj['shape_similarity']:.3f}")
    except Exception as e:
        print(f"Lỗi: {e}")