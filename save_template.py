import cv2
import numpy as np
import svgwrite

def save_contour_as_svg(image_path, svg_out, px2mm=0.05):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea).squeeze() * px2mm  # pixel → mm
    
    dwg = svgwrite.Drawing(svg_out)
    dwg.add(dwg.polyline(points=[tuple(p) for p in cnt], fill="none", stroke="black"))
    dwg.save()
    print(f"✅ Saved template to {svg_out}")

# Ví dụ tạo file template từ ảnh chuẩn
save_contour_as_svg("template4.jpg", "template4.svg", px2mm=0.06536)
