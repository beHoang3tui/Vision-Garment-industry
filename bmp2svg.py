import cv2
import numpy as np
import svgwrite
import os

def save_contour_as_svg(image_path, svg_out, px2mm=0.05):
    """Convert BMP image to SVG by extracting the main contour"""
    # Check if input file exists and is a BMP
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Input file {image_path} does not exist")
    if not image_path.lower().endswith(('.bmp')):
        raise ValueError("Input file must be a BMP image")

    # Read image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to load image {image_path}")

    # Apply Otsu's thresholding
    _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Find contours
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("No contours found in the image")

    # Get the largest contour
    cnt = max(contours, key=cv2.contourArea).squeeze() * px2mm  # Convert to mm

    # Create SVG
    dwg = svgwrite.Drawing(svg_out)
    dwg.add(dwg.polyline(points=[tuple(p) for p in cnt], fill="none", stroke="black"))
    dwg.save()

    print(f"✅ Saved template to {svg_out}")

if __name__ == "__main__":
    try:
        # Example usage: convert BMP to SVG
        save_contour_as_svg("Image_20250820182906602.bmp", "template4.svg", px2mm=0.06536)
    except Exception as e:
        print(f"❌ Error: {str(e)}")