import cv2
import numpy as np


def object_dectect(image_path):
    image = cv2.imread(image_path) 
    if image is None:
        raise ValueError("Không load được ảnh BMP!")

    output = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    output_data = []

    for cnt in contours:
        if cv2.contourArea(cnt) < 1e5:
            continue
        rect = cv2.minAreaRect(cnt)  
        (cx, cy), (w, h), angle = rect

        if w < h:
            angle = angle + 90

        box = cv2.boxPoints(rect)
        box = box.astype(int)

        output_data.append([int(cx), int(cy), angle])

        cv2.drawContours(output, [box], 0, (0, 255, 0), 2)

        # Vẽ tâm object
        cv2.circle(output, (int(cx), int(cy)), 5, (0, 0, 255), -1)

        # In thông tin: tọa độ gốc (0,0) là top-left
        text = f"x:{int(cx)}, y:{int(cy)}, Angle:{angle:.1f}"
        cv2.putText(output, text, (int(cx) - 50, int(cy) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Hiển thị kết quả
    cv2.imshow("Original", image)
    cv2.imshow("Threshold", thresh)
    cv2.imshow("Detected Objects + Orientation", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return output_data

if __name__ == "__main__":
    image_path = "images/Image_20250819164054900.bmp"
    print(object_dectect(image_path))
