import cv2
import numpy as np
import glob
import os
import pickle

class CameraCalibrator:
    def __init__(self, checkerboard_size=(9, 6), square_size=1.0):
        """
        Khởi tạo camera calibrator
        
        Args:
            checkerboard_size: Tuple (width, height) - số góc trong của bàn cờ
            square_size: Kích thước thực tế của mỗi ô vuông (mm hoặc cm)
        """
        self.checkerboard_size = checkerboard_size
        self.square_size = square_size
        
        # Chuẩn bị các điểm 3D của bàn cờ
        self.objp = np.zeros((checkerboard_size[0] * checkerboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:checkerboard_size[0], 0:checkerboard_size[1]].T.reshape(-1, 2)
        self.objp *= square_size
        
        # Danh sách lưu các điểm
        self.objpoints = []  # Điểm 3D trong không gian thực
        self.imgpoints = []  # Điểm 2D trong ảnh
        
        # Thông số camera sau khi calibrate
        self.camera_matrix = None
        self.dist_coeffs = None
        self.rvecs = None
        self.tvecs = None
        
    def collect_calibration_images(self, images_path):
        """
        Thu thập ảnh từ thư mục để calibration
        
        Args:
            images_path: Đường dẫn đến thư mục chứa ảnh bàn cờ
        """
        # Lấy danh sách tất cả ảnh
        images = glob.glob(os.path.join(images_path, '*.jpg'))
        images.extend(glob.glob(os.path.join(images_path, '*.png')))
        images.extend(glob.glob(os.path.join(images_path, '*.jpeg')))
        images.extend(glob.glob(os.path.join(images_path, '*.bmp')))
        
        print(f"Tìm thấy {len(images)} ảnh để calibration")
        
        successful_images = 0
        
        for img_path in images:
            img = cv2.imread(img_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Tìm góc của bàn cờ
            ret, corners = cv2.findChessboardCorners(gray, self.checkerboard_size, None)
            
            if ret:
                self.objpoints.append(self.objp)
                
                # Tối ưu hóa vị trí góc
                corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), 
                                          criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
                self.imgpoints.append(corners2)
                
                # Vẽ và hiển thị góc (tùy chọn)
                img_with_corners = cv2.drawChessboardCorners(img, self.checkerboard_size, corners2, ret)
                cv2.imshow('Checkerboard Corners', cv2.resize(img_with_corners, (800, 600)))
                cv2.waitKey(100)
                
                successful_images += 1
                print(f"✓ Phát hiện thành công bàn cờ trong: {os.path.basename(img_path)}")
            else:
                print(f"✗ Không phát hiện được bàn cờ trong: {os.path.basename(img_path)}")
        
        cv2.destroyAllWindows()
        print(f"Tổng cộng {successful_images}/{len(images)} ảnh hợp lệ để calibration")
        
        return successful_images > 0
    
    def calibrate_camera(self, img_shape):
        """
        Thực hiện calibration camera
        
        Args:
            img_shape: Tuple (height, width) của ảnh
        """
        if len(self.objpoints) == 0:
            print("Không có dữ liệu để calibration!")
            return False
        
        print("Đang thực hiện camera calibration...")
        
        # Thực hiện calibration
        ret, self.camera_matrix, self.dist_coeffs, self.rvecs, self.tvecs = cv2.calibrateCamera(
            self.objpoints, self.imgpoints, img_shape[::-1], None, None)
        
        if ret:
            print("✓ Camera calibration thành công!")
            print("\nMa trận intrinsic (K):")
            print(self.camera_matrix)
            print(f"\nFocal length: fx={self.camera_matrix[0,0]:.2f}, fy={self.camera_matrix[1,1]:.2f}")
            print(f"Principal point: cx={self.camera_matrix[0,2]:.2f}, cy={self.camera_matrix[1,2]:.2f}")
            print("\nHệ số méo (distortion coefficients):")
            print(self.dist_coeffs.ravel())
            
            # Tính toán reprojection error
            total_error = self.calculate_reprojection_error()
            print(f"\nReprojection error: {total_error:.3f} pixels")
            
            return True
        else:
            print("✗ Camera calibration thất bại!")
            return False
    
    def calculate_reprojection_error(self):
        """Tính toán reprojection error để đánh giá chất lượng calibration"""
        total_error = 0
        for i in range(len(self.objpoints)):
            imgpoints2, _ = cv2.projectPoints(self.objpoints[i], self.rvecs[i], 
                                            self.tvecs[i], self.camera_matrix, self.dist_coeffs)
            error = cv2.norm(self.imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            total_error += error
        
        return total_error / len(self.objpoints)
    
    def save_calibration(self, filename='camera_calibration.pkl'):
        """Lưu kết quả calibration"""
        calibration_data = {
            'camera_matrix': self.camera_matrix,
            'dist_coeffs': self.dist_coeffs,
            'rvecs': self.rvecs,
            'tvecs': self.tvecs,
            'checkerboard_size': self.checkerboard_size,
            'square_size': self.square_size
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(calibration_data, f)
        print(f"Đã lưu calibration vào {filename}")
    
    def load_calibration(self, filename='camera_calibration.pkl'):
        """Tải kết quả calibration"""
        try:
            with open(filename, 'rb') as f:
                calibration_data = pickle.load(f)
            
            self.camera_matrix = calibration_data['camera_matrix']
            self.dist_coeffs = calibration_data['dist_coeffs']
            self.rvecs = calibration_data['rvecs']
            self.tvecs = calibration_data['tvecs']
            self.checkerboard_size = calibration_data['checkerboard_size']
            self.square_size = calibration_data['square_size']
            
            print(f"Đã tải calibration từ {filename}")
            return True
        except FileNotFoundError:
            print(f"Không tìm thấy file {filename}")
            return False
    
    def undistort_image(self, img):
        """
        Undistort ảnh sử dụng thông số đã calibrate
        
        Args:
            img: Ảnh đầu vào
        Returns:
            Ảnh đã được undistort
        """
        if self.camera_matrix is None or self.dist_coeffs is None:
            print("Chưa có thông số calibration!")
            return img
        
        h, w = img.shape[:2]
        
        # Tính toán optimal camera matrix
        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix, self.dist_coeffs, (w, h), 1, (w, h))
        
        # Undistort ảnh
        dst = cv2.undistort(img, self.camera_matrix, self.dist_coeffs, None, newcameramtx)
        
        # Crop ảnh theo ROI
        x, y, w, h = roi
        dst = dst[y:y+h, x:x+w]
        
        return dst
    
    def undistort_image_remap(self, img):
        """
        Undistort ảnh bằng phương pháp remap (nhanh hơn cho video)
        
        Args:
            img: Ảnh đầu vào
        Returns:
            Ảnh đã được undistort
        """
        if self.camera_matrix is None or self.dist_coeffs is None:
            print("Chưa có thông số calibration!")
            return img
        
        h, w = img.shape[:2]
        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix, self.dist_coeffs, (w, h), 1, (w, h))
        
        # Tạo undistortion maps
        mapx, mapy = cv2.initUndistortRectifyMap(
            self.camera_matrix, self.dist_coeffs, None, newcameramtx, (w, h), 5)
        
        # Áp dụng undistortion
        dst = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR)
        
        # Crop ảnh theo ROI
        x, y, w, h = roi
        dst = dst[y:y+h, x:x+w]
        
        return dst

def main():
    """Hàm main để demo việc sử dụng"""
    
    # Khởi tạo calibrator
    # Thay đổi checkerboard_size theo bàn cờ của bạn
    calibrator = CameraCalibrator(checkerboard_size=(9, 6), square_size=25.0)  # 25mm mỗi ô
    
    # Đường dẫn đến thư mục chứa ảnh bàn cờ
    images_path = "calibration_images/"
    
    # Kiểm tra xem đã có calibration data chưa
    if calibrator.load_calibration():
        print("Sử dụng calibration data có sẵn")
    else:
        print("Thực hiện calibration mới...")
        
        # Thu thập ảnh calibration
        if not calibrator.collect_calibration_images(images_path):
            print("Không thể thu thập đủ ảnh calibration!")
            return
        
        # Đọc một ảnh để lấy kích thước
        sample_img = cv2.imread(glob.glob(os.path.join(images_path, '*'))[0])
        img_shape = sample_img.shape[:2]
        
        # Thực hiện calibration
        if not calibrator.calibrate_camera(img_shape):
            return
        
        # Lưu kết quả
        calibrator.save_calibration()
    
    # Demo undistort ảnh
    print("\nDemo undistort ảnh...")
    
    # Đọc ảnh test
    test_image_path = input("Nhập đường dẫn ảnh để test undistort (Enter để bỏ qua): ").strip()
    
    if test_image_path and os.path.exists(test_image_path):
        img = cv2.imread(test_image_path)
        
        # Undistort ảnh
        undistorted = calibrator.undistort_image(img)
        
        # Hiển thị kết quả
        comparison = np.hstack((cv2.resize(img, (400, 300)), 
                              cv2.resize(undistorted, (400, 300))))
        
        cv2.putText(comparison, 'Original', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(comparison, 'Undistorted', (410, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Original vs Undistorted', comparison)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        # Lưu ảnh kết quả
        cv2.imwrite('undistorted_result.jpg', undistorted)
        print("Đã lưu ảnh undistorted vào undistorted_result.jpg")
    
    print("Hoàn thành!")

if __name__ == "__main__":
    main()