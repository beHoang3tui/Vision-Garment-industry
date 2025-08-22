import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pillow_heif
import svgpathtools
from scipy.spatial import cKDTree
import os
import time
from datetime import datetime
from matplotlib.patches import Rectangle

class FabricQCCore:
    def __init__(self):
        pass
    
    def load_image(self, image_path):
        """Load image from various formats"""
        if image_path.lower().endswith(".heic"):
            heif_file = pillow_heif.read_heif(image_path)
            img = Image.frombytes(heif_file.mode, heif_file.size, heif_file.data)
        else:
            img = Image.open(image_path)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    
    def extract_contour(self, img, px2mm):
        """Extract contour from image"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(contours, key=cv2.contourArea)
        bbox = cv2.boundingRect(cnt)
        cnt = cnt.squeeze() * px2mm
        return cnt, bbox
    
    def load_svg_contour(self, svg_file):
        """Load contour from SVG file"""
        paths, _ = svgpathtools.svg2paths(svg_file)
        pts = []
        for path in paths:
            for seg in path:
                for t in np.linspace(0, 1, 50):
                    pt = seg.point(t)
                    pts.append([pt.real, pt.imag])
        return np.array(pts)
    
    def resample_contour(self, contour, n=500):
        """Resample contour to have uniform point distribution"""
        length = np.cumsum(np.r_[0, np.linalg.norm(np.diff(contour, axis=0), axis=1)])
        length = length / length[-1]
        interp_x = np.interp(np.linspace(0,1,n), length, contour[:,0])
        interp_y = np.interp(np.linspace(0,1,n), length, contour[:,1])
        return np.vstack([interp_x, interp_y]).T
    
    def icp(self, A, B, max_iter=50, tolerance=1e-6):
        """Iterative Closest Point algorithm for alignment"""
        src, dst = np.copy(A), np.copy(B)
        prev_error = float('inf')
        for _ in range(max_iter):
            tree = cKDTree(dst)
            distances, idx = tree.query(src, k=1)
            current_error = np.mean(distances)
            if abs(prev_error - current_error) < tolerance:
                break
            prev_error = current_error

            matched_dst = dst[idx]
            mu_src, mu_dst = np.mean(src, 0), np.mean(matched_dst, 0)
            H = (src - mu_src).T @ (matched_dst - mu_dst)
            U, _, Vt = np.linalg.svd(H)
            R = Vt.T @ U.T
            t = mu_dst - R @ mu_src
            src = (R @ src.T).T + t
        return src
    
    def compute_error(self, A, B):
        """Compute distance errors between two point sets"""
        tree = cKDTree(B)
        dists, _ = tree.query(A)
        return dists
    
    def perform_comparison(self, image_path, template_path, px2mm=0.06536, threshold=5.0):
        """Perform the actual comparison"""
        # Load image
        img = self.load_image(image_path)
        
        # Extract contour and bounding box
        contour_real, bbox = self.extract_contour(img, px2mm)
        
        # Load template
        contour_template = self.load_svg_contour(template_path)
        
        # Resample contours
        resampled_real = self.resample_contour(contour_real)
        resampled_template = self.resample_contour(contour_template)
        
        # Align template to real using ICP
        aligned_template = self.icp(resampled_template, resampled_real)
        
        # Compute errors
        errors = self.compute_error(resampled_real, aligned_template)
        
        # Calculate statistics
        mean_error = np.mean(errors)
        max_error = np.max(errors)
        min_error = np.min(errors)
        std_error = np.std(errors)
        
        # Count points within threshold
        points_within_threshold = np.sum(errors <= threshold)
        total_points = len(errors)
        accuracy_percentage = (points_within_threshold / total_points) * 100
        
        # Determine pass/fail
        passed = max_error <= threshold
        
        # Compute rotation angle alpha
        original_template = resampled_template
        mu_orig = np.mean(original_template, axis=0)
        mu_aligned = np.mean(aligned_template, axis=0)
        H = (original_template - mu_orig).T @ (aligned_template - mu_aligned)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        alpha = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
        
        return {
            'img': img,
            'contour_real': resampled_real,
            'aligned_template': aligned_template,
            'errors': errors,
            'mean_error': mean_error,
            'max_error': max_error,
            'min_error': min_error,
            'std_error': std_error,
            'accuracy_percentage': accuracy_percentage,
            'points_within_threshold': points_within_threshold,
            'total_points': total_points,
            'threshold': threshold,
            'passed': passed,
            'bbox': bbox,
            'alpha': alpha,
            'px2mm': px2mm
        }
    
    def print_results(self, result, image_path, template_path, processing_time):
        """Print comparison results to console"""
        print("=== Fabric Quality Control Results ===")
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Template: {os.path.basename(template_path)}")
        print(f"Image: {os.path.basename(image_path)}")
        print()
        
        print("Error Statistics:")
        print(f"  Mean Error: {result['mean_error']:.3f} mm")
        print(f"  Max Error: {result['max_error']:.3f} mm")
        print(f"  Min Error: {result['min_error']:.3f} mm")
        print(f"  Std Dev: {result['std_error']:.3f} mm")
        print()
        
        print("Quality Assessment:")
        print(f"  Threshold: {result['threshold']:.1f} mm")
        print(f"  Points within threshold: {result['points_within_threshold']}/{result['total_points']}")
        print(f"  Accuracy: {result['accuracy_percentage']:.1f}%")
        print(f"  Rotation angle (α): {result['alpha']:.2f}°")
        print()
        
        print(f"Processing Time: {processing_time:.3f} seconds")
        print()
        
        if result['passed']:
            print("✅ PASSED - Product meets quality standards")
        else:
            print("❌ FAILED - Product exceeds tolerance limits")
        print("=" * 40)
    
    def visualize_comparison(self, result, save_path=None):
        """Create visualization of the comparison"""
        plt.figure(figsize=(12, 10))
        
        img = result['img']
        contour_real = result['contour_real']
        aligned_template = result['aligned_template']
        errors = result['errors']
        threshold = result['threshold']
        bbox = result['bbox']
        alpha = result['alpha']
        px2mm = result['px2mm']
        
        # Convert image to RGB for matplotlib
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Display the original image
        height, width = img_rgb.shape[:2]
        plt.imshow(img_rgb, extent=[0, width * px2mm, height * px2mm, 0], 
                   aspect='auto')
        
        # Draw bounding box
        x, y, w, h = bbox
        rect = Rectangle((x * px2mm, (y + h) * px2mm), 
                        w * px2mm, -h * px2mm, 
                        linewidth=2, edgecolor='yellow', facecolor='none', alpha=0.7)
        plt.gca().add_patch(rect)
        
        # Plot aligned template (blue line)
        plt.plot(aligned_template[:,0], aligned_template[:,1], 'b-', 
                linewidth=2, label="Template", alpha=0.7)
        
        # Plot real contour with color coding based on error
        for i in range(len(contour_real)-1):
            color = 'g' if errors[i] <= threshold else 'r'
            plt.plot(contour_real[i:i+2,0], contour_real[i:i+2,1], color, 
                    linewidth=1.5, alpha=0.8)
        
        # Create legend
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        legend_elements = [
            Line2D([0], [0], color='blue', linestyle='-', label='Template'),
            Line2D([0], [0], color='green', linestyle='-', label=f'≤{threshold}mm'),
            Line2D([0], [0], color='red', linestyle='-', label=f'>{threshold}mm'),
            Patch(facecolor='none', edgecolor='yellow', label='Bounding Box')
        ]
        plt.legend(handles=legend_elements, loc='upper left', fontsize=10, framealpha=0.8)
        
        # Add rotation angle text
        plt.text(0.99, 0.01, f'α: {alpha:.2f}°', 
                transform=plt.gca().transAxes, fontsize=12, 
                verticalalignment='bottom', horizontalalignment='right', 
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
        
        # Set labels and title
        plt.xlabel('X (mm)', fontsize=12)
        plt.ylabel('Y (mm)', fontsize=12)
        plt.title(f"Fabric Quality Comparison\n"
                 f"Accuracy: {result['accuracy_percentage']:.1f}% | "
                 f"Max Error: {result['max_error']:.2f}mm", fontsize=14)
        
        plt.gca().set_aspect('equal', adjustable='box')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        
        plt.show()

def main():
    
    template_file = 'template.svg'
    image_file = 'images/case1/IMG_3205.HEIC'

    # Parameters (can be modified as needed)
    px2mm = 0.06536  # Pixel to millimeter conversion
    threshold = 5.0  # Threshold in mm
    
    # Check if files exist
    if not os.path.exists(template_file):
        print(f"Error: Template file '{template_file}' not found")
        return
    
    if not os.path.exists(image_file):
        print(f"Error: Image file '{image_file}' not found")
        return
    
    # Initialize QC system
    qc = FabricQCCore()
    
    try:
        print(f"Processing comparison...")
        print(f"Template: {template_file}")
        print(f"Image: {image_file}")
        print(f"Pixel to MM: {px2mm}")
        print(f"Threshold: {threshold} mm")
        print("-" * 40)
        
        # Perform comparison
        start_time = time.time()
        result = qc.perform_comparison(image_file, template_file, px2mm, threshold)
        end_time = time.time()
        processing_time = end_time - start_time
        
        # Print results
        qc.print_results(result, image_file, template_file, processing_time)
        
        # Create visualization
        qc.visualize_comparison(result)
        
    except Exception as e:
        print(f"Error during processing: {str(e)}")

if __name__ == "__main__":
    main()