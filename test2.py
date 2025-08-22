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

class FabricQCApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fabric Quality Control System")
        self.root.geometry("1400x900")
        self.root.configure(bg='#f0f0f0')
        
        # Variables
        self.template_path = tk.StringVar()
        self.image_path = tk.StringVar()
        self.px2mm = tk.DoubleVar(value=0.06536)
        self.threshold = tk.DoubleVar(value=5.0)
        self.current_image = None  # Store the current image for visualization

        self.time_solve = 0.00
        # Template management
        self.templates = {}
        self.load_templates()
        
        self.create_widgets()
        
    def create_widgets(self):
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="Fabric Quality Control System", 
                               font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Control panel
        self.create_control_panel(main_frame)
        
        # Results panel
        self.create_results_panel(main_frame)
        
    def create_control_panel(self, parent):
        # Control frame
        control_frame = ttk.LabelFrame(parent, text="Control Panel", padding="10")
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N), padx=(0, 10))
        
        row = 0
        
        # Template section
        ttk.Label(control_frame, text="Template Management", 
                 font=('Arial', 12, 'bold')).grid(row=row, column=0, columnspan=3, sticky=tk.W, pady=(0, 10))
        row += 1
        
        # Template selection
        ttk.Label(control_frame, text="Select Template:").grid(row=row, column=0, sticky=tk.W, pady=5)
        self.template_combo = ttk.Combobox(control_frame, values=list(self.templates.keys()), 
                                          width=25, state="readonly")
        self.template_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), padx=(5, 0), pady=5)
        self.template_combo.bind('<<ComboboxSelected>>', self.on_template_selected)
        row += 1
        
        # Template buttons
        template_btn_frame = ttk.Frame(control_frame)
        template_btn_frame.grid(row=row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Button(template_btn_frame, text="Upload Template (SVG)", 
                  command=self.upload_template_svg).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(template_btn_frame, text="Create from Image", 
                  command=self.create_template_from_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(template_btn_frame, text="Delete Template", 
                  command=self.delete_template).pack(side=tk.LEFT, padx=5)
        row += 1
        
        # Separator
        ttk.Separator(control_frame, orient='horizontal').grid(row=row, column=0, columnspan=3, 
                                                              sticky=(tk.W, tk.E), pady=15)
        row += 1
        
        # Image section
        ttk.Label(control_frame, text="Image Comparison", 
                 font=('Arial', 12, 'bold')).grid(row=row, column=0, columnspan=3, sticky=tk.W, pady=(0, 10))
        row += 1
        
        # Image upload
        ttk.Label(control_frame, text="Product Image:").grid(row=row, column=0, sticky=tk.W, pady=5)
        ttk.Entry(control_frame, textvariable=self.image_path, width=30, state="readonly").grid(
            row=row, column=1, sticky=(tk.W, tk.E), padx=(5, 0), pady=5)
        ttk.Button(control_frame, text="Browse", 
                  command=self.browse_image).grid(row=row, column=2, padx=(5, 0), pady=5)
        row += 1
        
        # Parameters
        ttk.Label(control_frame, text="Pixel to MM:").grid(row=row, column=0, sticky=tk.W, pady=5)
        px2mm_spinbox = ttk.Spinbox(control_frame, from_=0.01, to=1.0, increment=0.001, 
                                   textvariable=self.px2mm, width=10, format="%.4f")
        px2mm_spinbox.grid(row=row, column=1, sticky=tk.W, padx=(5, 0), pady=5)
        row += 1
        
        ttk.Label(control_frame, text="Threshold (mm):").grid(row=row, column=0, sticky=tk.W, pady=5)
        threshold_spinbox = ttk.Spinbox(control_frame, from_=0.1, to=20.0, increment=0.1, 
                                       textvariable=self.threshold, width=10, format="%.1f")
        threshold_spinbox.grid(row=row, column=1, sticky=tk.W, padx=(5, 0), pady=5)
        row += 1
        
        # Compare button
        compare_btn = ttk.Button(control_frame, text="Compare", command=self.compare_images,
                                style='Accent.TButton')
        compare_btn.grid(row=row, column=0, columnspan=3, pady=20)
        row += 1
        
        # Results display
        ttk.Label(control_frame, text="Results", 
                 font=('Arial', 12, 'bold')).grid(row=row, column=0, columnspan=3, sticky=tk.W, pady=(10, 5))
        row += 1
        
        self.results_text = tk.Text(control_frame, height=8, width=40, font=('Consolas', 10))
        scrollbar = ttk.Scrollbar(control_frame, orient="vertical", command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=scrollbar.set)
        
        self.results_text.grid(row=row, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        scrollbar.grid(row=row, column=2, sticky=(tk.N, tk.S), padx=(5, 0), pady=5)
        
        # Configure column weights
        control_frame.columnconfigure(1, weight=1)
        
    def create_results_panel(self, parent):
        # Results frame
        results_frame = ttk.LabelFrame(parent, text="Visualization", padding="10")
        results_frame.grid(row=1, column=1, rowspan=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Create matplotlib figure
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.canvas = FigureCanvasTkAgg(self.fig, results_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initialize empty plot
        self.ax.text(0.5, 0.5, 'Upload template and image to start comparison', 
                    ha='center', va='center', transform=self.ax.transAxes, fontsize=12)
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.canvas.draw()
    
    def load_templates(self):
        """Load saved templates from file"""
        try:
            if os.path.exists('templates.json'):
                with open('templates.json', 'r') as f:
                    self.templates = json.load(f)
        except:
            self.templates = {}
    
    def save_templates(self):
        """Save templates to file"""
        try:
            with open('templates.json', 'w') as f:
                json.dump(self.templates, f)
        except:
            pass
    
    def upload_template_svg(self):
        """Upload an SVG template file"""
        file_path = filedialog.askopenfilename(
            title="Select SVG Template",
            filetypes=[("SVG files", "*.svg"), ("All files", "*.*")]
        )
        
        if file_path:
            name = tk.simpledialog.askstring("Template Name", "Enter template name:")
            if name:
                self.templates[name] = file_path
                self.save_templates()
                self.template_combo['values'] = list(self.templates.keys())
                self.template_combo.set(name)
                self.template_path.set(file_path)
                messagebox.showinfo("Success", f"Template '{name}' uploaded successfully!")
    
    def create_template_from_image(self):
        """Create template from image file"""
        image_file = filedialog.askopenfilename(
            title="Select Template Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.heic"), ("All files", "*.*")]
        )
        
        if not image_file:
            return
            
        # Get parameters
        dialog = TemplateCreationDialog(self.root)
        self.root.wait_window(dialog.dialog)
        
        if dialog.result:
            name, px2mm_val = dialog.result
            
            try:
                # Create SVG template
                svg_path = f"templates/{name}.svg"
                os.makedirs("templates", exist_ok=True)
                
                self.save_contour_as_svg(image_file, svg_path, px2mm_val)
                
                self.templates[name] = svg_path
                self.save_templates()
                self.template_combo['values'] = list(self.templates.keys())
                self.template_combo.set(name)
                self.template_path.set(svg_path)
                
                messagebox.showinfo("Success", f"Template '{name}' created successfully!")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to create template: {str(e)}")
    
    def delete_template(self):
        """Delete selected template"""
        current = self.template_combo.get()
        if not current:
            messagebox.showwarning("Warning", "Please select a template to delete")
            return
            
        if messagebox.askyesno("Confirm Delete", f"Delete template '{current}'?"):
            try:
                # Delete file if it exists
                if current in self.templates:
                    file_path = self.templates[current]
                    if os.path.exists(file_path) and file_path.startswith("templates/"):
                        os.remove(file_path)
                    
                    del self.templates[current]
                    self.save_templates()
                    
                self.template_combo['values'] = list(self.templates.keys())
                self.template_combo.set('')
                self.template_path.set('')
                
                messagebox.showinfo("Success", f"Template '{current}' deleted successfully!")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to delete template: {str(e)}")
    
    def on_template_selected(self, event):
        """Handle template selection"""
        selected = self.template_combo.get()
        if selected in self.templates:
            self.template_path.set(self.templates[selected])
    
    def browse_image(self):
        """Browse for image file"""
        file_path = filedialog.askopenfilename(
            title="Select Product Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.heic"), ("All files", "*.*")]
        )
        if file_path:
            self.image_path.set(file_path)
    
    def compare_images(self):
        """Main comparison function"""
        if not self.template_path.get():
            messagebox.showwarning("Warning", "Please select a template")
            return
            
        if not self.image_path.get():
            messagebox.showwarning("Warning", "Please select an image")
            return
        
        try:
            # Clear previous results
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, "Processing...\n")
            self.root.update()
            start_time = time.time()
            
            # Perform comparison
            result = self.perform_comparison(
                self.image_path.get(),
                self.template_path.get(),
                self.px2mm.get(),
                self.threshold.get()
            )
            end_time = time.time()
            self.time_solve = end_time - start_time
            
            # Display results
            self.display_results(result)
            
        except Exception as e:
            messagebox.showerror("Error", f"Comparison failed: {str(e)}")
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, f"Error: {str(e)}\n")
    
    def perform_comparison(self, image_path, template_path, px2mm, threshold):
        """Perform the actual comparison"""
        # Load image
        img = self.load_image(image_path)
        self.current_image = img.copy()  # Store the image for visualization
        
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
            'alpha': alpha
        }
    
    def display_results(self, result):
        """Display comparison results"""
        # Clear results text
        self.results_text.delete(1.0, tk.END)
        
        # Format results
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        results_text = f"=== Comparison Results ===\n"
        results_text += f"Time: {timestamp}\n"
        results_text += f"Template: {self.template_combo.get()}\n"
        results_text += f"Image: {os.path.basename(self.image_path.get())}\n\n"
        
        results_text += f"Error Statistics:\n"
        results_text += f"  Mean Error: {result['mean_error']:.3f} mm\n"
        results_text += f"  Max Error: {result['max_error']:.3f} mm\n"
        results_text += f"  Min Error: {result['min_error']:.3f} mm\n"
        results_text += f"  Std Dev: {result['std_error']:.3f} mm\n\n"
        
        results_text += f"Quality Assessment:\n"
        results_text += f"  Threshold: {result['threshold']:.1f} mm\n"
        results_text += f"  Points within threshold: {result['points_within_threshold']}/{result['total_points']}\n"
        results_text += f"  Accuracy: {result['accuracy_percentage']:.1f}%\n\n"
        
        results_text += f"Time: {self.time_solve:.3f} seconds\n"
        
        if result['passed']:
            results_text += "✅ PASSED - Product meets quality standards\n"
        else:
            results_text += "❌ FAILED - Product exceeds tolerance limits\n"
        
        self.results_text.insert(tk.END, results_text)
        
        # Update visualization
        self.visualize_comparison(result)
    
    def visualize_comparison(self, result):
        """Create visualization of the comparison"""
        self.ax.clear()
        
        contour_real = result['contour_real']
        aligned_template = result['aligned_template']
        errors = result['errors']
        threshold = result['threshold']
        bbox = result['bbox']
        alpha = result['alpha']
        
        # Convert image to RGB for matplotlib
        img_rgb = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
        
        # Display the original image with tighter layout
        height, width = img_rgb.shape[:2]
        self.ax.imshow(img_rgb, extent=[0, width * self.px2mm.get(), height * self.px2mm.get(), 0], 
                    aspect='auto')
        
        # Draw bounding box
        x, y, w, h = bbox
        rect = plt.Rectangle((x * self.px2mm.get(), (y + h) * self.px2mm.get()), 
                            w * self.px2mm.get(), -h * self.px2mm.get(), 
                            linewidth=2, edgecolor='y', facecolor='none', alpha=0.7)
        self.ax.add_patch(rect)
        
        # Plot aligned template (blue line)
        self.ax.plot(aligned_template[:,0], aligned_template[:,1], 'b-', 
                    linewidth=2, label="Template", alpha=0.7)
        
        # Plot real contour with color coding based on error
        for i in range(len(contour_real)-1):
            color = 'g' if errors[i] <= threshold else 'r'
            self.ax.plot(contour_real[i:i+2,0], contour_real[i:i+2,1], color, 
                        linewidth=1.5, alpha=0.8)
        
        
        legend_elements = [
            Line2D([0], [0], color='blue', linestyle='-', label='Template'),
            Line2D([0], [0], color='green', linestyle='-', label=f'≤{threshold}mm'),
            Line2D([0], [0], color='red', linestyle='-', label=f'>{threshold}mm'),
            Patch(facecolor='none', edgecolor='yellow', label='Bounding Box')
        ]
        self.ax.legend(handles=legend_elements, loc='upper left', fontsize=4, framealpha=0.8, 
                    bbox_to_anchor=(0.01, 0.99), ncol=1)
        
        # Add rotation angle text in a non-intrusive position
        self.ax.text(0.99, 0.01, f'α: {alpha:.2f}°', 
                    transform=self.ax.transAxes, fontsize=10, 
                    verticalalignment='bottom', horizontalalignment='right', 
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
        
        # Set minimal labels and title
        self.ax.set_xlabel('X (mm)', fontsize=10)
        self.ax.set_ylabel('Y (mm)', fontsize=10)
        self.ax.set_title(f"Quality: {result['accuracy_percentage']:.1f}% | Max Error: {result['max_error']:.2f}mm", 
                        fontsize=10, pad=5)
        
        # Adjust layout to maximize image area
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.tick_params(axis='both', which='both', labelsize=8)
        plt.tight_layout(pad=0.5)
        
        # Remove grid for cleaner look
        self.ax.grid(False)
        
        # Refresh canvas
        self.canvas.draw()
    
    # ===== Core processing functions =====
    def load_image(self, image_path):
        """Load image from various formats"""
        if image_path.lower().endswith(".heic"):
            heif_file = pillow_heif.read_heif(image_path)
            img = Image.frombytes(heif_file.mode, heif_file.size, heif_file.data)
        else:
            img = Image.open(image_path)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    
    def extract_contour(self, img, px2mm):
        lower_color, upper_color =  np.array([0, 0, 200]) , np.array([180, 50, 255])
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
        
        return cnt_mm, bbox
    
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
    
    def save_contour_as_svg(self, image_path, svg_out, px2mm=0.05):
        """Create SVG template from image"""
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(contours, key=cv2.contourArea).squeeze() * px2mm
        
        dwg = svgwrite.Drawing(svg_out)
        dwg.add(dwg.polyline(points=[tuple(p) for p in cnt], fill="none", stroke="black"))
        dwg.save()

class TemplateCreationDialog:
    def __init__(self, parent):
        self.result = None
        
        self.dialog = tk.Toplevel(parent)
        self.dialog.title("Create Template")
        self.dialog.geometry("300x150")
        self.dialog.resizable(False, False)
        self.dialog.transient(parent)
        self.dialog.grab_set()
        
        # Center the dialog
        self.dialog.geometry("+{}+{}".format(
            parent.winfo_rootx() + 50,
            parent.winfo_rooty() + 50
        ))
        
        # Variables
        self.name_var = tk.StringVar()
        self.px2mm_var = tk.DoubleVar(value=0.05)
        
        # Create widgets
        frame = ttk.Frame(self.dialog, padding="10")
        frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(frame, text="Template Name:").grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Entry(frame, textvariable=self.name_var, width=20).grid(row=0, column=1, padx=(5, 0), pady=5)
        
        ttk.Label(frame, text="Pixel to MM:").grid(row=1, column=0, sticky=tk.W, pady=5)
        ttk.Spinbox(frame, from_=0.01, to=1.0, increment=0.001, 
                   textvariable=self.px2mm_var, width=15, format="%.4f").grid(row=1, column=1, padx=(5, 0), pady=5)
        
        btn_frame = ttk.Frame(frame)
        btn_frame.grid(row=2, column=0, columnspan=2, pady=15)
        
        ttk.Button(btn_frame, text="Create", command=self.create).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Cancel", command=self.cancel).pack(side=tk.LEFT, padx=5)
        
        # Focus on name entry
        frame.children['!entry'].focus()
    
    def create(self):
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("Warning", "Please enter a template name")
            return
        
        self.result = (name, self.px2mm_var.get())
        self.dialog.destroy()
    
    def cancel(self):
        self.dialog.destroy()

# Import missing modules
try:
    import tkinter.simpledialog as tk_simpledialog
    tk.simpledialog = tk_simpledialog
except ImportError:
    pass

def main():
    root = tk.Tk()
    
    # Configure style
    style = ttk.Style()
    style.theme_use('clam')
    
    # Configure colors
    style.configure('Accent.TButton', foreground='white', background='#0078d4')
    style.map('Accent.TButton', background=[('active', '#106ebe')])
    
    app = FabricQCApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()