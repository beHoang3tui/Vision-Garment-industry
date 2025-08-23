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
        self.current_image = None
        self.current_image_tk = None
        self.hsv_tolerance = tk.IntVar(value=10)  # Tolerance for HSV range
        
        # HSV color range variables
        self.lower_h = tk.IntVar(value=0)
        self.lower_s = tk.IntVar(value=0)
        self.lower_v = tk.IntVar(value=200)
        self.upper_h = tk.IntVar(value=180)
        self.upper_s = tk.IntVar(value=50)
        self.upper_v = tk.IntVar(value=255)
        
        self.time_solve = 0.00
        self.templates = {}
        self.load_templates()
        
        self.create_widgets()
        
    def create_widgets(self):
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        title_label = ttk.Label(main_frame, text="Fabric Quality Control System", 
                               font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        self.create_control_panel(main_frame)
        self.create_results_panel(main_frame)
        
    def create_control_panel(self, parent):
        control_frame = ttk.LabelFrame(parent, text="Control Panel", padding="10")
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N), padx=(0, 10))
        
        row = 0
        
        ttk.Label(control_frame, text="Template Management", 
                 font=('Arial', 12, 'bold')).grid(row=row, column=0, columnspan=4, sticky=tk.W, pady=(0, 10))
        row += 1
        
        ttk.Label(control_frame, text="Select Template:").grid(row=row, column=0, sticky=tk.W, pady=5)
        self.template_combo = ttk.Combobox(control_frame, values=list(self.templates.keys()), 
                                          width=25, state="readonly")
        self.template_combo.grid(row=row, column=1, columnspan=2, sticky=(tk.W, tk.E), padx=(5, 0), pady=5)
        self.template_combo.bind('<<ComboboxSelected>>', self.on_template_selected)
        row += 1
        
        template_btn_frame = ttk.Frame(control_frame)
        template_btn_frame.grid(row=row, column=0, columnspan=4, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Button(template_btn_frame, text="Upload Template (SVG)", 
                  command=self.upload_template_svg).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(template_btn_frame, text="Create from Image", 
                  command=self.create_template_from_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(template_btn_frame, text="Delete Template", 
                  command=self.delete_template).pack(side=tk.LEFT, padx=5)
        row += 1
        
        ttk.Separator(control_frame, orient='horizontal').grid(row=row, column=0, columnspan=4, 
                                                              sticky=(tk.W, tk.E), pady=15)
        row += 1
        
        # Image selection
        ttk.Label(control_frame, text="Product Image:", 
                 font=('Arial', 12, 'bold')).grid(row=row, column=0, columnspan=4, sticky=tk.W, pady=(0, 10))
        row += 1
        
        ttk.Label(control_frame, text="Image:").grid(row=row, column=0, sticky=tk.W, pady=5)
        ttk.Entry(control_frame, textvariable=self.image_path, width=30, state="readonly").grid(
            row=row, column=1, columnspan=2, sticky=(tk.W, tk.E), padx=(5, 0), pady=5)
        ttk.Button(control_frame, text="Browse", 
                  command=self.browse_image).grid(row=row, column=3, padx=(5, 0), pady=5)
        row += 1
        
        # Image preview for color picking
        self.image_canvas = tk.Canvas(control_frame, width=200, height=200, bg='white')
        self.image_canvas.grid(row=row, column=0, columnspan=4, pady=5)
        self.image_canvas.bind("<Button-1>", self.pick_color_from_image)
        row += 1
        
        # Color range section
        ttk.Label(control_frame, text="Color Range (HSV)", 
                 font=('Arial', 12, 'bold')).grid(row=row, column=0, columnspan=4, sticky=tk.W, pady=(0, 10))
        row += 1
        
        # Tolerance control
        ttk.Label(control_frame, text="Color Tolerance:").grid(row=row, column=0, sticky=tk.W, pady=5)
        ttk.Spinbox(control_frame, from_=0, to=50, increment=1, 
                   textvariable=self.hsv_tolerance, width=5).grid(row=row, column=1, sticky=tk.W, padx=(5, 0), pady=5)
        ttk.Button(control_frame, text="Preview Mask", 
                  command=self.preview_mask).grid(row=row, column=3, padx=5, pady=5)
        row += 1
        
        # Lower color controls
        ttk.Label(control_frame, text="Lower Color:").grid(row=row, column=0, sticky=tk.W, pady=5)
        lower_frame = ttk.Frame(control_frame)
        lower_frame.grid(row=row, column=1, columnspan=2, sticky=tk.W, pady=5)
        
        ttk.Label(lower_frame, text="H:").pack(side=tk.LEFT)
        ttk.Spinbox(lower_frame, from_=0, to=180, width=5, textvariable=self.lower_h).pack(side=tk.LEFT, padx=(0,5))
        ttk.Label(lower_frame, text="S:").pack(side=tk.LEFT)
        ttk.Spinbox(lower_frame, from_=0, to=255, width=5, textvariable=self.lower_s).pack(side=tk.LEFT, padx=(0,5))
        ttk.Label(lower_frame, text="V:").pack(side=tk.LEFT)
        ttk.Spinbox(lower_frame, from_=0, to=255, width=5, textvariable=self.lower_v).pack(side=tk.LEFT)
        row += 1
        
        # Upper color controls
        ttk.Label(control_frame, text="Upper Color:").grid(row=row, column=0, sticky=tk.W, pady=5)
        upper_frame = ttk.Frame(control_frame)
        upper_frame.grid(row=row, column=1, columnspan=2, sticky=tk.W, pady=5)
        
        ttk.Label(upper_frame, text="H:").pack(side=tk.LEFT)
        ttk.Spinbox(upper_frame, from_=0, to=180, width=5, textvariable=self.upper_h).pack(side=tk.LEFT, padx=(0,5))
        ttk.Label(upper_frame, text="S:").pack(side=tk.LEFT)
        ttk.Spinbox(upper_frame, from_=0, to=255, width=5, textvariable=self.upper_s).pack(side=tk.LEFT, padx=(0,5))
        ttk.Label(upper_frame, text="V:").pack(side=tk.LEFT)
        ttk.Spinbox(upper_frame, from_=0, to=255, width=5, textvariable=self.upper_v).pack(side=tk.LEFT)
        row += 1
        
        ttk.Separator(control_frame, orient='horizontal').grid(row=row, column=0, columnspan=4, 
                                                              sticky=(tk.W, tk.E), pady=15)
        row += 1
        
        ttk.Label(control_frame, text="Parameters", 
                 font=('Arial', 12, 'bold')).grid(row=row, column=0, columnspan=4, sticky=tk.W, pady=(0, 10))
        row += 1
        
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
        
        compare_btn = ttk.Button(control_frame, text="Compare", command=self.compare_images,
                                style='Accent.TButton')
        compare_btn.grid(row=row, column=0, columnspan=4, pady=20)
        row += 1
        
        ttk.Label(control_frame, text="Results", 
                 font=('Arial', 12, 'bold')).grid(row=row, column=0, columnspan=4, sticky=tk.W, pady=(10, 5))
        row += 1
        
        self.results_text = tk.Text(control_frame, height=8, width=40, font=('Consolas', 10))
        scrollbar = ttk.Scrollbar(control_frame, orient="vertical", command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=scrollbar.set)
        
        self.results_text.grid(row=row, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        scrollbar.grid(row=row, column=3, sticky=(tk.N, tk.S), padx=(5, 0), pady=5)
        
        control_frame.columnconfigure(1, weight=1)
        
    def browse_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Product Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.heic"), ("All files", "*.*")]
        )
        if file_path:
            self.image_path.set(file_path)
            # Load and display image preview
            img = self.load_image(file_path)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)
            # Resize image to fit canvas
            img_pil.thumbnail((200, 200))
            self.current_image_tk = ImageTk.PhotoImage(img_pil)
            self.image_canvas.create_image(100, 100, image=self.current_image_tk)
        
    def pick_color_from_image(self, event):
        if not self.image_path.get():
            messagebox.showwarning("Warning", "Please select an image first")
            return
        
        x, y = event.x, event.y
        img = self.load_image(self.image_path.get())
        img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Scale coordinates to match original image size
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        img_pil.thumbnail((200, 200))
        scale_x = img.shape[1] / 200
        scale_y = img.shape[0] / 200
        orig_x = int(x * scale_x)
        orig_y = int(y * scale_y)
        
        # Ensure coordinates are within bounds
        orig_x = min(max(orig_x, 0), img.shape[1] - 1)
        orig_y = min(max(orig_y, 0), img.shape[0] - 1)
        
        # Get HSV color at clicked point
        h, s, v = img_hsv[orig_y, orig_x]
        tolerance = self.hsv_tolerance.get()
        
        # Set HSV range with tolerance
        self.lower_h.set(max(0, h - tolerance))
        self.upper_h.set(min(180, h + tolerance))
        self.lower_s.set(max(0, s - tolerance))
        self.upper_s.set(min(255, s + tolerance))
        self.lower_v.set(max(0, v - tolerance))
        self.upper_v.set(min(255, v + tolerance))
        
        # Update preview if mask window is open
        self.preview_mask()
        
    def preview_mask(self):
        if not self.image_path.get():
            messagebox.showwarning("Warning", "Please select an image first")
            return
        
        img = self.load_image(self.image_path.get())
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower_color = np.array([self.lower_h.get(), self.lower_s.get(), self.lower_v.get()])
        upper_color = np.array([self.upper_h.get(), self.upper_s.get(), self.upper_v.get()])
        mask = cv2.inRange(hsv, lower_color, upper_color)
        
        # Create a preview window
        preview_window = tk.Toplevel(self.root)
        preview_window.title("Mask Preview")
        preview_window.geometry("300x300")
        
        # Resize mask for display
        mask_resized = cv2.resize(mask, (300, 300), interpolation=cv2.INTER_NEAREST)
        mask_pil = Image.fromarray(mask_resized)
        mask_tk = ImageTk.PhotoImage(mask_pil)
        
        canvas = tk.Canvas(preview_window, width=300, height=300)
        canvas.pack()
        canvas.create_image(150, 150, image=mask_tk)
        canvas.image = mask_tk  # Keep a reference
        
        # Add close button
        ttk.Button(preview_window, text="Close", command=preview_window.destroy).pack(pady=5)
        
    def create_results_panel(self, parent):
        results_frame = ttk.LabelFrame(parent, text="Visualization", padding="10")
        results_frame.grid(row=1, column=1, rowspan=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.canvas = FigureCanvasTkAgg(self.fig, results_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        self.ax.text(0.5, 0.5, 'Upload template and image to start comparison', 
                    ha='center', va='center', transform=self.ax.transAxes, fontsize=12)
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.canvas.draw()
    
    def load_templates(self):
        try:
            if os.path.exists('templates.json'):
                with open('templates.json', 'r') as f:
                    self.templates = json.load(f)
        except:
            self.templates = {}
    
    def save_templates(self):
        try:
            with open('templates.json', 'w') as f:
                json.dump(self.templates, f)
        except:
            pass
    
    def upload_template_svg(self):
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
        image_file = filedialog.askopenfilename(
            title="Select Template Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.heic"), ("All files", "*.*")]
        )
        
        if not image_file:
            return
            
        dialog = TemplateCreationDialog(self.root)
        self.root.wait_window(dialog.dialog)
        
        if dialog.result:
            name, px2mm_val = dialog.result
            
            try:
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
        current = self.template_combo.get()
        if not current:
            messagebox.showwarning("Warning", "Please select a template to delete")
            return
            
        if messagebox.askyesno("Confirm Delete", f"Delete template '{current}'?"):
            try:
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
        selected = self.template_combo.get()
        if selected in self.templates:
            self.template_path.set(self.templates[selected])
    
    def compare_images(self):
        if not self.template_path.get():
            messagebox.showwarning("Warning", "Please select a template")
            return
            
        if not self.image_path.get():
            messagebox.showwarning("Warning", "Please select an image")
            return
        
        try:
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, "Processing...\n")
            self.root.update()
            start_time = time.time()
            
            result = self.perform_comparison(
                self.image_path.get(),
                self.template_path.get(),
                self.px2mm.get(),
                self.threshold.get()
            )
            end_time = time.time()
            self.time_solve = end_time - start_time
            
            self.display_results(result)
            
        except Exception as e:
            messagebox.showerror("Error", f"Comparison failed: {str(e)}")
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, f"Error: {str(e)}\n")
    
    def perform_comparison(self, image_path, template_path, px2mm, threshold):
        img = self.load_image(image_path)
        self.current_image = img.copy()
        
        contour_real, bbox = self.extract_contour(img, px2mm)
        contour_template = self.load_svg_contour(template_path)
        
        resampled_real = self.resample_contour(contour_real)
        resampled_template = self.resample_contour(contour_template)
        
        # Thử nhiều transformation và chọn alignment tốt nhất
        best_score = float('inf')
        best_aligned_template = None
        best_rotation = 0
        best_flip_h = False
        best_flip_v = False
        
        # Thử các góc xoay (mỗi 30 độ để tăng tốc)
        rotation_angles = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]
        
        # Thử flip
        flip_options = [(False, False), (True, False), (False, True), (True, True)]
        
        for rotation in rotation_angles:
            for flip_h, flip_v in flip_options:
                try:
                    # Áp dụng transformation
                    transformed_template = self._apply_transformation(
                        resampled_template, rotation, flip_h, flip_v
                    )
                    
                    # ICP alignment
                    aligned_template = self.icp(transformed_template, resampled_real)
                    
                    # Tính điểm số
                    errors = self.compute_error(resampled_real, aligned_template)
                    score = np.mean(errors) + 0.3 * np.max(errors)  # Mean + weighted max
                    
                    if score < best_score:
                        best_score = score
                        best_aligned_template = aligned_template
                        best_rotation = rotation
                        best_flip_h = flip_h
                        best_flip_v = flip_v
                        
                except:
                    continue
        
        # Fallback nếu không tìm được alignment tốt
        if best_aligned_template is None:
            best_aligned_template = self.icp(resampled_template, resampled_real)
            best_rotation = 0
            best_flip_h = False
            best_flip_v = False
        
        aligned_template = best_aligned_template
        errors = self.compute_error(resampled_real, aligned_template)
        
        mean_error = np.mean(errors)
        max_error = np.max(errors)
        min_error = np.min(errors)
        std_error = np.std(errors)
        
        points_within_threshold = np.sum(errors <= threshold)
        total_points = len(errors)
        accuracy_percentage = (points_within_threshold / total_points) * 100
        
        passed = max_error <= threshold
        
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
            'alpha': best_rotation,
            'flip_horizontal': best_flip_h,
            'flip_vertical': best_flip_v,
            'alignment_score': best_score
        }

    def _apply_transformation(self, contour, rotation_angle, flip_horizontal, flip_vertical):
        """Áp dụng transformation lên contour"""
        transformed = contour.copy()
        center = np.mean(transformed, axis=0)
        
        # Flip operations
        if flip_horizontal:
            transformed[:, 0] = 2 * center[0] - transformed[:, 0]
        if flip_vertical:
            transformed[:, 1] = 2 * center[1] - transformed[:, 1]
            
        # Update center sau flip
        center = np.mean(transformed, axis=0)
        
        # Rotation
        if rotation_angle != 0:
            angle_rad = np.radians(rotation_angle)
            cos_a = np.cos(angle_rad)
            sin_a = np.sin(angle_rad)
            
            # Xoay quanh center
            transformed_centered = transformed - center
            rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
            rotated = transformed_centered @ rotation_matrix.T
            transformed = rotated + center
        
        return transformed
    
    def display_results(self, result):
        self.results_text.delete(1.0, tk.END)
        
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
        
        self.visualize_comparison(result)
    
    def visualize_comparison(self, result):
        self.ax.clear()
        
        contour_real = result['contour_real']
        aligned_template = result['aligned_template']
        errors = result['errors']
        threshold = result['threshold']
        bbox = result['bbox']
        alpha = result['alpha']
        
        img_rgb = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
        
        height, width = img_rgb.shape[:2]
        self.ax.imshow(img_rgb, extent=[0, width * self.px2mm.get(), height * self.px2mm.get(), 0], 
                    aspect='auto')
        
        x, y, w, h = bbox
        rect = plt.Rectangle((x * self.px2mm.get(), (y + h) * self.px2mm.get()), 
                            w * self.px2mm.get(), -h * self.px2mm.get(), 
                            linewidth=2, edgecolor='y', facecolor='none', alpha=0.7)
        self.ax.add_patch(rect)
        
        self.ax.plot(aligned_template[:,0], aligned_template[:,1], 'b-', 
                    linewidth=2, label="Template", alpha=0.7)
        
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
        
        self.ax.text(0.99, 0.01, f'α: {alpha:.2f}°', 
                    transform=self.ax.transAxes, fontsize=10, 
                    verticalalignment='bottom', horizontalalignment='right', 
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
        
        self.ax.set_xlabel('X (mm)', fontsize=10)
        self.ax.set_ylabel('Y (mm)', fontsize=10)
        self.ax.set_title(f"Quality: {result['accuracy_percentage']:.1f}% | Max Error: {result['max_error']:.2f}mm", 
                        fontsize=10, pad=5)
        
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.tick_params(axis='both', which='both', labelsize=8)
        plt.tight_layout(pad=0.5)
        self.ax.grid(False)
        self.canvas.draw()
    
    def load_image(self, image_path):
        if image_path.lower().endswith(".heic"):
            heif_file = pillow_heif.read_heif(image_path)
            img = Image.frombytes(heif_file.mode, heif_file.size, heif_file.data)
        else:
            img = Image.open(image_path)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    
    
    def extract_contour(self, img, px2mm):
        lower_color = np.array([self.lower_h.get(), self.lower_s.get(), self.lower_v.get()])
        upper_color = np.array([self.upper_h.get(), self.upper_s.get(), self.upper_v.get()])
        
        # Kiểm tra độ bão hòa màu để xác định có phải ảnh xám thật sự không
        is_truly_grayscale = self._is_truly_grayscale(img)
        
        masks = []
        
        # Phương pháp 1: HSV thresholding (cho ảnh màu)
        if not is_truly_grayscale:
            try:
                hsv_mask = self._get_hsv_mask(img, lower_color, upper_color)
                if hsv_mask is not None:
                    masks.append(hsv_mask)
            except:
                pass
        
        # Phương pháp 2: Adaptive thresholding (cho mọi loại ảnh)
        try:
            adaptive_mask = self._get_adaptive_mask(img)
            if adaptive_mask is not None:
                masks.append(adaptive_mask)
        except:
            pass
        
        # Phương pháp 3: Otsu thresholding
        try:
            otsu_mask = self._get_otsu_mask(img)
            if otsu_mask is not None:
                masks.append(otsu_mask)
        except:
            pass
        
        # Phương pháp 4: Edge-based segmentation
        try:
            edge_mask = self._get_edge_mask(img)
            if edge_mask is not None:
                masks.append(edge_mask)
        except:
            pass
        
        # Phương pháp 5: Color difference (cho vật màu hồng trên nền trắng)
        if not is_truly_grayscale:
            try:
                color_diff_mask = self._get_color_difference_mask(img)
                if color_diff_mask is not None:
                    masks.append(color_diff_mask)
            except:
                pass
        
        # Tìm mask tốt nhất
        best_mask = self._select_best_mask(masks)
        
        if best_mask is None:
            raise ValueError("Không thể tạo mask phù hợp từ ảnh")
        
        # Làm sạch mask
        cleaned_mask = self._clean_mask(best_mask)
        
        # Tìm contours
        contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            raise ValueError("Không tìm thấy contour nào trong ảnh")
        
        # Lấy contour lớn nhất
        cnt = max(contours, key=cv2.contourArea)
        bbox = cv2.boundingRect(cnt)
        cnt_pixel = cnt.squeeze()
        cnt_mm = cnt_pixel * px2mm
        
        return cnt_mm, bbox

    def _is_truly_grayscale(self, img):
        """Kiểm tra xem ảnh có thực sự là ảnh xám không dựa trên độ bão hòa màu"""
        if len(img.shape) == 2:
            return True
        
        # Chuyển sang HSV và kiểm tra độ bão hòa
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        
        # Nếu độ bão hòa trung bình thấp, coi như ảnh xám
        mean_saturation = np.mean(saturation)
        return mean_saturation < 30

    def _get_hsv_mask(self, img, lower_color, upper_color):
        """Tạo mask bằng HSV thresholding"""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Xử lý đặc biệt cho màu hồng (có thể wrap around trong Hue)
        h_lower, s_lower, v_lower = lower_color
        h_upper, s_upper, v_upper = upper_color
        
        if h_lower > h_upper:  # Trường hợp wrap around (ví dụ: màu đỏ/hồng)
            mask1 = cv2.inRange(hsv, np.array([0, s_lower, v_lower]), np.array([h_upper, s_upper, v_upper]))
            mask2 = cv2.inRange(hsv, np.array([h_lower, s_lower, v_lower]), np.array([179, s_upper, v_upper]))
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            mask = cv2.inRange(hsv, lower_color, upper_color)
        
        return mask if np.sum(mask) > 0 else None

    def _get_adaptive_mask(self, img):
        """Tạo mask bằng adaptive thresholding"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        
        # Adaptive threshold với nhiều tham số khác nhau
        mask1 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
        mask2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        
        # Đảo ngược nếu cần (vật sáng trên nền tối)
        if np.mean(gray) > 127:
            mask1 = cv2.bitwise_not(mask1)
            mask2 = cv2.bitwise_not(mask2)
        
        # Chọn mask tốt hơn
        contours1, _ = cv2.findContours(mask1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours2, _ = cv2.findContours(mask2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours1) > 0 and len(contours2) > 0:
            area1 = max([cv2.contourArea(c) for c in contours1])
            area2 = max([cv2.contourArea(c) for c in contours2])
            return mask1 if area1 > area2 else mask2
        elif len(contours1) > 0:
            return mask1
        elif len(contours2) > 0:
            return mask2
        
        return None

    def _get_otsu_mask(self, img):
        """Tạo mask bằng Otsu thresholding"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        
        # Áp dụng Gaussian blur trước Otsu
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Đảo ngược nếu cần
        if np.mean(gray) > 127:
            mask = cv2.bitwise_not(mask)
        
        return mask if np.sum(mask) > 0 else None

    def _get_edge_mask(self, img):
        """Tạo mask dựa trên edge detection"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Dilate để nối các edge
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=2)
        
        # Fill holes
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(gray)
        
        for contour in contours:
            if cv2.contourArea(contour) > 500:  # Lọc contour nhỏ
                cv2.fillPoly(mask, [contour], 255)
        
        return mask if np.sum(mask) > 0 else None

    def _get_color_difference_mask(self, img):
        """Tạo mask dựa trên sự khác biệt màu sắc (đặc biệt tốt cho vật màu hồng trên nền trắng)"""
        if len(img.shape) != 3:
            return None
        
        # Chuyển sang Lab color space (tốt hơn cho việc đo khoảng cách màu)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        
        # Ước tính màu nền (thường là các góc ảnh)
        h, w = img.shape[:2]
        corners = [
            lab[0:20, 0:20],           # Top-left
            lab[0:20, w-20:w],         # Top-right  
            lab[h-20:h, 0:20],         # Bottom-left
            lab[h-20:h, w-20:w]        # Bottom-right
        ]
        
        background_colors = []
        for corner in corners:
            mean_color = np.mean(corner.reshape(-1, 3), axis=0)
            background_colors.append(mean_color)
        
        # Chọn màu nền phổ biến nhất
        background_color = np.median(background_colors, axis=0)
        
        # Tính khoảng cách Euclidean từ mỗi pixel đến màu nền
        diff = np.linalg.norm(lab - background_color, axis=2)
        
        # Tạo mask dựa trên threshold adaptive
        threshold = np.mean(diff) + np.std(diff) * 0.5
        mask = (diff > threshold).astype(np.uint8) * 255
        
        return mask if np.sum(mask) > 0 else None

    def _select_best_mask(self, masks):
        """Chọn mask tốt nhất dựa trên các tiêu chí"""
        if not masks:
            return None
        
        best_mask = None
        best_score = 0
        
        for mask in masks:
            score = self._evaluate_mask(mask)
            if score > best_score:
                best_score = score
                best_mask = mask
        
        return best_mask

    def _evaluate_mask(self, mask):
        """Đánh giá chất lượng mask"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return 0
        
        # Tìm contour lớn nhất
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        # Tính tỷ lệ diện tích contour chính so với tổng diện tích mask
        total_area = np.sum(mask > 0)
        area_ratio = area / total_area if total_area > 0 else 0
        
        # Tính độ đơn giản (ít contour = tốt hơn)
        simplicity_score = 1.0 / (len(contours) + 1)
        
        # Tính điểm tổng hợp
        score = area * area_ratio * simplicity_score
        
        return score

    def _clean_mask(self, mask):
        """Làm sạch mask bằng morphological operations"""
        # Kernel cho morphological operations
        kernel_small = np.ones((3, 3), np.uint8)
        kernel_medium = np.ones((5, 5), np.uint8)
        
        # Loại bỏ noise nhỏ
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
        
        # Lấp đầy holes
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_medium)
        
        # Làm mượt edges
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_small)
        
        return cleaned
    def load_svg_contour(self, svg_file):
        paths, _ = svgpathtools.svg2paths(svg_file)
        pts = []
        for path in paths:
            for seg in path:
                for t in np.linspace(0, 1, 50):
                    pt = seg.point(t)
                    pts.append([pt.real, pt.imag])
        return np.array(pts)
    
    def resample_contour(self, contour, n=500):
        length = np.cumsum(np.r_[0, np.linalg.norm(np.diff(contour, axis=0), axis=1)])
        length = length / length[-1]
        interp_x = np.interp(np.linspace(0,1,n), length, contour[:,0])
        interp_y = np.interp(np.linspace(0,1,n), length, contour[:,1])
        return np.vstack([interp_x, interp_y]).T
    
    def icp(self, A, B, max_iter=50, tolerance=1e-6):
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
        tree = cKDTree(B)
        dists, _ = tree.query(A)
        return dists
    
    def save_contour_as_svg(self, image_path, svg_out, px2mm=0.05):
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
        
        self.dialog.geometry("+{}+{}".format(
            parent.winfo_rootx() + 50,
            parent.winfo_rooty() + 50
        ))
        
        self.name_var = tk.StringVar()
        self.px2mm_var = tk.DoubleVar(value=0.05)
        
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

try:
    import tkinter.simpledialog as tk_simpledialog
    tk.simpledialog = tk_simpledialog
except ImportError:
    pass

def main():
    root = tk.Tk()
    style = ttk.Style()
    style.theme_use('clam')
    style.configure('Accent.TButton', foreground='white', background='#0078d4')
    style.map('Accent.TButton', background=[('active', '#106ebe')])
    
    app = FabricQCApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()