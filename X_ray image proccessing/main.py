import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageTk

from image_utils import (
    load_image,
    save_image,
    is_rgb,
    rgb_to_gray_average,
    rgb_to_gray_weighted,
    split_rgb_channels,
    to_rgb,
)
from enhancement import (
    increase_brightness,
    decrease_brightness,
    multiply_intensity,
    divide_intensity,
    negative_image,
    solarization,
    binary_threshold,
)
from histogram_tools import (
    plot_histogram,
    histogram_stretching,
    histogram_equalization,
    show_histogram_comparison,
)
from filters import (
    mean_filter,
    median_filter,
    min_filter,
    max_filter,
    average_smoothing,
    gaussian_smoothing,
    otsu_threshold,
    floyd_steinberg_dither,
    add_salt_pepper_noise,
    restore_salt_pepper,
)
from extra_features import (
    pseudo_coloring,
    clahe_enhancement,
    sharpen_image,
    blend_images,
    subtract_images,
    morph_operation,
)

BG = '#0f172a'
PANEL = '#111827'
CARD = '#1f2937'
ACCENT = '#22c55e'
ACCENT2 = '#38bdf8'
TEXT = '#e5e7eb'
MUTED = '#94a3b8'
WARN = '#f59e0b'
DANGER = '#ef4444'


class App:
    def __init__(self, root):
        self.root = root
        self.root.title('X-Ray Image Processing Toolkit')
        self.root.geometry('1500x900')
        self.root.configure(bg=BG)

        self.original_image = None
        self.current_image = None
        self.secondary_image = None
        self.preview_mode = 'after'
        self.zoom_scale = 1.0
        self.display_refs = []
        self.crop_mode = False
        self.crop_start = None
        self.crop_rect = None
        self.canvas_meta = {'active': None, 'before': None}

        self._build_ui()
        self._update_status('جاهز')

    def _build_ui(self):
        header = tk.Frame(self.root, bg=PANEL, height=56)
        header.pack(fill='x')
        header.pack_propagate(False)
        tk.Label(header, text='X-RAY IMAGE PROCESSING TOOLKIT', bg=PANEL, fg=ACCENT,
                 font=('Consolas', 15, 'bold')).pack(side='left', padx=16, pady=14)
        tk.Label(header, text='كل خاصية لها tool واضحة في الواجهة', bg=PANEL, fg=MUTED,
                 font=('Consolas', 10)).pack(side='right', padx=16)

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill='both', expand=True)

        self.sidebar = tk.Frame(body, bg=PANEL, width=430)
        self.sidebar.pack(side='left', fill='y')
        self.sidebar.pack_propagate(False)

        right = tk.Frame(body, bg=BG)
        right.pack(side='right', fill='both', expand=True)

        info = tk.Frame(right, bg=CARD, height=50)
        info.pack(fill='x', padx=10, pady=(10, 0))
        info.pack_propagate(False)
        self.info_type = self._chip(info, 'TYPE')
        self.info_size = self._chip(info, 'SIZE')
        self.info_view = self._chip(info, 'VIEW')

        viewer = tk.Frame(right, bg=CARD)
        viewer.pack(fill='both', expand=True, padx=10, pady=10)
        topbar = tk.Frame(viewer, bg=CARD, height=36)
        topbar.pack(fill='x')
        topbar.pack_propagate(False)
        tk.Label(topbar, text='PREVIEW', bg=CARD, fg=MUTED, font=('Consolas', 10)).pack(side='left', padx=10, pady=8)
        tk.Label(topbar, text='mouse wheel zoom  •  crop mode  •  before / after / split', bg=CARD, fg=MUTED,
                 font=('Consolas', 9)).pack(side='right', padx=10)

        self.canvas = tk.Canvas(viewer, bg='#020617', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.create_text(400, 300, text='Open an image to begin', fill='#334155', font=('Consolas', 18))
        self.canvas.bind('<Configure>', lambda e: self.refresh_preview())
        self.canvas.bind('<MouseWheel>', self._on_wheel)
        self.canvas.bind('<Button-4>', self._on_wheel)
        self.canvas.bind('<Button-5>', self._on_wheel)
        self.canvas.bind('<ButtonPress-1>', self._crop_press)
        self.canvas.bind('<B1-Motion>', self._crop_drag)
        self.canvas.bind('<ButtonRelease-1>', self._crop_release)

        status = tk.Frame(self.root, bg=PANEL, height=28)
        status.pack(fill='x', side='bottom')
        status.pack_propagate(False)
        self.status_label = tk.Label(status, text='', bg=PANEL, fg=ACCENT, anchor='w', font=('Consolas', 10))
        self.status_label.pack(fill='x', padx=8)

        self._build_controls()

    def _build_controls(self):
        top = tk.Frame(self.sidebar, bg=PANEL)
        top.pack(fill='x', padx=8, pady=8)
        self._button(top, 'Open Image', self.open_image, ACCENT).pack(fill='x', pady=2)
        self._button(top, 'Open Second Image', self.open_second_image, ACCENT2).pack(fill='x', pady=2)
        self._button(top, 'Save Result', self.save_image_cmd, WARN).pack(fill='x', pady=2)
        self._button(top, 'Reset', self.reset_image, DANGER).pack(fill='x', pady=2)
        self._button(top, 'Toggle View', self.toggle_view, ACCENT2).pack(fill='x', pady=2)
        self.crop_btn = self._button(top, 'Crop Mode', self.toggle_crop_mode, TEXT)
        self.crop_btn.pack(fill='x', pady=2)
        self._button(top, 'Histogram', self.show_histogram, TEXT).pack(fill='x', pady=2)
        self._button(top, 'Compare Core Results', self.compare_core, TEXT).pack(fill='x', pady=2)

        apply_mode = tk.LabelFrame(self.sidebar, text='Apply Source', bg=PANEL, fg=MUTED, font=('Consolas', 10))
        apply_mode.pack(fill='x', padx=8, pady=(0, 8))
        self.source_var = tk.StringVar(value='current')
        for text, value in [('On Current', 'current'), ('On Original', 'original')]:
            tk.Radiobutton(apply_mode, text=text, value=value, variable=self.source_var, bg=PANEL, fg=TEXT,
                           selectcolor=BG, activebackground=PANEL, activeforeground=ACCENT).pack(anchor='w', padx=8)

        self.tabs = ttk.Notebook(self.sidebar)
        self.tabs.pack(fill='both', expand=True, padx=8, pady=8)

        self.basic_tab = self._tab('Basic')
        self.filters_tab = self._tab('Filters')
        self.seg_tab = self._tab('Segmentation')
        self.morph_tab = self._tab('Morphology')
        self.color_tab = self._tab('Color && RGB')
        self.mix_tab = self._tab('Blend && Diff')
        self.transform_tab = self._tab('Transform')

        self._build_basic_tab()
        self._build_filters_tab()
        self._build_segmentation_tab()
        self._build_morphology_tab()
        self._build_color_tab()
        self._build_mix_tab()
        self._build_transform_tab()

    def _tab(self, title):
        frame = tk.Frame(self.tabs, bg=PANEL)
        self.tabs.add(frame, text=title)
        return frame

    def _chip(self, parent, title):
        wrap = tk.Frame(parent, bg=CARD)
        wrap.pack(side='left', padx=18, pady=6)
        tk.Label(wrap, text=title, bg=CARD, fg=MUTED, font=('Consolas', 9)).pack(anchor='w')
        lbl = tk.Label(wrap, text='—', bg=CARD, fg=TEXT, font=('Consolas', 10, 'bold'))
        lbl.pack(anchor='w')
        return lbl

    def _button(self, parent, text, command, fg=TEXT):
        btn = tk.Button(parent, text=text, command=command, bg=CARD, fg=fg, relief='flat', bd=0,
                        activebackground='#243041', activeforeground=fg, cursor='hand2',
                        font=('Consolas', 10), padx=10, pady=7)
        return btn

    def _section(self, parent, text):
        tk.Label(parent, text=text, bg=PANEL, fg=MUTED, font=('Consolas', 10, 'bold')).pack(anchor='w', padx=8, pady=(8, 2))

    def _scale(self, parent, var, frm, to, label):
        tk.Label(parent, text=label, bg=PANEL, fg=TEXT, font=('Consolas', 9)).pack(anchor='w', padx=8)
        tk.Scale(parent, from_=frm, to=to, orient='horizontal', variable=var, bg=PANEL, fg=TEXT,
                 troughcolor=CARD, highlightthickness=0, activebackground=ACCENT2).pack(fill='x', padx=8)

    def _build_basic_tab(self):
        self.brightness_var = tk.IntVar(value=50)
        self.factor_var = tk.DoubleVar(value=2.0)
        self.threshold_var = tk.IntVar(value=100)
        self.solar_mode_var = tk.StringVar(value='dark')

        self._section(self.basic_tab, 'Point Operations')
        self._scale(self.basic_tab, self.brightness_var, 0, 255, 'Brightness Value')
        self._button(self.basic_tab, 'Brightness +', lambda: self.apply_gray_op(lambda g: increase_brightness(g, self.brightness_var.get()), 'Brightness +'), ACCENT).pack(fill='x', padx=8, pady=2)
        self._button(self.basic_tab, 'Brightness -', lambda: self.apply_gray_op(lambda g: decrease_brightness(g, self.brightness_var.get()), 'Brightness -'), ACCENT).pack(fill='x', padx=8, pady=2)
        self._scale(self.basic_tab, self.factor_var, 1, 5, 'Multiply / Divide Factor')
        self._button(self.basic_tab, 'Multiply', lambda: self.apply_gray_op(lambda g: multiply_intensity(g, self.factor_var.get()), 'Multiply'), ACCENT2).pack(fill='x', padx=8, pady=2)
        self._button(self.basic_tab, 'Divide', lambda: self.apply_gray_op(lambda g: divide_intensity(g, self.factor_var.get()), 'Divide'), ACCENT2).pack(fill='x', padx=8, pady=2)
        self._button(self.basic_tab, 'Negative', lambda: self.apply_gray_op(negative_image, 'Negative'), TEXT).pack(fill='x', padx=8, pady=2)
        self._scale(self.basic_tab, self.threshold_var, 0, 255, 'Threshold')
        mode_frame = tk.Frame(self.basic_tab, bg=PANEL)
        mode_frame.pack(fill='x', padx=8)
        tk.Radiobutton(mode_frame, text='Solarize Dark Pixels', value='dark', variable=self.solar_mode_var, bg=PANEL, fg=TEXT, selectcolor=BG).pack(anchor='w')
        tk.Radiobutton(mode_frame, text='Solarize Light Pixels', value='light', variable=self.solar_mode_var, bg=PANEL, fg=TEXT, selectcolor=BG).pack(anchor='w')
        self._button(self.basic_tab, 'Solarization', lambda: self.apply_gray_op(lambda g: solarization(g, self.threshold_var.get(), self.solar_mode_var.get()), 'Solarization'), WARN).pack(fill='x', padx=8, pady=2)

        self._section(self.basic_tab, 'Histogram && Enhancement')
        self._button(self.basic_tab, 'Histogram Stretching', lambda: self.apply_gray_op(histogram_stretching, 'Histogram Stretching'), ACCENT).pack(fill='x', padx=8, pady=2)
        self._button(self.basic_tab, 'Histogram Equalization', lambda: self.apply_gray_op(histogram_equalization, 'Histogram Equalization'), ACCENT).pack(fill='x', padx=8, pady=2)
        self._button(self.basic_tab, 'CLAHE', lambda: self.apply_gray_op(clahe_enhancement, 'CLAHE'), ACCENT2).pack(fill='x', padx=8, pady=2)
        self._button(self.basic_tab, 'Sharpen', lambda: self.apply_gray_op(sharpen_image, 'Sharpen'), TEXT).pack(fill='x', padx=8, pady=2)

    def _build_filters_tab(self):
        self.kernel_var = tk.IntVar(value=3)
        self.sigma_var = tk.DoubleVar(value=1.5)
        self.noise_var = tk.DoubleVar(value=0.03)

        self._section(self.filters_tab, 'Neighborhood Filters')
        self._scale(self.filters_tab, self.kernel_var, 3, 15, 'Kernel Size (odd preferred)')
        self._button(self.filters_tab, 'Mean Filter', lambda: self.apply_gray_op(lambda g: mean_filter(g, self.kernel_var.get()), 'Mean Filter'), ACCENT).pack(fill='x', padx=8, pady=2)
        self._button(self.filters_tab, 'Median Filter', lambda: self.apply_gray_op(lambda g: median_filter(g, self.kernel_var.get()), 'Median Filter'), ACCENT).pack(fill='x', padx=8, pady=2)
        self._button(self.filters_tab, 'Min Filter', lambda: self.apply_gray_op(lambda g: min_filter(g, self.kernel_var.get()), 'Min Filter'), TEXT).pack(fill='x', padx=8, pady=2)
        self._button(self.filters_tab, 'Max Filter', lambda: self.apply_gray_op(lambda g: max_filter(g, self.kernel_var.get()), 'Max Filter'), TEXT).pack(fill='x', padx=8, pady=2)

        self._section(self.filters_tab, 'Spatial Smoothing')
        self._button(self.filters_tab, 'Average Smoothing', lambda: self.apply_gray_op(lambda g: average_smoothing(g, self.kernel_var.get()), 'Average Smoothing'), ACCENT2).pack(fill='x', padx=8, pady=2)
        self._scale(self.filters_tab, self.sigma_var, 1, 10, 'Gaussian Sigma')
        self._button(self.filters_tab, 'Gaussian Smoothing', lambda: self.apply_gray_op(lambda g: gaussian_smoothing(g, self.kernel_var.get(), self.sigma_var.get()), 'Gaussian Smoothing'), ACCENT2).pack(fill='x', padx=8, pady=2)

        self._section(self.filters_tab, 'Noise && Restoration')
        self._scale(self.filters_tab, self.noise_var, 0, 1, 'Salt & Pepper Amount')
        self._button(self.filters_tab, 'Add Salt & Pepper Noise', lambda: self.apply_gray_op(lambda g: add_salt_pepper_noise(g, self.noise_var.get()), 'Salt & Pepper Noise'), WARN).pack(fill='x', padx=8, pady=2)
        self._button(self.filters_tab, 'Restore Noise (Median)', lambda: self.apply_gray_op(lambda g: restore_salt_pepper(g, self.kernel_var.get()), 'Restoration'), WARN).pack(fill='x', padx=8, pady=2)

    def _build_segmentation_tab(self):
        self._section(self.seg_tab, 'Segmentation')
        self._button(self.seg_tab, 'Binary Threshold', lambda: self.apply_gray_op(lambda g: binary_threshold(g, self.threshold_var.get()), 'Binary Threshold'), ACCENT).pack(fill='x', padx=8, pady=2)
        self._button(self.seg_tab, 'Otsu Threshold', self.apply_otsu, ACCENT).pack(fill='x', padx=8, pady=2)
        self._button(self.seg_tab, 'Floyd-Steinberg Dither', lambda: self.apply_gray_op(floyd_steinberg_dither, 'Floyd-Steinberg Dither'), ACCENT2).pack(fill='x', padx=8, pady=2)

    def _build_morphology_tab(self):
        self.morph_var = tk.IntVar(value=5)
        self._section(self.morph_tab, 'Morphological Operations')
        self._scale(self.morph_tab, self.morph_var, 1, 15, 'Structuring Element Size')
        self._button(self.morph_tab, 'Dilation', lambda: self.apply_gray_op(lambda g: morph_operation(g, 'dilate', self.morph_var.get()), 'Dilation'), ACCENT).pack(fill='x', padx=8, pady=2)
        self._button(self.morph_tab, 'Erosion', lambda: self.apply_gray_op(lambda g: morph_operation(g, 'erode', self.morph_var.get()), 'Erosion'), ACCENT).pack(fill='x', padx=8, pady=2)
        self._button(self.morph_tab, 'Opening', lambda: self.apply_gray_op(lambda g: morph_operation(g, 'open', self.morph_var.get()), 'Opening'), ACCENT2).pack(fill='x', padx=8, pady=2)
        self._button(self.morph_tab, 'Closing', lambda: self.apply_gray_op(lambda g: morph_operation(g, 'close', self.morph_var.get()), 'Closing'), ACCENT2).pack(fill='x', padx=8, pady=2)

    def _build_color_tab(self):
        self._section(self.color_tab, 'RGB && Grayscale')
        self._button(self.color_tab, 'Convert to Grayscale (Average)', self.to_gray_average, ACCENT).pack(fill='x', padx=8, pady=2)
        self._button(self.color_tab, 'Convert to Grayscale (Weighted)', self.to_gray_weighted, ACCENT).pack(fill='x', padx=8, pady=2)
        self._button(self.color_tab, 'Show RGB Channels', self.show_rgb_channels, ACCENT2).pack(fill='x', padx=8, pady=2)
        self._button(self.color_tab, 'Pseudo Coloring', lambda: self.apply_gray_op(pseudo_coloring, 'Pseudo Coloring'), WARN).pack(fill='x', padx=8, pady=2)

    def _build_mix_tab(self):
        self.alpha_var = tk.DoubleVar(value=0.6)
        self._section(self.mix_tab, 'Image Arithmetic')
        self._scale(self.mix_tab, self.alpha_var, 0, 1, 'Alpha for Blending')
        self._button(self.mix_tab, 'Blend Images', self.blend_with_second, ACCENT).pack(fill='x', padx=8, pady=2)
        self._button(self.mix_tab, 'Subtract / Difference', self.subtract_with_second, ACCENT2).pack(fill='x', padx=8, pady=2)

    def _build_transform_tab(self):
        self._section(self.transform_tab, 'Transform')
        self._button(self.transform_tab, 'Rotate Right', lambda: self.apply_direct(lambda i: cv2.rotate(i, cv2.ROTATE_90_CLOCKWISE), 'Rotate Right'), ACCENT).pack(fill='x', padx=8, pady=2)
        self._button(self.transform_tab, 'Rotate Left', lambda: self.apply_direct(lambda i: cv2.rotate(i, cv2.ROTATE_90_COUNTERCLOCKWISE), 'Rotate Left'), ACCENT).pack(fill='x', padx=8, pady=2)
        self._button(self.transform_tab, 'Flip Horizontal', lambda: self.apply_direct(lambda i: cv2.flip(i, 1), 'Flip Horizontal'), ACCENT2).pack(fill='x', padx=8, pady=2)
        self._button(self.transform_tab, 'Flip Vertical', lambda: self.apply_direct(lambda i: cv2.flip(i, 0), 'Flip Vertical'), ACCENT2).pack(fill='x', padx=8, pady=2)
        self._button(self.transform_tab, 'Zoom In', self.zoom_in, TEXT).pack(fill='x', padx=8, pady=2)
        self._button(self.transform_tab, 'Zoom Out', self.zoom_out, TEXT).pack(fill='x', padx=8, pady=2)

    def _update_status(self, text, color=ACCENT):
        self.status_label.config(text=f'  {text}', fg=color)

    def _update_info(self):
        if self.current_image is None:
            self.info_type.config(text='—')
            self.info_size.config(text='—')
            self.info_view.config(text='—')
            return
        h, w = self.current_image.shape[:2]
        self.info_type.config(text='RGB' if is_rgb(self.current_image) else 'Grayscale')
        self.info_size.config(text=f'{w} x {h}')
        self.info_view.config(text=self.preview_mode.upper())

    def source_image(self):
        if self.source_var.get() == 'original' and self.original_image is not None:
            return self.original_image.copy()
        if self.current_image is None:
            raise ValueError('Open an image first.')
        return self.current_image.copy()

    def ensure_gray(self, image):
        return rgb_to_gray_average(image) if is_rgb(image) else image.copy()

    def refresh_preview(self):
        self.canvas.delete('all')
        self.display_refs = []
        self.canvas_meta = {'active': None, 'before': None}
        if self.current_image is None:
            self.canvas.create_text(max(self.canvas.winfo_width() // 2, 200), max(self.canvas.winfo_height() // 2, 150),
                                    text='Open an image to begin', fill='#334155', font=('Consolas', 18))
            self._update_info()
            return

        if self.preview_mode == 'before' and self.original_image is not None:
            self._draw_single(self.original_image, key='active')
        elif self.preview_mode == 'split' and self.original_image is not None:
            self._draw_split(self.original_image, self.current_image)
        else:
            self._draw_single(self.current_image, key='active')
        self._update_info()

    def _fit_size(self, image, box_w, box_h):
        h, w = image.shape[:2]
        scale = min(box_w / w, box_h / h, 1.0) * self.zoom_scale
        return max(1, int(w * scale)), max(1, int(h * scale))

    def _np_to_tk(self, image, width, height):
        pil = Image.fromarray(image)
        pil = pil.resize((width, height), Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(pil)

    def _draw_single(self, image, key='active'):
        cw = max(self.canvas.winfo_width(), 400)
        ch = max(self.canvas.winfo_height(), 300)
        dw, dh = self._fit_size(image, cw - 30, ch - 30)
        tk_img = self._np_to_tk(image, dw, dh)
        self.display_refs.append(tk_img)
        x = (cw - dw) // 2
        y = (ch - dh) // 2
        self.canvas.create_image(x, y, image=tk_img, anchor='nw')
        self.canvas_meta[key] = (x, y, dw, dh, image.shape[1], image.shape[0])

    def _draw_split(self, before, after):
        cw = max(self.canvas.winfo_width(), 600)
        ch = max(self.canvas.winfo_height(), 300)
        area_w = (cw - 48) // 2
        area_h = ch - 50
        dw1, dh1 = self._fit_size(before, area_w, area_h)
        dw2, dh2 = self._fit_size(after, area_w, area_h)
        img1 = self._np_to_tk(before, dw1, dh1)
        img2 = self._np_to_tk(after, dw2, dh2)
        self.display_refs.extend([img1, img2])
        x1 = 16 + (area_w - dw1) // 2
        x2 = 32 + area_w + (area_w - dw2) // 2
        y1 = 30 + (area_h - dh1) // 2
        y2 = 30 + (area_h - dh2) // 2
        self.canvas.create_text(16 + area_w // 2, 12, text='BEFORE', fill=ACCENT2, font=('Consolas', 11, 'bold'))
        self.canvas.create_text(32 + area_w + area_w // 2, 12, text='AFTER', fill=ACCENT, font=('Consolas', 11, 'bold'))
        self.canvas.create_image(x1, y1, image=img1, anchor='nw')
        self.canvas.create_image(x2, y2, image=img2, anchor='nw')
        self.canvas_meta['before'] = (x1, y1, dw1, dh1, before.shape[1], before.shape[0])
        self.canvas_meta['active'] = (x2, y2, dw2, dh2, after.shape[1], after.shape[0])

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[('Images', '*.png *.jpg *.jpeg *.bmp *.webp')])
        if not path:
            return
        try:
            img = load_image(path)
            self.original_image = img.copy()
            self.current_image = img.copy()
            self.preview_mode = 'after'
            self.zoom_scale = 1.0
            self.refresh_preview()
            self._update_status(f'Loaded: {os.path.basename(path)}', ACCENT)
        except Exception as exc:
            messagebox.showerror('Error', str(exc))

    def open_second_image(self):
        path = filedialog.askopenfilename(filetypes=[('Images', '*.png *.jpg *.jpeg *.bmp *.webp')])
        if not path:
            return
        try:
            self.secondary_image = load_image(path)
            self._update_status(f'Second image ready: {os.path.basename(path)}', ACCENT2)
        except Exception as exc:
            messagebox.showerror('Error', str(exc))

    def save_image_cmd(self):
        if self.current_image is None:
            messagebox.showwarning('Warning', 'Open an image first.')
            return
        path = filedialog.asksaveasfilename(defaultextension='.png', filetypes=[('PNG', '*.png'), ('JPEG', '*.jpg'), ('BMP', '*.bmp')])
        if not path:
            return
        save_image(path, self.current_image)
        self._update_status('Saved successfully', ACCENT)

    def reset_image(self):
        if self.original_image is None:
            return
        self.current_image = self.original_image.copy()
        self.preview_mode = 'after'
        self.zoom_scale = 1.0
        self.crop_mode = False
        self.crop_btn.config(text='Crop Mode')
        self.refresh_preview()
        self._update_status('Reset to original', WARN)

    def toggle_view(self):
        if self.current_image is None:
            return
        self.preview_mode = {'after': 'before', 'before': 'split', 'split': 'after'}[self.preview_mode]
        self.refresh_preview()
        self._update_status(f'View: {self.preview_mode}', ACCENT2)

    def apply_result(self, image, name):
        self.current_image = image
        self.preview_mode = 'after'
        self.refresh_preview()
        self._update_status(f'Applied: {name}', ACCENT)

    def apply_gray_op(self, func, name):
        try:
            src = self.source_image()
            gray = self.ensure_gray(src)
            self.apply_result(func(gray), name)
        except Exception as exc:
            messagebox.showerror('Error', str(exc))

    def apply_direct(self, func, name):
        try:
            src = self.source_image()
            self.apply_result(func(src), name)
        except Exception as exc:
            messagebox.showerror('Error', str(exc))

    def to_gray_average(self):
        try:
            src = self.source_image()
            if not is_rgb(src):
                raise ValueError('Current image is already grayscale.')
            self.apply_result(rgb_to_gray_average(src), 'Grayscale Average')
        except Exception as exc:
            messagebox.showerror('Error', str(exc))

    def to_gray_weighted(self):
        try:
            src = self.source_image()
            if not is_rgb(src):
                raise ValueError('Current image is already grayscale.')
            self.apply_result(rgb_to_gray_weighted(src), 'Grayscale Weighted')
        except Exception as exc:
            messagebox.showerror('Error', str(exc))

    def show_rgb_channels(self):
        try:
            src = self.source_image()
            if not is_rgb(src):
                raise ValueError('Open an RGB image first.')
            r, g, b = split_rgb_channels(src)
            fig, ax = plt.subplots(2, 2, figsize=(9, 8))
            ax[0, 0].imshow(src)
            ax[0, 0].set_title('Original')
            ax[0, 1].imshow(r, cmap='Reds')
            ax[0, 1].set_title('Red Channel')
            ax[1, 0].imshow(g, cmap='Greens')
            ax[1, 0].set_title('Green Channel')
            ax[1, 1].imshow(b, cmap='Blues')
            ax[1, 1].set_title('Blue Channel')
            for a in ax.ravel():
                a.axis('off')
            plt.tight_layout()
            plt.show()
            self._update_status('RGB channels displayed', ACCENT2)
        except Exception as exc:
            messagebox.showerror('Error', str(exc))

    def show_histogram(self):
        try:
            gray = self.ensure_gray(self.source_image())
            plot_histogram(gray, 'Image Histogram')
            self._update_status('Histogram displayed', ACCENT2)
        except Exception as exc:
            messagebox.showerror('Error', str(exc))

    def compare_core(self):
        try:
            gray = self.ensure_gray(self.source_image())
            stretched = histogram_stretching(gray)
            equalized = histogram_equalization(gray)
            solar = solarization(gray, self.threshold_var.get(), self.solar_mode_var.get())
            fig, ax = plt.subplots(2, 2, figsize=(10, 8))
            images = [gray, stretched, equalized, solar]
            titles = ['Original', 'Histogram Stretching', 'Histogram Equalization', 'Solarization']
            for a, img, title in zip(ax.ravel(), images, titles):
                a.imshow(img, cmap='gray')
                a.set_title(title)
                a.axis('off')
            plt.tight_layout()
            plt.show()
            show_histogram_comparison(gray, equalized, 'Original Histogram', 'Equalized Histogram')
            self._update_status('Comparison displayed', ACCENT2)
        except Exception as exc:
            messagebox.showerror('Error', str(exc))

    def apply_otsu(self):
        try:
            gray = self.ensure_gray(self.source_image())
            binary, threshold = otsu_threshold(gray)
            self.current_image = binary
            self.preview_mode = 'after'
            self.refresh_preview()
            self._update_status(f'Otsu threshold applied: T={threshold}', ACCENT)
        except Exception as exc:
            messagebox.showerror('Error', str(exc))

    def blend_with_second(self):
        if self.secondary_image is None:
            messagebox.showwarning('Warning', 'Open second image first.')
            return
        try:
            src = self.source_image()
            result = blend_images(src, self.secondary_image, self.alpha_var.get())
            self.apply_result(result, 'Blend Images')
        except Exception as exc:
            messagebox.showerror('Error', str(exc))

    def subtract_with_second(self):
        if self.secondary_image is None:
            messagebox.showwarning('Warning', 'Open second image first.')
            return
        try:
            src = self.source_image()
            result = subtract_images(src, self.secondary_image)
            self.apply_result(result, 'Image Subtraction')
        except Exception as exc:
            messagebox.showerror('Error', str(exc))

    def zoom_in(self):
        if self.current_image is None:
            return
        self.zoom_scale = min(5.0, self.zoom_scale * 1.15)
        self.refresh_preview()
        self._update_status(f'Zoom: {self.zoom_scale:.2f}x', ACCENT2)

    def zoom_out(self):
        if self.current_image is None:
            return
        self.zoom_scale = max(0.2, self.zoom_scale / 1.15)
        self.refresh_preview()
        self._update_status(f'Zoom: {self.zoom_scale:.2f}x', ACCENT2)

    def _on_wheel(self, event):
        if getattr(event, 'delta', 0) > 0 or getattr(event, 'num', None) == 4:
            self.zoom_in()
        else:
            self.zoom_out()

    def toggle_crop_mode(self):
        if self.current_image is None:
            return
        self.crop_mode = not self.crop_mode
        self.crop_btn.config(text='Exit Crop' if self.crop_mode else 'Crop Mode')
        self._update_status('Crop mode ON' if self.crop_mode else 'Crop mode OFF', WARN)

    def _canvas_to_image_point(self, x, y):
        meta = self.canvas_meta.get('active')
        if meta is None:
            return None
        ix, iy, dw, dh, sw, sh = meta
        if not (ix <= x <= ix + dw and iy <= y <= iy + dh):
            return None
        rx = (x - ix) / dw
        ry = (y - iy) / dh
        px = int(np.clip(rx * sw, 0, sw - 1))
        py = int(np.clip(ry * sh, 0, sh - 1))
        return px, py

    def _crop_press(self, event):
        if not self.crop_mode or self.current_image is None:
            return
        if self._canvas_to_image_point(event.x, event.y) is None:
            return
        self.crop_start = (event.x, event.y)
        if self.crop_rect:
            self.canvas.delete(self.crop_rect)
        self.crop_rect = self.canvas.create_rectangle(event.x, event.y, event.x, event.y, outline=WARN, width=2, dash=(4, 2))

    def _crop_drag(self, event):
        if not self.crop_mode or not self.crop_rect or not self.crop_start:
            return
        x1, y1 = self.crop_start
        self.canvas.coords(self.crop_rect, x1, y1, event.x, event.y)

    def _crop_release(self, event):
        if not self.crop_mode or not self.crop_rect or not self.crop_start:
            return
        p1 = self._canvas_to_image_point(*self.crop_start)
        p2 = self._canvas_to_image_point(event.x, event.y)
        self.crop_start = None
        if p1 is None or p2 is None:
            self.canvas.delete(self.crop_rect)
            self.crop_rect = None
            return
        x1, y1 = p1
        x2, y2 = p2
        l, r = sorted([x1, x2])
        t, b = sorted([y1, y2])
        if r - l < 5 or b - t < 5:
            self.canvas.delete(self.crop_rect)
            self.crop_rect = None
            self._update_status('Crop area too small', DANGER)
            return
        self.current_image = self.current_image[t:b, l:r].copy()
        self.canvas.delete(self.crop_rect)
        self.crop_rect = None
        self.crop_mode = False
        self.crop_btn.config(text='Crop Mode')
        self.preview_mode = 'after'
        self.refresh_preview()
        self._update_status('Crop applied', WARN)


if __name__ == '__main__':
    root = tk.Tk()
    style = ttk.Style()
    try:
        style.theme_use('clam')
    except Exception:
        pass
    app = App(root)
    root.mainloop()
