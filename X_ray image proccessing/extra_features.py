import cv2
import numpy as np
from image_utils import resize_to_match, to_rgb


def pseudo_coloring(image):
    colored = cv2.applyColorMap(image, cv2.COLORMAP_JET)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def clahe_enhancement(image):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


def sharpen_image(image):
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(image, -1, kernel)


def blend_images(img1, img2, alpha=0.5):
    img1_rgb, img2_rgb = to_rgb(img1), to_rgb(img2)
    img1_rgb, img2_rgb = resize_to_match(img1_rgb, img2_rgb)
    out = alpha * img1_rgb.astype(np.float32) + (1 - alpha) * img2_rgb.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def subtract_images(img1, img2):
    img1_rgb, img2_rgb = to_rgb(img1), to_rgb(img2)
    img1_rgb, img2_rgb = resize_to_match(img1_rgb, img2_rgb)
    diff = np.abs(img1_rgb.astype(np.int16) - img2_rgb.astype(np.int16))
    return np.clip(diff, 0, 255).astype(np.uint8)


def morph_operation(image, operation='dilate', ksize=3):
    ksize = max(1, int(ksize))
    kernel = np.ones((ksize, ksize), dtype=np.uint8)
    if operation == 'dilate':
        return cv2.dilate(image, kernel, iterations=1)
    if operation == 'erode':
        return cv2.erode(image, kernel, iterations=1)
    if operation == 'open':
        return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
    if operation == 'close':
        return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
    raise ValueError('Unsupported morphology operation')
