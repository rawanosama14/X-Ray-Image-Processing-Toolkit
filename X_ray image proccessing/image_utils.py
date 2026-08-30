import cv2
import numpy as np


def load_image(path):
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f'Could not load image from path: {path}')
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def save_image(path, image):
    if image.ndim == 2:
        return cv2.imwrite(path, image)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return cv2.imwrite(path, bgr)


def is_rgb(image):
    return image is not None and image.ndim == 3 and image.shape[2] >= 3


def rgb_to_gray_average(rgb_image):
    r = rgb_image[..., 0].astype(np.int32)
    g = rgb_image[..., 1].astype(np.int32)
    b = rgb_image[..., 2].astype(np.int32)
    return np.clip((r + g + b) / 3, 0, 255).astype(np.uint8)


def rgb_to_gray_weighted(rgb_image):
    gray = 0.3 * rgb_image[..., 0] + 0.59 * rgb_image[..., 1] + 0.11 * rgb_image[..., 2]
    return np.clip(gray, 0, 255).astype(np.uint8)


def rgb_to_gray(rgb_image):
    return rgb_to_gray_average(rgb_image)


def split_rgb_channels(image):
    if not is_rgb(image):
        raise ValueError('Image is not RGB')
    return image[..., 0], image[..., 1], image[..., 2]


def to_rgb(image):
    if is_rgb(image):
        return image
    return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)


def resize_to_match(img1, img2):
    h = min(img1.shape[0], img2.shape[0])
    w = min(img1.shape[1], img2.shape[1])
    if img1.ndim == 3:
        img1 = cv2.resize(img1, (w, h), interpolation=cv2.INTER_AREA)
    else:
        img1 = cv2.resize(img1, (w, h), interpolation=cv2.INTER_AREA)
    if img2.ndim == 3:
        img2 = cv2.resize(img2, (w, h), interpolation=cv2.INTER_AREA)
    else:
        img2 = cv2.resize(img2, (w, h), interpolation=cv2.INTER_AREA)
    return img1, img2
