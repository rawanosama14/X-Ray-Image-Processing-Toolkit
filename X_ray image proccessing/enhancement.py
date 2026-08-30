import numpy as np


def _ensure_uint8(image):
    if image.dtype == np.uint8:
        return image
    return np.clip(image, 0, 255).astype(np.uint8)


def increase_brightness(image, value):
    image = _ensure_uint8(image)
    return np.clip(image.astype(np.int16) + int(value), 0, 255).astype(np.uint8)


def decrease_brightness(image, value):
    image = _ensure_uint8(image)
    return np.clip(image.astype(np.int16) - int(value), 0, 255).astype(np.uint8)


def multiply_intensity(image, factor):
    image = _ensure_uint8(image)
    return np.clip(image.astype(np.float32) * float(factor), 0, 255).astype(np.uint8)


def divide_intensity(image, factor):
    image = _ensure_uint8(image)
    factor = max(float(factor), 1e-6)
    return np.clip(image.astype(np.float32) / factor, 0, 255).astype(np.uint8)


def negative_image(image):
    image = _ensure_uint8(image)
    return (255 - image).astype(np.uint8)


def solarization(image, threshold=100, mode='dark'):
    image = _ensure_uint8(image)
    threshold = int(threshold)
    out = image.copy()
    if mode == 'light':
        mask = image > threshold
    else:
        mask = image < threshold
    out[mask] = 255 - out[mask]
    return out


def binary_threshold(image, threshold=128):
    image = _ensure_uint8(image)
    return np.where(image > int(threshold), 255, 0).astype(np.uint8)
