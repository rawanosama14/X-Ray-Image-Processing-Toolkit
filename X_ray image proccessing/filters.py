import numpy as np
import cv2


def _ensure_uint8(image):
    if image.dtype == np.uint8:
        return image
    img = image.astype(np.float32)
    img = np.clip(img, 0, 255)
    return img.astype(np.uint8)


def _pad_image(image, pad, mode='constant'):
    if mode == 'constant':
        return np.pad(image, pad, mode='constant', constant_values=0)
    return np.pad(image, pad, mode=mode)


def convolve(image, kernel):
    image = _ensure_uint8(image)
    kernel = kernel.astype(np.float32)
    h, w = image.shape
    k = kernel.shape[0]
    pad = k // 2
    padded = _pad_image(image.astype(np.float32), pad, mode='constant')
    out = np.zeros((h, w), dtype=np.float32)

    for i in range(h):
        for j in range(w):
            region = padded[i:i + k, j:j + k]
            out[i, j] = np.sum(region * kernel)

    return np.clip(out, 0, 255).astype(np.uint8)


def average_filter_kernel(filter_size=3):
    filter_size = max(3, int(filter_size))
    if filter_size % 2 == 0:
        filter_size += 1
    mask = np.ones((filter_size, filter_size), dtype=np.float32)
    mask /= mask.size
    return mask


def gaussian_filter_kernel(filter_size=3, sigma=1.0):
    filter_size = max(3, int(filter_size))
    if filter_size % 2 == 0:
        filter_size += 1
    ax = np.arange(-(filter_size // 2), filter_size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def average_smoothing(image, filter_size=3):
    return convolve(image, average_filter_kernel(filter_size))


def gaussian_smoothing(image, filter_size=3, sigma=1.0):
    return convolve(image, gaussian_filter_kernel(filter_size, sigma))


def _neighborhood_filter(image, filter_size=3, reducer=np.mean, padding_mode='constant'):
    image = _ensure_uint8(image)
    filter_size = max(3, int(filter_size))
    if filter_size % 2 == 0:
        filter_size += 1
    pad = filter_size // 2
    padded = _pad_image(image, pad, mode=padding_mode)
    h, w = image.shape
    out = np.zeros((h, w), dtype=np.uint8)

    for i in range(h):
        for j in range(w):
            window = padded[i:i + filter_size, j:j + filter_size]
            out[i, j] = np.clip(reducer(window), 0, 255)

    return out


def mean_filter(image, filter_size=3):
    return _neighborhood_filter(image, filter_size, reducer=lambda x: int(np.mean(x)))


def median_filter(image, filter_size=3):
    return _neighborhood_filter(image, filter_size, reducer=lambda x: int(np.median(x)))


def min_filter(image, filter_size=3):
    return _neighborhood_filter(image, filter_size, reducer=lambda x: int(np.min(x)))


def max_filter(image, filter_size=3):
    return _neighborhood_filter(image, filter_size, reducer=lambda x: int(np.max(x)))


def otsu_threshold(image):
    image = _ensure_uint8(image)
    hist = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    total = image.size
    sum_total = np.dot(np.arange(256), hist)

    sum_b = 0.0
    w_b = 0.0
    max_var = -1.0
    threshold = 0

    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        between = w_b * w_f * (m_b - m_f) ** 2
        if between > max_var:
            max_var = between
            threshold = t

    binary = np.where(image >= threshold, 255, 0).astype(np.uint8)
    return binary, int(threshold)


def floyd_steinberg_dither(image):
    image = _ensure_uint8(image).astype(np.float32)
    h, w = image.shape
    out = image.copy()

    for y in range(h):
        for x in range(w):
            old = out[y, x]
            new = 255.0 if old >= 128 else 0.0
            err = old - new
            out[y, x] = new
            if x + 1 < w:
                out[y, x + 1] += err * 7 / 16
            if y + 1 < h and x - 1 >= 0:
                out[y + 1, x - 1] += err * 3 / 16
            if y + 1 < h:
                out[y + 1, x] += err * 5 / 16
            if y + 1 < h and x + 1 < w:
                out[y + 1, x + 1] += err * 1 / 16

    return np.clip(out, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(image, amount=0.02):
    image = _ensure_uint8(image)
    noisy = image.copy()
    h, w = image.shape
    n = max(1, int(amount * h * w))

    ys = np.random.randint(0, h, n)
    xs = np.random.randint(0, w, n)
    noisy[ys, xs] = 255

    ys = np.random.randint(0, h, n)
    xs = np.random.randint(0, w, n)
    noisy[ys, xs] = 0
    return noisy


def restore_salt_pepper(image, filter_size=3):
    return median_filter(image, filter_size)
