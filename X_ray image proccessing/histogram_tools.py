import numpy as np
import matplotlib.pyplot as plt


def compute_histogram(image):
    histogram = np.zeros(256, dtype=int)
    flat = image.ravel()
    for intensity in flat:
        histogram[int(intensity)] += 1
    return histogram


def plot_histogram(image, title='Histogram'):
    histogram = compute_histogram(image)
    plt.figure(figsize=(8, 4))
    plt.bar(range(256), histogram, width=1.0)
    plt.title(title)
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def histogram_stretching(image):
    image = image.astype(np.uint8)
    i_min = int(image.min())
    i_max = int(image.max())
    if i_max == i_min:
        return image.copy()
    stretched = ((image.astype(np.float32) - i_min) * 255.0 / (i_max - i_min))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def histogram_equalization(image):
    image = image.astype(np.uint8)
    histogram = compute_histogram(image)
    total_pixels = image.size
    cdf = np.cumsum(histogram) / total_pixels
    transform = np.round(cdf * 255).astype(np.uint8)
    return transform[image]


def show_histogram_comparison(original, processed, title1='Original Histogram', title2='Processed Histogram'):
    h1 = compute_histogram(original)
    h2 = compute_histogram(processed)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].bar(range(256), h1, width=1.0)
    ax[0].set_title(title1)
    ax[1].bar(range(256), h2, width=1.0)
    ax[1].set_title(title2)
    plt.tight_layout()
    plt.show()
