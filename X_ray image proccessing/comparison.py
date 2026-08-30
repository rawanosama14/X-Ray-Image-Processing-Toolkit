import numpy as np
import matplotlib.pyplot as plt


def crop_to_same_size(images):
    min_height = min(img.shape[0] for img in images)
    min_width = min(img.shape[1] for img in images)

    cropped_images = []
    for img in images:
        cropped_images.append(img[:min_height, :min_width])

    return cropped_images


def image_difference(img1, img2):
    img1, img2 = crop_to_same_size([img1, img2])

    # نحول لـ int عشان الطرح يبقى صح
    img1 = img1.astype(np.int16)
    img2 = img2.astype(np.int16)

    diff = np.abs(img1 - img2).astype(np.uint8)

    max_val = np.max(diff)

    # لو مفيش فرق تقريبًا
    if max_val == 0:
        return diff, False

    # نكبر الفرق بصريًا عشان يبقى واضح
    enhanced_diff = ((diff / max_val) * 255).astype(np.uint8)

    return enhanced_diff, True


def compare_results(original, stretched, equalized, solarized):
    original, stretched, equalized, solarized = crop_to_same_size(
        [original, stretched, equalized, solarized]
    )

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(original, cmap='gray')
    plt.title("Original")
    plt.axis('off')

    plt.subplot(2, 2, 2)
    plt.imshow(stretched, cmap='gray')
    plt.title("Histogram Stretching")
    plt.axis('off')

    plt.subplot(2, 2, 3)
    plt.imshow(equalized, cmap='gray')
    plt.title("Histogram Equalization")
    plt.axis('off')

    plt.subplot(2, 2, 4)
    plt.imshow(solarized, cmap='gray')
    plt.title("Solarization")
    plt.axis('off')

    plt.tight_layout()
    plt.show()