import numpy as np
import cv2
import matplotlib.pyplot as plt

def erosion(img, kernel):
    k_h, k_w = kernel.shape
    pad_h, pad_w = k_h // 2, k_w // 2

    # Pad image with 0 (black) to handle borders
    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)
    output = np.zeros_like(img)

    # Slide kernel over the image
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = padded[i:i+k_h, j:j+k_w]
            # Erosion: pixel remains white (255) only if kernel fits entirely
            if np.array_equal(region & kernel, kernel):
                output[i, j] = 255
            else:
                output[i, j] = 0
    return output


# Example usage
img = np.array([
    [0,0,0,0,0,0],
    [0,255,255,255,0,0],
    [0,255,255,255,0,0],
    [0,255,255,255,0,0],
    [0,0,0,0,0,0]
], dtype=np.uint8)

kernel = np.ones((3,3), dtype=np.uint8)

eroded_img = erosion(img, kernel)

print("Original:\n", img)
print("Eroded:\n", eroded_img)

plt.subplot(1,2,1)
plt.title("Original")
plt.imshow(img, cmap='gray')
plt.axis("off")

plt.subplot(1,2,2)
plt.title("Eroded")
plt.imshow(eroded_img, cmap='gray')
plt.axis("off")

plt.show()
