import cv2
import numpy as np
import matplotlib.pyplot as plt
import math

# Gaussian function


def gaussian_function(u, v, sigma):
    return (1 / (2 * math.pi * (sigma**2))) * math.exp(-((u**2 + v**2) / (2 * sigma**2)))

# Gaussian smoothing kernel


def gaussian_smoothing_kernel(size, sigma):
    size = int(size)
    if size % 2 == 0:  # ensure odd size
        size += 1
    kernel = np.zeros((size, size))
    k = size // 2
    for i in range(-k, k+1):
        for j in range(-k, k+1):
            kernel[i+k, j+k] = gaussian_function(i, j, sigma)
    # Normalize so sum = 1
    kernel /= np.sum(kernel)
    return kernel

# Laplacian of Gaussian (LoG) sharpening function


def log_function(u, v, sigma):
    return ((u**2 + v**2 - 2 * (sigma**2)) / (sigma**4)) * math.exp(-((u**2 + v**2) / (2 * sigma**2)))

# Gaussian sharpening kernel


def gaussian_sharpening_kernel(size, sigma):
    size = int(size)
    if size % 2 == 0:  # ensure odd size
        size += 1
    kernel = np.zeros((size, size))
    k = size // 2
    for i in range(-k, k+1):
        for j in range(-k, k+1):
            kernel[i+k, j+k] = log_function(i, j, sigma)
    # Zero mean for sharpening
    kernel -= np.mean(kernel)
    return kernel


# Test
sigma = 1
smoothing_kernel = gaussian_smoothing_kernel(5*sigma, sigma)
sharpening_kernel = gaussian_sharpening_kernel(7*sigma, sigma)

print("Smoothing Kernel (Gaussian):\n", smoothing_kernel)
print("\nSharpening Kernel (LoG):\n", sharpening_kernel)

# Visualization
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(smoothing_kernel, cmap="viridis")
plt.colorbar()
plt.title("Gaussian Smoothing Kernel")

plt.subplot(1, 2, 2)
plt.imshow(smoothing_kernel, cmap="seismic")  # red=positive, blue=negative
plt.colorbar()
plt.title("LoG (Sharpening) Kernel")

plt.show()


img_color = cv2.imread('lena.jpg', 1)
# 2nd parameter 0--> gray image 1--> color image
img_gray = cv2.imread('lena.jpg', cv2.IMREAD_GRAYSCALE)
print(img_color.shape)

cv2.imshow('Original image', img_color)
cv2.imshow('Gray_scale image', img_gray)
cv2.waitKey(0)

b1, g1, r1 = cv2.split(img_color)

b = img_color.copy()
# set green and red channels to 0
b[:, :, 1] = 0
b[:, :, 2] = 0

g = img_color.copy()
# set blue and red channels to 0
g[:, :, 0] = 0
g[:, :, 2] = 0

r = img_color.copy()
# set blue and green channels to 0
r[:, :, 0] = 0
r[:, :, 1] = 0
# RGB - Blue
cv2.imshow('B-RGB', b)
# RGB - Green
cv2.imshow('G-RGB', g)
# RGB - Red
cv2.imshow('R-RGB', r)
cv2.waitKey(0)


merged = cv2.merge((b1, g1, r1))
cv2.imshow("Merged", merged)
cv2.waitKey(0)
