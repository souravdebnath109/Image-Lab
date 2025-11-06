

import cv2
import numpy as np
import matplotlib.pyplot as plt
import math

# ------------------ Gaussian Function ------------------
def gaussian_function(x, y, sigma):
    return (1 / (2 * math.pi * (sigma**2))) * math.exp(-((x**2 + y**2) / (2 * sigma**2)))


# ------------------ Gaussian Kernel ------------------
def gaussian_kernel_function(size, sigma):
    kernel = np.zeros((size, size))
    k = size // 2
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            g = gaussian_function(i, j, sigma)
            kernel[k - j, k + i] = g # kernerl e spot vaue ditese
    return kernel


# ------------------ X-derivative of Gaussian ------------------
def x_derivative_gaussian_kernel(size, sigma):
    kernel = np.zeros((size, size), dtype=np.float64)
    k = size // 2
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            g = gaussian_function(i, j, sigma)
            kernel[k - j, k + i] = (-i / (sigma**2)) * g
    return kernel


# ------------------ Y-derivative of Gaussian ------------------
def y_derivative_gaussian_kernel(size, sigma):
    kernel = np.zeros((size, size), dtype=np.float64)
    k = size // 2
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            g = gaussian_function(i, j, sigma)
            kernel[k - j, k + i] = (-j / (sigma**2)) * g
    return kernel


# ------------------ Laplacian of Gaussian ------------------
def log_function(u, v, sigma):
    factor = (u**2 + v**2 - 2*sigma**2) / sigma**4
    return factor * gaussian_function(u, v, sigma)


def gaussian_sharpening_kernel(size, sigma):
    size = int(size) | 1
    kernel = np.zeros((size, size))
    k = size // 2
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            kernel[k - j, k + i] = log_function(i, j, sigma)
    kernel -= np.mean(kernel)
    return kernel


# ------------------ Double Thresholding ------------------
def double_thresholding(grad_img, T_high, T_low):
    grad_magnitude = cv2.normalize(grad_img, None, 0, 255, cv2.NORM_MINMAX)
    grad_magnitude = grad_magnitude.astype(np.uint8)
    out = grad_magnitude.copy()

    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            if out[i, j] > T_high:
                out[i, j] = 255
            elif out[i, j] > T_low:
                out[i, j] = 128
            else:
                out[i, j] = 0
    return out


# ------------------ Zero Crossing ------------------
def zero_crossing(log_img):
    M, N = log_img.shape
    zero_crossed = np.zeros((M, N))
    zero_strength = np.zeros((M, N))

    for i in range(1, M - 1):
        for j in range(1, N - 1):
            if (log_img[i, j] * log_img[i + 1, j] < 0 or 
                log_img[i, j] * log_img[i - 1, j] < 0 or 
                log_img[i, j] * log_img[i, j + 1] < 0 or 
                log_img[i, j] * log_img[i, j - 1] < 0):
                zero_crossed[i, j] = log_img[i, j]
                zero_strength[i, j] = (
                    abs(log_img[i, j] - log_img[i + 1, j]) +
                    abs(log_img[i, j] - log_img[i - 1, j]) +
                    abs(log_img[i, j] - log_img[i, j + 1]) +
                    abs(log_img[i, j] - log_img[i, j - 1])
                )
            else:
                zero_crossed[i, j] = 0
                zero_strength[i, j] = 0
    return zero_crossed, zero_strength


def threshold_zs(zero_strength, Th):
    out = zero_strength.copy()
    out[out > Th] = 255
    out[out <= Th] = 0
    return out


# ==========================================================
#                  MAIN EXECUTION
# ==========================================================
sigma = 1.0

x_kernel = x_derivative_gaussian_kernel(int(7 * sigma) | 1, sigma)  #simply ensures the kernel size is odd.
y_kernel = y_derivative_gaussian_kernel(int(7 * sigma) | 1, sigma)

#  FIX: Check image loading
building_img = cv2.imread('Lena.jpg', 0)
if building_img is None:
    raise FileNotFoundError("Error: Could not read 'Lena.jpg'. Please check the path or file name.")

dx_building = cv2.filter2D(building_img.astype(np.float32), -1, np.flipud(np.fliplr(x_kernel)))  #ouput same isze of input
dy_building = cv2.filter2D(building_img.astype(np.float32), -1, np.flipud(np.fliplr(y_kernel)))  #

mag_building = cv2.magnitude(dx_building, dy_building) #sqrroot
out = double_thresholding(mag_building, 150, 100)

# ---------- Display ----------
plt.figure(figsize=(12, 5))
plt.subplot(1, 3, 1)
plt.imshow(building_img, cmap="gray")
plt.title("Original Image")

plt.subplot(1, 3, 2)
plt.imshow(dx_building, cmap="gray")
plt.title("X Derivative")

plt.subplot(1, 3, 3)
plt.imshow(dy_building, cmap="gray")
plt.title("Y Derivative")
plt.show()

plt.figure(figsize=(10, 4))
plt.imshow(mag_building, cmap="gray")
plt.title("Gradient Magnitude Image")
plt.show()

plt.figure(figsize=(10, 4))
plt.imshow(out, cmap="gray")
plt.title("Double Thresholded Image")
plt.show()


# ==========================================================
#                   LoG SECTION
# ==========================================================
def add_gaussian_noise(img, mean=0, sigma=1):
    gauss = np.random.normal(mean, sigma, img.shape).astype(np.float32)
    noisy_img = np.clip(img.astype(np.float32) + gauss, 0, 255).astype(np.uint8)
    return noisy_img


Lena = cv2.imread('Lena.jpg', 0)
if Lena is None:
    raise FileNotFoundError("Error: Could not read 'Lena.jpg'. Please check the path or file name.")

Lena = add_gaussian_noise(Lena)
log_kernel = gaussian_sharpening_kernel((9 * 1) | 1, 1)   #simply ensures the kernel size is odd.
log_Lena = cv2.filter2D(Lena.astype(np.float32), -1, np.flipud(np.fliplr(log_kernel)))

zc, zs = zero_crossing(log_Lena)
edge_lena = threshold_zs(zs, 10)

plt.figure(figsize=(12, 5))
plt.subplot(1, 3, 1)
plt.imshow(cv2.normalize(log_Lena, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cmap="gray")
plt.title("LoG Image")

plt.subplot(1, 3, 2)
plt.imshow(cv2.normalize(zc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cmap="gray")
plt.title("Zero Crossing")

plt.subplot(1, 3, 3)
plt.imshow(cv2.normalize(zs, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cmap="gray")
plt.title("Zero Crossing Strength")
plt.show()

plt.figure(figsize=(10, 4))
plt.imshow(edge_lena, cmap="gray")
plt.title("Final Thresholded Edge Image")
plt.show()
