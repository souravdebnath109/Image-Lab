# -*- coding: utf-8 -*-
"""
Created on Wed Aug 27 02:54:51 2025

@author: Choyan Barua
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def gaussian_derivative_kernels(sigma):
    size = int(7 * sigma) | 1
    k = size // 2
    Gx = np.zeros((size, size), dtype=np.float32)
    Gy = np.zeros((size, size), dtype=np.float32)

    for i in range(size):
        for j in range(size):
            x = j - k
            y = i - k
            G = (1/(2*np.pi*sigma**2)) * np.exp(-(x**2 + y**2)/(2*sigma**2))
            Gx[i, j] = -(x / (sigma**2)) * G
            Gy[i, j] = -(y / (sigma**2)) * G

    return Gx, Gy


img = cv2.imread("Lena.jpg", cv2.IMREAD_GRAYSCALE)


sigma = 1.0
Gx, Gy = gaussian_derivative_kernels(sigma)

print(Gx,Gy)

Ix = cv2.filter2D(img.astype(np.float32), -1, Gx)
Iy = cv2.filter2D(img.astype(np.float32), -1, Gy)


gradient_magnitude = cv2.magnitude(Ix.astype(np.float32), Iy.astype(np.float32))
gradient_magnitude = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX)
gradient_magnitude = gradient_magnitude.astype(np.uint8)


Ix = cv2.normalize(Ix, None, 0, 255, cv2.NORM_MINMAX)
Ix = Ix.astype(np.uint8)
Iy = cv2.normalize(Ix, None, 0, 255, cv2.NORM_MINMAX)
Iy = Iy.astype(np.uint8)


T_low = 50
T_high = 100

M, N = gradient_magnitude.shape
edges_double = np.zeros_like(gradient_magnitude, dtype=np.uint8)

for i in range(M):
    for j in range(N):
        if gradient_magnitude[i, j] >= T_high:
            edges_double[i, j] = 255   
        elif gradient_magnitude[i, j] >= T_low:
            edges_double[i, j] = 128   
        else:
            edges_double[i, j] = 0     


plt.figure(figsize=(12,5))

plt.subplot(1,5,1)
plt.title("Original Image")
plt.imshow(img, cmap='gray')

plt.subplot(1,5,2)
plt.title("X component")
plt.imshow(Ix, cmap='gray')

plt.subplot(1,5,3)
plt.title("Y component")
plt.imshow(Iy, cmap='gray')

plt.subplot(1,5,4)
plt.title("Gradient Magnitude")
plt.imshow(gradient_magnitude, cmap='gray')

plt.subplot(1,5,5)
plt.title("Thresholding (0/128/255)")
plt.imshow(edges_double, cmap='gray')

plt.show()