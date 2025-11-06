# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import math

# Gaussian function
def gaussian_function(x, y, sigma):
    return (1 / (2 * math.pi * (sigma**2))) * math.exp(-((x**2 + y**2) / (2 * sigma**2)))

def gaussian_kernel_function(size, sigma):
    kernel = np.zeros((size, size))
    k = size // 2

    for i in range(-k, k + 1): #x
        for j in range(-k, k + 1): #y
            g = gaussian_function(i, j, sigma)
            kernel[k - j, k + i] = g
    
    #kernel /= np.sum(kernel)
    return kernel


# X-derivative of Gaussian kernel
def x_derivative_gaussian_kernel(size, sigma):
    kernel = np.zeros((size, size), dtype=np.float64)
    k = size // 2

    for i in range(-k, k + 1):  # x
        for j in range(-k, k + 1):  # y
            g = gaussian_function(i, j, sigma)
            kernel[k - j, k + i] = (-i / (sigma**2)) * g  # Correct indexing

    return kernel

# Y-derivative of Gaussian kernel
def y_derivative_gaussian_kernel(size, sigma):
    kernel = np.zeros((size, size), dtype=np.float64)
    k = size // 2

    for i in range(-k, k + 1):  # x
        for j in range(-k, k + 1):  # y
            g = gaussian_function(i, j, sigma)
            kernel[k - j, k + i] = (-j / (sigma**2)) * g  # Correct indexing

    return kernel


sigma = 1.0

gaussian_kernel = gaussian_kernel_function(int(7*sigma)|1,sigma)
x_kernel = x_derivative_gaussian_kernel(int(7*sigma)|1,sigma)
y_kernel = y_derivative_gaussian_kernel(int(7*sigma)|1,sigma)

print(x_kernel,y_kernel)

x_norm = cv2.normalize(x_kernel,None, -25,25, cv2.NORM_MINMAX).astype(np.int16)
y_norm = cv2.normalize(y_kernel,None, -25,25, cv2.NORM_MINMAX).astype(np.int16)

# Visualize with matplotlib
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(gaussian_kernel, cmap="gray")
plt.title("Gaussian Kernel")
plt.colorbar()

plt.subplot(1, 3, 2)
plt.imshow(x_kernel, cmap="gray")  # Seismic shows +ve and -ve nicely
plt.title("X-derivative Kernel")
plt.colorbar()

plt.subplot(1, 3, 3)
plt.imshow(y_kernel, cmap="gray")
plt.title("Y-derivative Kernel")
plt.colorbar()

plt.show()

line_img = cv2.imread('lena.jpg',cv2.IMREAD_GRAYSCALE)

conv_x = cv2.filter2D(line_img.astype(np.float32), -1, kernel=x_kernel)

norm_conv_x = cv2.normalize(conv_x,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)

conv_y = cv2.filter2D(line_img.astype(np.float32), -1, kernel=y_kernel)

norm_conv_y = cv2.normalize(conv_y,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)

grad_magnitude = cv2.magnitude(conv_x.astype(np.float32),conv_y.astype(np.float32))
grad_magnitude = cv2.normalize(grad_magnitude, None, 0, 255, cv2.NORM_MINMAX)
grad_magnitude = grad_magnitude.astype(np.uint8)


# Double thresholding on gradient magnitude
T_high = 150
T_low = 50

# Make a copy to hold thresholded result
edges = np.zeros_like(grad_magnitude, dtype=np.uint8)

for i in range(grad_magnitude.shape[0]):
    for j in range(grad_magnitude.shape[1]):
        if grad_magnitude[i][j] >= T_high:
            edges[i][j] = 255   # strong edge
        elif grad_magnitude[i][j] >= T_low:
            edges[i][j] = 128   # weak edge
        else:
            edges[i][j] = 0     # non-edge



plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.imshow(norm_conv_x, cmap="gray")  # Seismic shows +ve and -ve nicely
plt.title("X-derivative Kernel")
plt.colorbar()

plt.subplot(1, 2, 2)
plt.imshow(norm_conv_y, cmap="gray")
plt.title("Y-derivative Kernel")
plt.colorbar()

plt.show()

# Visualize with matplotlib
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.imshow(grad_magnitude, cmap="gray")
plt.title("Gradient magnitude")
plt.colorbar()

plt.subplot(1, 2, 2)
plt.imshow(edges, cmap="gray")
plt.title("Edges")
plt.colorbar()

plt.show()
