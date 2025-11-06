# -*- coding: utf-8 -*-
"""
Created on Sat Aug 23 11:33:57 2025
@author: HP
"""

import cv2
import numpy as np

def gaussian_deri(size, sig):
    k = size // 2
    
    kernel = np.zeros((size, size), dtype=np.float32)
    dg_dx = np.zeros((size, size), dtype=np.float32)
    dg_dy = np.zeros((size, size), dtype=np.float32)
    
    for i in range(size):
        for j in range(size):
            m = i - k   # x offset
            n = j - k   # y offset
            
            G = (1/(2*np.pi*sig**2)) * np.exp(-(m*m + n*n)/(2*sig**2))
            kernel[i, j] = G
            
            dg_dx[i, j] = -(m/(sig**2)) * G
            dg_dy[i, j] = -(n/(sig**2)) * G
            
    return dg_dx, dg_dy

gx, gy = gaussian_deri(7, 1)

print(gx,gy)


nr_gx = gx / np.sum((gx))
nr_gy = gy / np.sum((gy))


print("dg/dx (Gaussian derivative in x):")
print(gx)
print("\n")
print("dg/dy (Gaussian derivative in y):")
print(gy)

image = cv2.imread('lena.jpg', cv2.IMREAD_GRAYSCALE)


cx = cv2.filter2D(image, cv2.CV_32F, gx)

cxn = cv2.normalize(cx, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


cy = cv2.filter2D(image, cv2.CV_32F, gy)
cyn = cv2.normalize(cy,None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# Gradient magnitude
g_m = cv2.magnitude(cx, cy)

# Normalize for display
g_m = cv2.normalize(g_m, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


T_high = 150
T_low = 100


g_m = cv2.magnitude(cx, cy)
g_m = cv2.normalize(g_m, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# Gradient orientation
theta = np.arctan2(cy, cx)           # radians
theta_deg = np.degrees(theta)        # degrees

theta_disp = cv2.normalize(theta_deg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

cv2.imshow('Gradient Orientation', theta_disp)

edges = np.zeros_like(g_m, dtype= np.uint8)

for i in range (g_m.shape[0]):
    for j in range (g_m.shape[1]):
        if g_m[i,j]>=T_high:
            edges[i,j] = 255
        elif g_m[i,j] >=T_low:
            edges[i,j] = 128
        else:
            edges [i,j] =0
        




cv2.imshow('original', image)
cv2.imshow('convolved with dg/gx', cxn)
cv2.imshow('convolved with dg/gy', cyn)
cv2.imshow('Magnitued', g_m)
cv2.imshow('Edges', edges)

cv2.waitKey(0)
cv2.destroyAllWindows()
