# -*- coding: utf-8 -*-
"""
Created on Mon Aug 11 03:29:53 2025

@author: Choyan Barua
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np

# ---- 1. Load image ----
image_path = "./lena.jpg"  # Replace with your image path

# Load in color mode (BGR in OpenCV)
img_color = cv2.imread(image_path, cv2.IMREAD_COLOR)

# Load in grayscale mode
img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# ---- 2. Show images using OpenCV ----
#cv2.imshow("Color Image", img_color)
#cv2.imshow("Grayscale Image", img_gray)

# Wait for a key press and close windows
#cv2.waitKey(0)
#cv2.destroyAllWindows()

# ---- 3. Show images using Matplotlib ----
plt.figure(figsize=(10, 5)) #size in inches=> DPI=100, 10*100=1000px, 5*100=500px

# Matplotlib expects RGB, so convert from BGR
img_rgb = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)

plt.subplot(1, 2, 1) #Dividing the plot into 1 row and two columns and this for the 1st position
plt.imshow(img_rgb)
plt.title("Color Image (RGB)")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img_gray, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")


# Add 50 pixels of padding to all sides, with black color (0,0,0)
padded_img = cv2.copyMakeBorder(
    img_color,
    top=50,
    bottom=50,
    left=50,
    right=50,
    borderType=cv2.BORDER_CONSTANT,
    value=[0, 255, 0]  # RGB for black padding
)

# --- 2️⃣ Normalization ---
# Scale pixel values to [0, 1]

# --- Show results ---
#cv2.imshow("Original", img_color)
#cv2.imshow("Padded", padded_img)
#cv2.waitKey(0)
#cv2.destroyAllWindows()



# Normalize image gray image
normalized_image = cv2.normalize(
    img_gray, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

# Display original and normalized images
#cv2.imshow('Original Image', img_gray)
#cv2.imshow('Normalized Image', normalized_image)
#cv2.waitKey(0)
#cv2.destroyAllWindows()


#Normalization for color image
# Use gray image of a color image, for normalization
# Normalize grayscale image
normalized_gray_image = cv2.normalize(
    img_gray, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

# Convert normalized grayscale image back to color
normalized_color_image = cv2.cvtColor(
    normalized_gray_image, cv2.COLOR_GRAY2BGR)

# Display original and normalized images
#cv2.imshow('Original Image', img_color)
#cv2.imshow('Normalized Image', normalized_color_image)
#cv2.waitKey(0)
#cv2.destroyAllWindows()



# Split the image into Blue, Green, Red channels
b, g, r = cv2.split(img_color)

# Show each channel
cv2.imshow('Blue Channel', b)
cv2.imshow('Green Channel', g)
cv2.imshow('Red Channel', r)

# into a coloured/multi-channeled image
image_merge = cv2.merge([b, g, r])

# Displaying Merged RGB image
cv2.imshow("RGB_Image", image_merge)

# Waits for user to press any key
cv2.waitKey(0)
cv2.destroyAllWindows()




