# ==============================================
# Fourier Transform - Ideal Notch Reject Filter
# ==============================================

import cv2
import numpy as np
from matplotlib import pyplot as plt

# Step 1: Read the grayscale input image
img = cv2.imread('pnois2.jpg', 0)
if img is None:
    raise FileNotFoundError("Image not found. Please check the filename.")

# Display input image
plt.figure(figsize=(5,5))
plt.title("Input Image")
plt.imshow(img, cmap='gray')
plt.axis('off')
plt.show()

# Step 2: Compute DFT (F(u,v)) and shift to center
f = np.fft.fft2(img)
fshift = np.fft.fftshift(f)

# Step 3: Compute the Power Spectrum
magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)

plt.figure(figsize=(5,5))
plt.title("Power Spectrum |F(u,v)|")
plt.imshow(magnitude_spectrum, cmap='gray')
plt.axis('off')
plt.show()

# Step 4: Define notch reject filter parameters
rows, cols = img.shape
crow, ccol = rows // 2, cols // 2  # Center of frequency rectangle

# User-defined noise coordinates and notch radius
notch_coords = [(261, 261), (251, 251)]   # Example noise points
D0 = 10  # Radius of the notch

# Create Notch Reject Filter H(u,v)
H = np.ones((rows, cols), np.float32)

for (u0, v0) in notch_coords:
    for u in range(rows):
        for v in range(cols):
            Dk = np.sqrt((u - u0)**2 + (v - v0)**2)
            D_k = np.sqrt((u + u0 - rows)**2 + (v + v0 - cols)**2)
            if Dk <= D0 or D_k <= D0:
                H[u, v] = 0

plt.figure(figsize=(5,5))
plt.title("Notch Reject Filter H(u,v)")
plt.imshow(H, cmap='gray')
plt.axis('off')
plt.show()

# Step 5: Apply the Notch Reject Filter
G = fshift * H

# Step 6: Apply the Inverse DFT
img_back = np.fft.ifftshift(G)
img_filtered = np.fft.ifft2(img_back)
img_filtered = np.abs(img_filtered)

# Normalize output
img_filtered = cv2.normalize(img_filtered, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# Step 7: Display results
plt.figure(figsize=(12,6))

plt.subplot(1,3,1)
plt.title("Input Image")
plt.imshow(img, cmap='gray')
plt.axis('off')

plt.subplot(1,3,2)
plt.title("Power Spectrum")
plt.imshow(magnitude_spectrum, cmap='gray')
plt.axis('off')

plt.subplot(1,3,3)
plt.title("Filtered Image (After Inverse DFT)")
plt.imshow(img_filtered, cmap='gray')
plt.axis('off')

plt.show()
