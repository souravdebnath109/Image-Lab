import cv2
import numpy as np
from matplotlib import pyplot as plt

# ---- Step 1: Read Image ----
img_input = cv2.imread('pnois2.jpg', 0)
img = img_input.copy()

M, N = img.shape

# ---- Step 2: Initialize Filter ----
H = np.ones((M, N), dtype=np.float32)


uk_list = [5,12]
vk_list = [5,0]
D0 = 5  
n = 2    


for k in range(len(uk_list)):
    uk = uk_list[k]
    vk = vk_list[k]
    for u in range(M):
        for v in range(N):

            Dk=np.sqrt((u-N/2-uk)**2 + (v-M/2-vk)**2)
            D_k=np.sqrt(((u-N/2+uk))**2 + (v -M/2+M/2)**2)
        
            Hk = 1 / (1 + (D0 / Dk)**(2 * n))
            H_k = 1 / (1 + (D0 / D_k)**(2 * n))
            H[u, v] = H[u, v] * Hk * H_k

# ---- Step 5: FFT ----
ft = np.fft.fft2(img)
ft_shift = np.fft.fftshift(ft)

# ---- Step 6: Apply Filter ----
ft_filtered = ft_shift * H

# ---- Step 7: Inverse FFT ----
ft_ishift = np.fft.ifftshift(ft_filtered)
img_filtered = np.abs(np.fft.ifft2(ft_ishift))

# ---- Step 8: Display ----
plt.figure(figsize=(12, 6))
plt.subplot(1, 3, 1)
plt.title('Original Image')
plt.imshow(img, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title('Magnitude Spectrum')
plt.imshow(20 * np.log(np.abs(ft_shift) + 1), cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.title('Filtered Image')
plt.imshow(img_filtered, cmap='gray')
plt.axis('off')
plt.show()

# ---- Step 9: Show Filter Itself
