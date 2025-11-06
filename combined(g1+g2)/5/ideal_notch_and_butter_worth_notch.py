import cv2
import numpy as np
from matplotlib import pyplot as plt

# take input
image_path = r"C:/Users/HP/OneDrive/Desktop/4-1/2k20/Lab/CSE 4128 - Image/combined(g1+g2)/5/pnois2.jpg"
img_input = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

img = img_input.copy()

# ---------- Butterworth Notch Reject Filter ----------
def butterworth(img, uk_list, vk_list, D0, n):
    M, N = img.shape
    H = np.ones((M, N), dtype=np.float32)
    for k in range(len(uk_list)):
        uk = uk_list[k]
        vk = vk_list[k]
        for u in range(M):
            for v in range(N):
                Dk = np.sqrt((u - N/2 - uk)**2 + (v - M/2 - vk)**2)
                D_k = np.sqrt((u - N/2 + uk)**2 + (v - M/2 + vk)**2)
                if Dk == 0: Dk = 1e-6
                if D_k == 0: D_k = 1e-6
                Hk = 1 / (1 + (D0 / Dk)**(2 * n))
                H_k = 1 / (1 + (D0 / D_k)**(2 * n))
                H[v, u] = H[v, u] * Hk * H_k
    return H

# ---------- Ideal Notch Reject Filter ----------
def notchReject(img, uk_list, vk_list, D0):
    M, N = img.shape
    H = np.ones((M, N), dtype=np.float32)
    for k in range(len(uk_list)):
        uk = uk_list[k]
        vk = vk_list[k]
        for u in range(M):
            for v in range(N):
                Dk = np.sqrt((u - N/2 - uk)**2 + (v - M/2 - vk)**2)
                D_k = np.sqrt((u - N/2 + uk)**2 + (v - M/2 + vk)**2)
                if Dk <= D0 or D_k <= D0:
                    H[v, u] = 0
    return H

# ---------- Define Noise Points ----------
noise_points = [(272,256),(261,261)]
uk_list, vk_list = [], []
for point in noise_points:
    t1 = abs(256 - point[0])
    t2 = abs(256 - point[1])
    uk_list.append(t1)
    vk_list.append(t2)

D0 = 5
n = 2

# ---------- Generate Both Filters ----------
H_butterworth = butterworth(img, uk_list, vk_list, D0, n)
H_ideal = notchReject(img, uk_list, vk_list, D0)

# ---------- FFT ----------
ft = np.fft.fft2(img)
ft_shift = np.fft.fftshift(ft)
magnitude_spectrum_ac = np.abs(ft_shift)
magnitude_spectrum = 20 * np.log(np.abs(ft_shift) + 1)
magnitude_spectrum = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
ang = np.angle(ft_shift)
ang_ = cv2.normalize(ang, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

# ---------- Apply Butterworth Filter ----------
mag_butter = magnitude_spectrum_ac * H_butterworth
final_result_butter = np.multiply(mag_butter, np.exp(1j * ang))
img_back_butter = np.real(np.fft.ifft2(np.fft.ifftshift(final_result_butter)))
img_back_butter_scaled = cv2.normalize(img_back_butter, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

# ---------- Apply Ideal Notch Filter ----------
mag_ideal = magnitude_spectrum_ac * H_ideal
final_result_ideal = np.multiply(mag_ideal, np.exp(1j * ang))
img_back_ideal = np.real(np.fft.ifft2(np.fft.ifftshift(final_result_ideal)))
img_back_ideal_scaled = cv2.normalize(img_back_ideal, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

# ---------- Plot Both Results ----------
plt.figure(figsize=(18, 12))
plt.suptitle('Frequency Noise Removal Comparison — Butterworth vs Ideal', fontsize=14)

# ======= Original Inputs =======
plt.subplot(3, 4, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Noisy Image')
plt.axis('off')

plt.subplot(3, 4, 2)
plt.imshow(magnitude_spectrum, cmap='gray')
plt.title('Magnitude Spectrum')
plt.axis('off')

plt.subplot(3, 4, 3)
plt.imshow(ang_, cmap='gray')
plt.title('Phase Spectrum')
plt.axis('off')

# ======= Butterworth Filter =======
plt.subplot(3, 4, 5)
plt.imshow(H_butterworth, cmap='gray')
plt.title('Butterworth Notch Filter')
plt.axis('off')

plt.subplot(3, 4, 6)
plt.imshow(mag_butter, cmap='gray')
plt.title('Filtered Spectrum (Butterworth)')
plt.axis('off')

plt.subplot(3, 4, 7)
plt.imshow(img_back_butter_scaled, cmap='gray')
plt.title('Reconstructed (Butterworth)')
plt.axis('off')

# ======= Ideal Filter =======
plt.subplot(3, 4, 9)
plt.imshow(H_ideal, cmap='gray')
plt.title('Ideal Notch Filter')
plt.axis('off')

plt.subplot(3, 4, 10)
plt.imshow(mag_ideal, cmap='gray')
plt.title('Filtered Spectrum (Ideal)')
plt.axis('off')

plt.subplot(3, 4, 11)
plt.imshow(img_back_ideal_scaled, cmap='gray')
plt.title('Reconstructed (Ideal)')
plt.axis('off')

plt.tight_layout()
plt.show()
