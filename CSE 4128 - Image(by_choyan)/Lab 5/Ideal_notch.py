import cv2
import numpy as np
from matplotlib import pyplot as plt


img_input = cv2.imread('pnois2.jpg', 0)
img = img_input.copy()

M,N = img.shape

H = np.ones((M, N), dtype=np.float32)

uk_list = [261]
vk_list = [261]
D0 = 1  # cutoff radius

# ---- Step 5: Build the Ideal Notch Reject Filter ----
for k in range(len(uk_list)):
    uk = uk_list[k]
    vk = vk_list[k]
    for u in range(M):
        for v in range(N):

            Dk=np.sqrt((u-(N/2+uk-N/2))**2 + 
                         (v-(M/2+vk-M/2))**2)
            D_k=np.sqrt((u-(N/2-(uk-N/2)))**2 + 
                         (v -(M/2-(vk -M/2)))**2)
            
            if Dk <= D0 or D_k <= D0:
                H[u, v] = 0


ft = np.fft.fft2(img)
ft_shift = np.fft.fftshift(ft)

magnitude_spectrum_ac = np.abs(ft_shift)
magnitude_spectrum = 20 * np.log(np.abs(ft_shift)+1)

ang = np.angle(ft_shift)
ang_ = cv2.normalize(ang, None,0,255,cv2.NORM_MINMAX,dtype=cv2.CV_8U) 



ft_filtered=ft_shift*H

ft_ishift=np.fft.ifftshift(ft_filtered)
img_filtered=np.fft.ifft2(ft_ishift)
img_filtered=np.abs(img_filtered)


plt.figure(figsize=(8,4))
plt.imshow(img,cmap='gray')
plt.show()

plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.imshow(magnitude_spectrum,cmap='gray')
plt.subplot(1,2,2)
plt.imshow(ang_,cmap='gray')

norm = cv2.normalize(H, None, 0,255,cv2.NORM_MINMAX,dtype=cv2.CV_8U)
plt.figure(figsize=(8,4))
plt.imshow(cv2.normalize(H, None, 0,255,cv2.NORM_MINMAX,dtype=cv2.CV_8U),cmap='gray')
plt.show()


plt.figure(figsize=(8,4))
plt.imshow(img_filtered,cmap='gray')
plt.show()



plt.show()