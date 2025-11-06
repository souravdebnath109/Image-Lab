# Fourier transform - guassian lowpass filter

import cv2
import numpy as np
from matplotlib import pyplot as plt

# take input
img = cv2.imread('pnois2.jpg', 0)

uk_list = [5,16]
vk_list = [5,0]
D0 = 5  
n = 2    

M,N = img.shape
H = np.ones((M,N), np.float32)

for k in range(len(uk_list)):
    uk = uk_list[k]
    vk = vk_list[k]
    for u in range(M):
        for v in range(N):

            Dk=np.sqrt((u-N/2-uk)**2 + (v-M/2-vk)**2)
            D_k=np.sqrt(((u-N/2+uk))**2 + (v -M/2+M/2)**2)
        
            Hk = 1 / (1 + (D0 / Dk)**(2 * n))
            H_k = 1 / (1 + (D0 / D_k)**(2 * n))
            H[v, u] = H[v, u] * Hk * H_k

#%%
# fourier transform
ft = np.fft.fft2(img)
ft_shift = np.fft.fftshift(ft)
#ft_shift = ft
magnitude_spectrum_ac = np.abs(ft_shift)
magnitude_spectrum = 20 * np.log(np.abs(ft_shift)+1)
magnitude_spectrum = cv2.normalize(magnitude_spectrum, None,0,255,cv2.NORM_MINMAX,dtype=cv2.CV_8U) 
ang = np.angle(ft_shift)
ang_ = cv2.normalize(ang, None,0,255,cv2.NORM_MINMAX,dtype=cv2.CV_8U) 


#Apply filter here

magnitude_spectrum_ac = magnitude_spectrum_ac * H

## phase add F(u,v)=∣F(u,v)∣*e^jθ(u,v)
final_result = np.multiply(magnitude_spectrum_ac, np.exp(1j*ang))

# inverse fourier
img_back = np.real(np.fft.ifft2(np.fft.ifftshift(final_result)))
img_back_scaled = cv2.normalize(img_back, None, 0,255,cv2.NORM_MINMAX,dtype=cv2.CV_8U)


## plot
cv2.imshow("input", img_input)
cv2.imshow("Magnitude Spectrum",magnitude_spectrum)
cv2.imshow("Phase", ang_)
cv2.waitKey(0)
cv2.imshow("Inverse transform",img_back_scaled)

cv2.waitKey(0)
cv2.destroyAllWindows()