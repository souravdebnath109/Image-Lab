  #  pip install matplotlib 
import cv2
import numpy as np
import matplotlib.pyplot as plt
import math
# Gaussian function
def LoG(x, y, sigma):
    factor = -1 / (math.pi * sigma**4)
    r2 = x**2 + y**2
    return factor * (1 - (r2 / (2 * sigma**2))) * np.exp(-r2 / (2 * sigma**2))

# def LoG_Kernel_Generator(size, sigma):
#     kernel = np.zeros((size, size))
#     k = size // 2

#     for i in range(-k, k + 1): #x
#         for j in range(-k, k + 1): #y
#             g = LoG(i, j, sigma)
#             kernel[k - j, k + i] = g
    
#     #kernel /= np.sum(kernel)
#     return kernel
def LoG_Krnl_Generator(size, sigma):
    k = size // 2
    kernel = [[LoG(i, j, sigma) for i in range(-k, k+1)] for j in range(-k, k+1)] # i inner loop  and j outer loop j fix kore i er value inner loop e vary korbe then i fix kore j vary korbe
    
    return np.array(kernel)


sigma = 1
size = int(9 * sigma) | 1;# 1 er sathe bitwise OR kore odd number banano hoyeche karon odd size er kernel lage
log_kernel = LoG_Krnl_Generator(size,sigma)

img = cv2.imread('Lena.jpg',cv2.IMREAD_GRAYSCALE)
#img = add_gaussian_noise(img)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.imshow(log_kernel, cmap="magma")
plt.title("Fig 1: LoG Kernel")

plt.subplot(1, 2, 2)
plt.imshow(img, cmap="gray")
plt.title("Fig 2: actual Image")
plt.show()


conv_img = cv2.filter2D(img.astype(np.float32), -1, kernel=log_kernel)
norm_conv_img = cv2.normalize(conv_img,None,0,255,cv2.NORM_MINMAX).astype(np.int8)

def find_zerocrossing(img):
    img = img.astype(np.float32)  
    M, N = img.shape
    zero_crossed_img = np.zeros_like(img, dtype=np.float32)
    zero_strength_img = np.zeros_like(img, dtype=np.float32)
    for i in range(1, M-1):#one row and column skip kora hoyeche karon tar neighbor nai
        for j in range(1, N-1):#one row and column skip kora hoyeche karon tar neighbor nai
            # Check zero-crossing in vertical or horizontal neighbors
            if (img[i+1, j] * img[i-1, j] < 0) or (img[i, j+1] * img[i, j-1] < 0):#zero crossing hole
                zero_crossed_img[i, j] = img[i,j]
                zero_strength_img[i, j] = abs(img[i,j]-img[i+1,j])+abs(img[i,j]-img[i-1,j])+abs(img[i,j]-img[i,j+1])+abs(img[i,j]-img[i,j-1])
            else:
                zero_crossed_img[i, j] = 0

    return (zero_crossed_img,zero_strength_img)

zero_crossed_img,zero_strength_img = find_zerocrossing(conv_img)
norm_zero_crossed_img = cv2.normalize(zero_crossed_img,None,0,255,cv2.NORM_MINMAX).astype(np.int8)
norm_zero_strength_img = cv2.normalize(zero_strength_img,None,0,255,cv2.NORM_MINMAX).astype(np.int8)

plt.figure(figsize=(10, 4))
plt.subplot(1,3,1)
plt.imshow(norm_conv_img,cmap="gray")
plt.title("Fig 3: Image after convolution")
plt.subplot(1,3,2)
plt.imshow(norm_zero_crossed_img,cmap="gray")
plt.title("Fig 4:Image after Zero Cross")
plt.subplot(1,3,3)
plt.imshow(zero_strength_img,cmap="gray")
plt.title("Fig 5: Strength Image is crossed zero")
plt.show()

def thresholding(img,th):
    M, N = img.shape
    threshold_img = np.zeros_like(img, dtype=np.float32)
    for i in range(M):
        for j in range(N):
            if img[i,j]>th:
                threshold_img[i,j] = 255
            else:
                threshold_img[i,j] = 0
    return threshold_img


threshold_img =thresholding(zero_strength_img,10)
norm_threshold_img = cv2.normalize(threshold_img,None,0,255,cv2.NORM_MINMAX).astype(np.int8)
plt.figure(figsize=(10, 4))
plt.imshow(threshold_img,cmap="gray")
plt.title("Fig 6: Image after Thresholding")
plt.show()



norm_zero_strength_img


zero_strength_img



def formula_local_variance(img,i,j):
    t = 0
    square = 0
    for m in range(i-1,i+2):#range(i-1, i+2) means i-1, i, i+1 → 3 values.
        for n in range(j-1,j+2):
            t += img[m,n]
            square += img[m,n] ** 2
    var = square/9 - (t/9) ** 2
    return var


def local_variance(img):
    #8-neighbor variance
    M,N = img.shape
    var_img = np.zeros_like(img, dtype=np.float32)
    for i in range (1,M-1):#padding er jonno karon neighbour lage 
        for j in range (1,N-1):
            var = formula_local_variance(img,i,j)
            var_img[i,j] = var
    return var_img
# Built-in function for calculating variance among 3x3 neighbours
def local_variance_cv(img, ksize=3):
    img = img.astype(np.float32)
    mean = cv2.blur(img, (ksize, ksize))#For each pixel, it replaces the value with the average of a ksize × ksize window around it.
    mean_sq = cv2.blur(img**2, (ksize, ksize))#mean_sq = average of squared pixel values in the window.
    var = mean_sq - mean**2 #formula for variance

    # Mask out border pixels
    pad = ksize // 2
    var[:pad, :] = 0
    var[-pad:, :] = 0
    var[:, :pad] = 0
    var[:, -pad:] = 0
    return var


mat = np.array([[1,2,3,4,5],[5,6,2,4,9],[12,25,3,11,5],[1,7,31,12,5],[4,2,6,4,8]])
var1 = local_variance(img=mat)
var2 = local_variance_cv(mat,3)
print(var1)
print(var2)


def robust_laplacian_edge_detector(img,log_img,th):
    img = img.astype(np.float32)  
    P, Q = img.shape
    zero_crossed_img = np.zeros_like(img, dtype=np.float32)
    edges = np.zeros_like(img, dtype=np.float32)
    var_img = local_variance_cv(img,3)

    for i in range(1, P-1):# 1 theke start and p-2 esesh tai row and column skip kora hoyeche karon tar neighbor nai
        for j in range(1, Q-1):# 1 theke start and q-2 esesh tai row and column skip kora hoyeche karon tar neighbor nai
            # Check zero-crossing in vertical or horizontal neighbors
            if (log_img[i+1, j] * log_img[i-1, j] < 0) or (log_img[i, j+1] * log_img[i, j-1] < 0):
                zero_crossed_img[i, j] = log_img[i,j]
                if var_img[i, j] > th:
                    edges[i, j] = 255
                else:
                    edges[i, j] = 0
            else:
                zero_crossed_img[i, j] = 0

    return (zero_crossed_img,edges)



zero_crossed_img,edges = robust_laplacian_edge_detector(img,conv_img,150)
norm_zero_crossed_img = cv2.normalize(zero_crossed_img,None,0,255,cv2.NORM_MINMAX).astype(np.int8)


plt.figure(figsize=(10, 4))
plt.subplot(1,2,1)
plt.imshow(norm_zero_crossed_img,cmap="gray")
plt.title("Fig 7: zero cross image")
plt.subplot(1,2,2)
plt.imshow(edges,cmap="gray")
plt.title("Fig 8: edges using robust-laplacian based edge detector")
plt.show()


