import cv2
import numpy as np
import math
import matplotlib.pyplot as plt


def erode_manual(binary):
    h, w = binary.shape
    out = np.zeros_like(binary)
    for y in range(1, h - 1):
        for x in range(w):
            match = True
            for dy in (-1, 0, 1):
                if binary[y + dy, x] != 1:
                    match = False
                    break
            if match:
                out[y, x] = 1
    return out

def boundary_manual(binary):
    #r,binary_img = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3,1),np.uint8)
    eroded = cv2.erode(binary,kernel,iterations = 1)
    return binary - eroded

def area_manual(binary):
    return int(np.count_nonzero(binary))

def perimeter_manual(boundary):
    return int(np.count_nonzero(boundary))

def max_diameter_bbox(binary_img):
    min_x=min_y=1e9
    max_x=max_y=0
    h,w=binary_img.shape
    for x in range(h):
        for y in range(w):
            if binary_img[x,y] > 0:
                min_x=min(min_x,x)
                min_y=min(min_y,y)
                max_x=max(max_x,x)
                max_y=max(max_y,y)
    return float(max(max_x-min_x, max_y-min_y))

def measure_shape(bin_img):
    bnd     = boundary_manual(bin_img)
    A = area_manual(bin_img)
    P = perimeter_manual(bnd)
    D = max_diameter_bbox(bin_img)
    form_factor = 4 * math.pi * A / (P ** 2)
    roundness   = 4 * A / (math.pi * (D ** 2))
    compactness = (P ** 2) / A
    return {
        "compactness": compactness,
        "form_factor": form_factor,
        "roundness":   roundness
    }

def cosine_similarity(v1, v2):
    dot = 0.0
    for i in range(len(v1)):
        dot += v1[i] * v2[i]

    n1 = 0.0
    for i in range(len(v1)):
        n1 += v1[i] * v1[i]
    n1 = math.sqrt(n1)

    n2 = 0.0
    for i in range(len(v2)):
        n2 += v2[i] * v2[i]
    n2 = math.sqrt(n2)

    if n1 == 0 or n2 == 0:
        return 0.0
    else:
        return dot / (n1 * n2)



train_imgs = [
    cv2.imread('c1.jpg',0),
    cv2.imread('t1.jpg', 0),
    cv2.imread('p1.png',0)
]

test_imgs = [
    cv2.imread('c2.jpg', 0),
    cv2.imread('t2.jpg', 0),
    cv2.imread('p2.png', 0),
    cv2.imread('p3.jpg', 0)
]


train_bin = []
for im in train_imgs:
    _, binary = cv2.threshold(im, 127, 255, cv2.THRESH_BINARY)
    train_bin.append(binary)

test_bin = []
for im in test_imgs:
    _, binary = cv2.threshold(im, 127, 255, cv2.THRESH_BINARY)
    test_bin.append(binary)


train_desc = []
for im in train_bin:
    desc = measure_shape(im)
    train_desc.append(desc)

test_desc = []
for im in test_bin:
    desc = measure_shape(im)
    test_desc.append(desc)


keys = ["compactness", "form_factor", "roundness"]

train_vecs = []
for d in train_desc:
    vec = []
    for k in keys:
        vec.append(d[k])
    train_vecs.append(vec)

test_vecs = []
for d in test_desc:
    vec = []
    for k in keys:
        vec.append(d[k])
    test_vecs.append(vec)


sim_matrix = []
for tvec in test_vecs:
    row = []
    for trvec in train_vecs:
        sim = cosine_similarity(tvec, trvec)
        row.append(sim)
    sim_matrix.append(row)



rows = 5
cols = 4
plt.figure(figsize=(15, 10))


for j, img in enumerate(train_imgs):
    plt.subplot(rows, cols, j + 2)
    plt.imshow(img, cmap='gray')
    plt.title(f'Train {j+1}')
    plt.axis('off')


for i, img in enumerate(test_imgs):
    plt.subplot(rows, cols, (i+1)*cols + 1)
    plt.imshow(img, cmap='gray')
    plt.title(f'Test {i+1}')
    plt.axis('off')
    for j in range(len(train_imgs)):
        plt.subplot(rows, cols, (i+1)*cols + j + 2)
        plt.text(0.5, 0.5, f'{sim_matrix[i][j]:.5f}')
        plt.axis('off')

plt.suptitle('Cosine Similarity Matrix', fontsize=16)
plt.tight_layout()
plt.show()
