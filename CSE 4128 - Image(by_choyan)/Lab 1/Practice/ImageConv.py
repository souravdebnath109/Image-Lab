import numpy as np
import matplotlib.pyplot as plt
import cv2


def pad_matrix(matrix, pad_value, kernel_shape):
    """Symmetric Padding."""
    rows = len(matrix)
    cols = len(matrix[0])

    # Create new matrix filled with pad_value
    new_rows = rows + (kernel_shape[0]-1)*2
    new_cols = cols + (kernel_shape[1]-1)*2
    padded = [[pad_value for _ in range(new_cols)] for _ in range(new_rows)]

    # Copy original matrix into the center
    for i in range(rows):
        for j in range(cols):
            padded[i + kernel_shape[0]-1][j + kernel_shape[1]-1] = matrix[i][j]

    return padded


def pad_image_asymmetric(matrix, pad_value, kernel_shape, kernel_center):
    rows = len(matrix)
    cols = len(matrix[0])
    k_h, k_w = kernel_shape
    c_r, c_c = kernel_center

    # Amount of padding on each side
    # ekhane change hobe (kernel 180 degree flipped kintu.. must change korbi )
    pad_top = c_r
    pad_left = c_c
    pad_bottom = k_h - c_r - 1
    pad_right = k_w - c_c - 1

    # New matrix size
    new_rows = rows + pad_top + pad_bottom
    new_cols = cols + pad_left + pad_right

    # use np.pad
    # pad_img = np.pad(image, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant')
    # print(pad_img)

    # Create padded matrix
    padded = [[pad_value for _ in range(new_cols)] for _ in range(new_rows)]

    # Copy original matrix into padded region
    for i in range(rows):
        for j in range(cols):
            padded[i + pad_top][j + pad_left] = matrix[i][j]

    return padded


def convolve2d_raw(image, kernel, kernel_center):
    k_h, k_w = len(kernel), len(kernel[0])

    padded_image = pad_image_asymmetric(
        image, 0, (k_h, k_w), kernel_center
    )

    rows = len(padded_image)
    cols = len(padded_image[0])

    out_rows = rows - (k_h - 1)
    out_cols = cols - (k_w - 1)

    output = [[0 for _ in range(out_cols)] for _ in range(out_rows)]

    for i in range(out_rows):
        for j in range(out_cols):
            acc = 0
            for m in range(k_h):
                for n in range(k_w):
                    img_r = i + m
                    img_c = j + n
                    # Flip indexing for convolution
                    acc += padded_image[img_r][img_c] * \
                        kernel[k_h - 1 - m][k_w - 1 - n]
            output[i][j] = acc

    return output


def convolve2d_numpy(image, kernel, kernel_center):
    kernel = np.array(kernel)
    padded_image = np.array(pad_image_asymmetric(
        image, 0, kernel.shape, kernel_center))

    k_h, k_w = kernel.shape
    rows, cols = padded_image.shape

    out_rows = rows - (k_h - 1)
    out_cols = cols - (k_w - 1)

    output = np.zeros((out_rows, out_cols), dtype=np.float32)

    for i in range(out_rows):
        for j in range(out_cols):
            # Extract the current region of interest
            region = padded_image[i:i+k_h, j:j+k_w]
            # Perform element-wise multiplication with flipped kernel and sum
            output[i, j] = np.sum(region * kernel[::-1, ::-1])

    return output


def convolve2d_numpy_predefined_pad(image, kernel, kernel_center):
    kernel = np.array(kernel)

    rows = len(image)
    cols = len(image[0])
    k_h, k_w = kernel.shape
    c_r, c_c = kernel_center

    pad_top = c_r
    pad_left = c_c
    pad_bottom = k_h - c_r - 1
    pad_right = k_w - c_c - 1

    padded_image = np.pad(image, ((pad_top, pad_bottom),
                          (pad_left, pad_right)), mode='constant')

    rows, cols = padded_image.shape

    out_rows = rows - (k_h - 1)
    out_cols = cols - (k_w - 1)

    output = np.zeros((out_rows, out_cols), dtype=np.float32)

    for i in range(out_rows):
        for j in range(out_cols):
            # Extract the current region of interest
            region = padded_image[i:i+k_h, j:j+k_w]
            # Perform element-wise multiplication with flipped kernel and sum
            output[i, j] = np.sum(region * kernel[::-1, ::-1])

    return output


# --- Example run ---

image = cv2.imread('./Lena.jpg', cv2.IMREAD_GRAYSCALE)


# image = cv2.resize(image, (10, 10))

kernel = 1/49 * np.array([
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1]
], dtype=float)


plt.figure(figsize=(8, 4))
plt.imshow(image, cmap='gray')
plt.title("Original Image")
plt.show()

padded_image = np.array(pad_image_asymmetric(
    image, 0, kernel.shape, (3, 3)))

plt.figure(figsize=(8, 4))
plt.imshow(padded_image, cmap='gray')
plt.title("Padded Image")
plt.show()


conv_image = convolve2d_numpy(image, kernel, (3, 3))
conv_image = np.array(conv_image, dtype=np.float32)


cv2.normalize(conv_image, conv_image, 0, 255, cv2.NORM_MINMAX)

conv_image = np.round(conv_image).astype(np.uint8)

plt.imshow(conv_image, cmap='gray')
plt.title("Filtered Image")
plt.show()


#Predefined pad used
conv_image = convolve2d_numpy_predefined_pad(image, kernel, (3, 3))
conv_image = np.array(conv_image, dtype=np.float32)


cv2.normalize(conv_image, conv_image, 0, 255, cv2.NORM_MINMAX)

conv_image = np.round(conv_image).astype(np.uint8)

plt.imshow(conv_image, cmap='gray')
plt.title("Filtered Image")
plt.show()
