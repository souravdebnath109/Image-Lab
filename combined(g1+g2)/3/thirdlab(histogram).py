import cv2
import numpy as np
import matplotlib.pyplot as plt

def equalize_histogram_manual(channel_data):
    height, width = channel_data.shape
    levels = 256

    hist_values = cv2.calcHist([channel_data],[0],None,[levels],[0,levels]).flatten()
    total_pixels = height * width#(m*n)

    pdf_values = hist_values / total_pixels
    cdf_values = np.cumsum(pdf_values)
    mapping = np.round((levels - 1) * cdf_values).astype(np.uint8)   

    equalized_channel = np.zeros_like(channel_data)   
    for i in range(height):
        for j in range(width):
            old_pixel = channel_data[i, j]
            equalized_channel[i, j] = mapping[old_pixel]

    eq_hist_values = cv2.calcHist([equalized_channel],[0],None,[levels],[0,levels]).flatten()
    eq_pdf_values = eq_hist_values / total_pixels
    eq_cdf_values = np.cumsum(eq_pdf_values) # original er jaygay equalized t anilam 
 
    return equalized_channel, hist_values, pdf_values, cdf_values, mapping, eq_hist_values, eq_pdf_values, eq_cdf_values

img = cv2.imread(r"C:\Users\HP\OneDrive\Desktop\4-1\2k20\Lab\CSE 4128 - Image\combined(g1+g2)\3\color_img.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


red, green, blue = cv2.split(img)
red_eq, red_hist, red_pdf, red_cdf, red_map, red_eq_hist, red_eq_pdf, red_eq_cdf = equalize_histogram_manual(red)
green_eq, green_hist, green_pdf, green_cdf, green_map, green_eq_hist, green_eq_pdf, green_eq_cdf = equalize_histogram_manual(green)
blue_eq, blue_hist, blue_pdf, blue_cdf, blue_map, blue_eq_hist, blue_eq_pdf, blue_eq_cdf = equalize_histogram_manual(blue)
rgb_eq_img = cv2.merge((red_eq, green_eq, blue_eq))

hsv_img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
h_channel, s_channel, v_channel = cv2.split(hsv_img)
v_eq, v_hist, v_pdf, v_cdf, v_map, v_eq_hist, v_eq_pdf, v_eq_cdf = equalize_histogram_manual(v_channel)
hsv_eq_img = cv2.merge((h_channel, s_channel, v_eq))
hsv_eq_rgb = cv2.cvtColor(hsv_eq_img, cv2.COLOR_HSV2RGB)



plt.figure(figsize=(20,12))

plt.subplot(3,4,1)
plt.bar(range(256), red_hist, color='red', alpha=.5)
plt.bar(range(256), green_hist, color='green', alpha=.5)
plt.bar(range(256), blue_hist, color='orange', alpha=.5)
plt.bar(range(256), v_hist, color='pink', alpha=.3)
plt.title("Original Histogram")

plt.subplot(3,4,2)
plt.bar(range(256), red_eq_hist, color='red', alpha=.5)
plt.bar(range(256), green_eq_hist, color='green', alpha=.5)
plt.bar(range(256), blue_eq_hist, color='orange', alpha=.5)
plt.title("Equalized RGB Histogram")

plt.subplot(3,4,3)
plt.bar(range(256), v_eq_hist, color='pink', alpha=.7)
plt.title("Equalized HSV-V Histogram")

plt.subplot(3,4,4)
plt.plot(red_pdf, color='red')
plt.plot(green_pdf, color='green')
plt.plot(blue_pdf, color='orange')
plt.plot(v_pdf, color='pink')
plt.title("Original PDF")

plt.subplot(3,4,5)
plt.plot(red_eq_pdf, color='red')
plt.plot(green_eq_pdf, color='green')
plt.plot(blue_eq_pdf, color='orange')
plt.title("Equalized RGB PDF")

plt.subplot(3,4,6)
plt.plot(v_eq_pdf, color='pink')
plt.title("Equalized HSV-V PDF")

plt.subplot(3,4,7)
plt.plot(red_cdf, color='red')
plt.plot(green_cdf, color='green')
plt.plot(blue_cdf, color='orange')
plt.plot(v_cdf, color='pink')
plt.title("Original CDF")

plt.subplot(3,4,8)
plt.plot(red_eq_cdf, color='red')
plt.plot(green_eq_cdf, color='green')
plt.plot(blue_eq_cdf, color='orange')
plt.title("Equalized RGB CDF")

plt.subplot(3,4,9)
plt.plot(v_eq_cdf, color='pink')
plt.title("Equalized HSV-V CDF")






plt.tight_layout()
plt.show()






# Visualization using Matplotlib instead of OpenCV windows
plt.figure(figsize=(15,5))
plt.subplot(1,3,1)
plt.imshow(img)
plt.title("Original RGB")

plt.subplot(1,3,2)
plt.imshow(rgb_eq_img)
plt.title("Equalized RGB")

plt.subplot(1,3,3)
plt.imshow(hsv_eq_rgb)
plt.title("Equalized HSV (V)")

plt.show()






# ===========================================================
# ========== GRAYSCALE VIEW OF EACH CHANNEL (Before & After) ==========
# ===========================================================

plt.figure(figsize=(12, 8))

# --- Original Channels in Grayscale ---
plt.subplot(2, 3, 1)
plt.imshow(red, cmap='gray')
plt.title("Original Red Channel")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(green, cmap='gray')
plt.title("Original Green Channel")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(blue, cmap='gray')
plt.title("Original Blue Channel")
plt.axis("off")

# --- Equalized Channels in Grayscale ---
plt.subplot(2, 3, 4)
plt.imshow(red_eq, cmap='gray')
plt.title("Equalized Red Channel")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(green_eq, cmap='gray')
plt.title("Equalized Green Channel")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(blue_eq, cmap='gray')
plt.title("Equalized Blue Channel")
plt.axis("off")

plt.tight_layout()
plt.show()





# ===========================================================
# ========== HSV CHANNELS (Before & After Equalization) ==========
# ===========================================================

plt.figure(figsize=(12, 8))

# --- HUE CHANNEL ---
plt.subplot(2, 2, 1)
# Display hue in a warm/orange colormap
plt.imshow(h_channel, cmap='hsv')
plt.title("Hue Channel (HSV)")
plt.axis("off")

# --- SATURATION CHANNEL ---
plt.subplot(2, 2, 2)
plt.imshow(s_channel, cmap='gray')
plt.title("Saturation Channel (HSV)")
plt.axis("off")

# --- VALUE CHANNEL BEFORE EQUALIZATION ---
plt.subplot(2, 2, 3)
plt.imshow(v_channel, cmap='gray')
plt.title("Value Channel (Before Equalization)")
plt.axis("off")

# --- VALUE CHANNEL AFTER EQUALIZATION ---
plt.subplot(2, 2, 4)
plt.imshow(v_eq, cmap='gray')
plt.title("Value Channel (After Equalization)")
plt.axis("off")

plt.tight_layout()
plt.show()

