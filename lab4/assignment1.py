

import cv2
import numpy as np
import matplotlib.pyplot as plt



def  equalized(image,hist):
       height, width = image.shape
       total_pixels = height * width
       
       pdf = hist / total_pixels
       
     
       cdf = np.cumsum(pdf)
       tras = (cdf * 255).astype(np.uint8)            #eta keno korlo?
       
           
       return tras    
           
       
def histogram(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h,s,v=cv2.split(hsv)


    v_his = cv2.calcHist([v],[0],None,[256],[0,256])
    
    
    
   
    v_tras=equalized(v,v_his)
    
   
    
    outpu_v = cv2.LUT(v, v_tras)

  
    equalized_img = cv2.merge([h, s, outpu_v])
    
    
    return   equalized_img






i=cv2.imread('color_img.jpg')


out=histogram(i)

plt.figure(figsize=(12,16))


plt.subplot(1,2,1)
plt.imshow(cv2.cvtColor(i, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(cv2.cvtColor(out, cv2.COLOR_HSV2RGB))
plt.title("Equalized Image")
plt.axis("off")