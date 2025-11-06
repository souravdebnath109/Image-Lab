

import cv2
import numpy as np
from math import pi, sqrt
#from tabulate import tabulate




def calculate_eccentricity(image):
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return 0.0
        

    cnt = max(contours, key=cv2.contourArea) 
    
    if len(cnt) < 5:
        return 0.0  

    ellipse = cv2.fitEllipse(cnt)
    (center, axes, orientation) = ellipse
    major_axis = max(axes)
    minor_axis = min(axes)

    if major_axis == 0:
        return 0.0

    eccentricity = sqrt(1 - (minor_axis / major_axis) ** 2)
    return eccentricity

def descriptor(image):
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(image, kernel, iterations=1)
    border = cv2.subtract(image, eroded)

    area = np.count_nonzero(image)
    perimeter = np.count_nonzero(border)


    if area == 0 or perimeter == 0:
        # vag  zero hole 
        return (0.0, 0.0, 0.0)

    compactness = (perimeter**2 / area)
    form_factor = (4 * pi * area / (perimeter**2))
    eccentricity = calculate_eccentricity(image)

    return (compactness, form_factor, eccentricity)


#ai porjonto knowledgebase then target er sathe compare korbo by kl divergence 


def kl_divergence(p, q):
    epsilon = 1e-10 
    p = np.array(p, dtype=np.float64) + epsilon
    q = np.array(q, dtype=np.float64) + epsilon
    
  
    p /= p.sum()
    q /= q.sum()
    
    
    return np.sum(p * np.log(p / q))











files = ['train1.jpg','train2.jpg', 'train3.png','t1.jpg','objts1.jpg','circle.png']
calculated_factors = []

for i in range(len(files)):
    img = cv2.imread(files[i], 0)
 
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    factor = descriptor(binary)
    calculated_factors.append(factor)

print("Shape Descriptors (Compactness, Form Factor, Eccentricity)")
for i in range(len(files)):
    print(f"{files[i]}: {calculated_factors[i]}")

print("\nKL Divergence Matrix")
train = calculated_factors[:3]
test = calculated_factors[3:]

for i in range(len(test)):
    row = []
    for j in range(len(train)):
        d = kl_divergence(test[i], train[j])# train q and  test q 
        row.append(round(d, 6))
    print(f"{files[i+3]} -> {row}")
    
    
    
#for i in range (len(test)):
#   for j in range (len(train)):
 #       print(row)
  #      if(column)
    
#row_headers=[f"{test[i+1]}"for i in range(test)] 
#col_headers=[f"{gt[i+1]}"for  i in range (train) ]
#distance_matrix=np.array(distance_matrx)
#print(tabulate(distances_matrix[0:test,0:train], headers=col_headers, showindex=row_headers, tablefmt='grid'))

        



    
    
    

