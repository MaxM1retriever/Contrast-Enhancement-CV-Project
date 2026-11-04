import cv2

#load an image
img = cv2.imread("dataset/dark01.jpg")

#convert from BGR to LAB color space
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
l, a, b = cv2.split(lab)

#method 1: Global Histogram Equalization
he_l = cv2.equalizeHist(l)

#method 2: CLAHE
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)
clahe_l = clahe.apply(l)

#reconstruct the color images
he = cv2.cvtColor(
    cv2.merge((he_l, a, b)),
    cv2.COLOR_LAB2BGR
)

clahe_img = cv2.cvtColor(
    cv2.merge((clahe_l, a, b)),
    cv2.COLOR_LAB2BGR
)

#save both results
cv2.imwrite("he_result.png", he)
cv2.imwrite("clahe_result.png", clahe_img)