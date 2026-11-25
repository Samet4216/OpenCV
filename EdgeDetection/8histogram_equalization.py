# 18.07.25--Abdussamet Türkoğlu--Histogram equalization for edge detection
import cv2 as cv
import matplotlib.pyplot as plt
img=cv.imread("C:/Users/Asus/Projects/OpenCV/PV/nehir.jpg")
gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
gray2=gray.copy()
img2=img.copy()
# Resizing the images for consistency
gray=cv.resize(gray, (400, 400))
gray2=cv.resize(gray2, (400, 400))
img2=cv.resize(img2, (400, 400))

# Histogram equalization for grayscale image
gray=cv.equalizeHist(gray)

# Clahe(Contrast Limited Adaptive Histogram Equalization) for better contrast
clahe=cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
gray2=clahe.apply(gray2)

# Convert to YUV color space for colorful image
img2[:, :, 0] = cv.equalizeHist(img2[:, :, 0])  # (height,width,color channel)0=brightness 1=blue-yellow 2=red-green
result = cv.cvtColor(img2, cv.COLOR_YUV2BGR)

# Calculate histograms for the images
hist_gray=cv.calcHist([gray], [0], None, [256], [0, 256])
hist_gray2=cv.calcHist([gray2], [0], None, [256], [0, 256])
hist_img2=cv.calcHist([img2], [0], None, [256], [0, 256])

# determines differences with the table
plt.plot(hist_gray, label='GRAY')
plt.plot(hist_gray2, label='CLAHE')
plt.plot(hist_img2, label='COLORFUL')
# adds a description box.
plt.legend()

plt.title('Histogram Distribution')
plt.show()

cv.imshow("GRAY", gray)
cv.imshow("CLAHE", gray2)
cv.imshow("COLORFUL", result)
cv.waitKey(0)
cv.destroyAllWindows() 
