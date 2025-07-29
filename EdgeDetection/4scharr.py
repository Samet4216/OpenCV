#18.07.25--Abdussamet Türkoğlu--Scharr edge detection with a static image
import cv2 as cv
img=cv.imread("C:/Users/Asus/Projects/OpenCV/PV/nehir.jpg")
gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
gray=cv.resize(gray, (400, 400))
gray2=gray.copy()
gray2=cv.resize(gray2, (400, 400))

# Scharr detects edges(float64)
scharr_x = cv.Scharr(gray, cv.CV_64F, 1, 0)
scharr_y = cv.Scharr(gray, cv.CV_64F, 0, 1)

# Combine the gradients.(float64)
magnitude = cv.magnitude(scharr_x, scharr_y)

# Convert to a displayable format.(uint8)
combined = cv.convertScaleAbs(magnitude)

#Sobel detects edges.(float64)
sobel_x = cv.Sobel(gray2, cv.CV_64F, 1, 0, ksize=3)
sobel_y = cv.Sobel(gray2, cv.CV_64F, 0, 1, ksize=3)

# Combine the gradients.(float64)
magnitude2 = cv.magnitude(sobel_x, sobel_y)

# Convert to a displayable format.(uint8)
combined2 = cv.convertScaleAbs(magnitude2)


cv.imshow("scharr", combined)
cv.imshow("sobel", combined2)
cv.waitKey(0)
cv.destroyAllWindows()
