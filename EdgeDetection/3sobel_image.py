#18.07.25--Abdussamet Türkoğlu--Sobel edge detection with a static image
import cv2 as cv
img=cv.imread("C:/Users/Asus/Projects/OpenCV/PV/large_home.jpg")
gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)

# Sobel detects edges
sobel_x = cv.Sobel(gray, cv.CV_64F, 1, 0, ksize=3)
sobel_y = cv.Sobel(gray, cv.CV_64F, 0, 1, ksize=3)

# Combine the gradients
magnitude = cv.magnitude(sobel_x, sobel_y)

# Convert to a displayable format
combined = cv.convertScaleAbs(magnitude)

cv.imshow("Combined", combined)
cv.waitKey(0)
cv.destroyAllWindows()
