#18.07.25--Abdussamet Türkoğlu--Laplacian and Scharr edge detection with a static image
import cv2 as cv
img=cv.imread("C:/Users/Asus/Projects/OpenCV/PV/nehir.jpg")
img=cv.resize(img, (400, 400))
img2=img.copy()
img2=cv.cvtColor(img2,cv.COLOR_BGR2GRAY)
img2=cv.resize(img2, (400, 400))

laplacian = cv.Laplacian(img, cv.CV_64F, ksize=3)
# Convert to a displayable format(uint8)
laplacian_abs = cv.convertScaleAbs(laplacian)  

# Scharr detects edges.(float64)
scharr_x = cv.Scharr(img2, cv.CV_64F, 1, 0)
scharr_y = cv.Scharr(img2, cv.CV_64F, 0, 1)

# Combine the gradients.(float64)
magnitude = cv.magnitude(scharr_x, scharr_y)

# Convert to a displayable format.(uint8)
combined = cv.convertScaleAbs(magnitude)

cv.imshow("Laplacian", laplacian_abs)
cv.imshow("Scharr", combined)
cv.waitKey(0)
cv.destroyAllWindows()
