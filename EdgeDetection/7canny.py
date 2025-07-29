# 18.07.25--Abdussamet Türkoğlu--Canny edge detection with a static image
import cv2 as cv
img=cv.imread("C:/Users/Asus/Projects/OpenCV/PV/face.jpg")
img=cv.cvtColor(img, cv.COLOR_BGR2GRAY)
blurred=cv.GaussianBlur(img,(5,5),1.4)

# threshold1 and threshold2 are the lower and upper thresholds for Canny edge detection
edges=cv.Canny(blurred,threshold1=50,threshold2=100)

cv.imshow("Canny Edges", edges)
cv.waitKey(0)
cv.destroyAllWindows()