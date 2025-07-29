# 18.07.25--Abdussamet Türkoğlu--Laplacian edge detection with a camera feed
import cv2 as cv
capture=cv.VideoCapture(0)

while True:
    ret,frame=capture.read()
    if not ret:
        break
    laplacian=cv.Laplacian(frame,cv.CV_64F,ksize=3)
    # Convert to a displayable format (uint8)
    laplacian_abs=cv.convertScaleAbs(laplacian)
    cv.imshow("Laplacian", laplacian_abs)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break
capture.release()
cv.destroyAllWindows()