# 18.07.25--Abdussamet Türkoğlu--Sobel edge detection with color in a webcam feed
import cv2 as cv
capture = cv.VideoCapture(0)

while True:
    ret, frame = capture.read()
    if not ret:
        break
    guassian = cv.GaussianBlur(frame, (5, 5), 0)
    # Sobel detects edges
    sobel_x = cv.Sobel(guassian, cv.CV_64F, 1, 0, ksize=3)
    sobel_y = cv.Sobel(guassian, cv.CV_64F, 0, 1, ksize=3)

    # Combine the gradients
    magnitude = cv.magnitude(sobel_x, sobel_y)

    # Convert to a displayable format
    combined = cv.convertScaleAbs(magnitude)

    cv.imshow("Combined", combined)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv.destroyAllWindows()
