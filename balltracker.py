import cv2
import numpy as np

# Start webcam
cap = cv2.VideoCapture(1)

frame_width = int(cap.get(3))

# Create a window for trackbars
cv2.namedWindow("Trackbars")

# Create HSV trackbars
cv2.createTrackbar("LH", "Trackbars", 0, 180, lambda x: None)
cv2.createTrackbar("LS", "Trackbars", 0, 255, lambda x: None)
cv2.createTrackbar("LV", "Trackbars", 0, 255, lambda x: None)

cv2.createTrackbar("UH", "Trackbars", 180, 180, lambda x: None)
cv2.createTrackbar("US", "Trackbars", 255, 255, lambda x: None)
cv2.createTrackbar("UV", "Trackbars", 255, 255, lambda x: None)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Blur
    blurred = cv2.GaussianBlur(frame, (11, 11), 0)

    # Convert to HSV
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # 🎯 Get HSV values from sliders
    lh = cv2.getTrackbarPos("LH", "Trackbars")
    ls = cv2.getTrackbarPos("LS", "Trackbars")
    lv = cv2.getTrackbarPos("LV", "Trackbars")

    uh = cv2.getTrackbarPos("UH", "Trackbars")
    us = cv2.getTrackbarPos("US", "Trackbars")
    uv = cv2.getTrackbarPos("UV", "Trackbars")

    lower = np.array([lh, ls, lv])
    upper = np.array([uh, us, uv])

    # Mask
    mask = cv2.inRange(hsv, lower, upper)

    # Noise removal
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    direction = "NO OBJECT"

    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)

        if area > 500:
            x, y, w, h = cv2.boundingRect(c)
            cx = x + w // 2
            cy = y + h // 2

            # Draw
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.circle(frame, (cx, cy), 5, (0,0,255), -1)

            # Movement logic
            if cx < frame_width / 3:
                direction = "LEFT"
            elif cx > 2 * frame_width / 3:
                direction = "RIGHT"
            else:
                direction = "FORWARD"

            if area > 12000:
                direction = "STOP"

            print(direction)

    # Display
    cv2.putText(frame, direction, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow("Frame", frame)
    cv2.imshow("Mask", mask)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
