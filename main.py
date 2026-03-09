import cv2
from detector import IntruderDetector
from camera import Camera

cam = Camera(0)
detector = IntruderDetector()

while True:
    frame = cam.get_frame()
    if frame is None:
        break

    frame, intruder = detector.detect(frame)

    if intruder:
        cv2.putText(frame, "INTRUDER DETECTED",
                    (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0,0,255), 3)

    cv2.imshow("Aerial Watch - CLI", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()