import cv2

class Camera:
    def __init__(self, source=0):
        self.cap = cv2.VideoCapture(source)

    def get_frame(self):
        success, frame = self.cap.read()
        return frame if success else None