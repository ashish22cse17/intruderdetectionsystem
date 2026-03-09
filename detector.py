from ultralytics import YOLO
import cv2
import time
import os
from face_opencv import OpenCVFaceAuth


class IntruderDetector:
    def __init__(self):
        self.model = YOLO("yolov8n.pt")
        self.face_auth = OpenCVFaceAuth()
        self.last_capture_time = 0
        self.cooldown = 5  # seconds

    def detect(self, frame):
        intruder_detected = False

        results = self.model(frame, stream=True)

        for r in results:
            if r.boxes is None:
                continue

            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                if cls == 0 and conf > 0.3:  # PERSON
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    # Face recognition
                    faces = self.face_auth.recognize(frame)

                    person_is_intruder = False

                    # ❌ Person but NO face
                    if len(faces) == 0:
                        person_is_intruder = True

                    for (x, y, w, h, name) in faces:
                        if name == "Unknown":
                            person_is_intruder = True

                        face_color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                        cv2.rectangle(frame, (x, y), (x + w, y + h), face_color, 2)
                        cv2.putText(
                            frame,
                            name,
                            (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            face_color,
                            2
                        )

                    # 🚨 PERSON BOX COLOR
                    if person_is_intruder:
                        box_color = (0, 0, 255)  # RED
                        intruder_detected = True
                        label = "INTRUDER"
                    else:
                        box_color = (0, 255, 0)  # GREEN
                        label = "Authorized"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)
                    cv2.putText(
                        frame,
                        label,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        box_color,
                        2
                    )

        if intruder_detected:
            self.save_snapshot(frame)

        return frame, intruder_detected

    def save_snapshot(self, frame):
        now = time.time()
        if now - self.last_capture_time >= self.cooldown:
            self.last_capture_time = now
            os.makedirs("Intruder_Logs", exist_ok=True)
            filename = time.strftime("Intruder_Logs/intruder_%Y-%m-%d_%H-%M-%S.jpg")
            cv2.imwrite(filename, frame)