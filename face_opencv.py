import cv2

class OpenCVFaceAuth:
    def __init__(self):
        # Load trained LBPH model
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer.read("face_model.yml")

        # Load label mapping
        self.labels = {}
        with open("labels.txt", "r") as f:
            for line in f:
                k, v = line.strip().split(":")
                self.labels[int(k)] = v

        # Haar cascade for face detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def recognize(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 🔧 Improved parameters for distant / small faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,      # More sensitive
            minNeighbors=4,       # Reduce false negatives
            minSize=(60, 60)      # Detect smaller faces
        )

        results = []

        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]

            # Safety check
            if roi.size == 0:
                continue

            label, confidence = self.recognizer.predict(roi)

            # 🔐 Confidence logic
            if confidence < 70:
                name = self.labels.get(label, "Unknown")
            else:
                name = "Unknown"

            results.append((x, y, w, h, name))

        return results