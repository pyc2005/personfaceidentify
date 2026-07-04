from ultralytics import YOLO
import numpy as np


class FaceDetector:
    def __init__(self, model_path="yolov8n-face.pt"):
        self.model = YOLO(model_path)

    def detect_faces(self, image: np.ndarray):

        results = self.model(image, verbose=False)
        faces = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes.xyxy.cpu().numpy().astype(int):
                x1, y1, x2, y2 = box
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
                faces.append((x1, y1, x2, y2))
        return faces

    def detect_largest_face(self, image: np.ndarray):

        faces = self.detect_faces(image)
        if not faces:
            return None
        return max(faces, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
