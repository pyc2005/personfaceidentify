import cv2
import numpy as np
from database import FaceDatabase


class FaceRecognizer:
    def __init__(self):
        self.database = FaceDatabase()
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=1,
            neighbors=8,
            grid_x=8,
            grid_y=8,
        )
        self._trained = False
        self._load_model()

    def _load_model(self):
        faces, labels = self.database.get_all_training_data()
        if faces and labels:
            self.recognizer.train(faces, np.array(labels))
            self._trained = True

    def add_face(self, name: str, face_img: np.ndarray) -> bool:
        try:
            if not self.database.person_exists(name):
                person_id = self.database.add_person(name)
            else:
                person = self.database.get_person_by_name(name)
                person_id = person[0]

            gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            self.database.save_face_image(person_id, gray)

            self._load_model()
            return True
        except Exception as e:
            print(f"添加人脸失败: {e}")
            return False

    def recognize_face(self, face_img: np.ndarray):

        if not self._trained:
            return "Unknown", 0.0

        try:
            gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            label, confidence = self.recognizer.predict(gray)
            if confidence > 80:  # LBPH confidence threshold (lower is better)
                return "Unknown", confidence

            person = self.database.get_person_by_label(label)
            if person:
                return person[1], confidence
            return "Unknown", confidence
        except Exception as e:
            print(f"识别失败: {e}")
            return "Unknown", 999.0
