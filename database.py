import sqlite3
import os
import pickle
import cv2
import numpy as np


class FaceDatabase:
    def __init__(self, db_path="face_db.sqlite", faces_dir="faces"):
        self.db_path = db_path
        self.faces_dir = faces_dir
        os.makedirs(self.faces_dir, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS persons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    label_id INTEGER NOT NULL UNIQUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS face_images (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    filepath TEXT NOT NULL,
                    FOREIGN KEY (person_id) REFERENCES persons(id)
                )
            """)
            conn.commit()

    def add_person(self, name: str) -> int:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("SELECT MAX(label_id) FROM persons")
            row = cur.fetchone()
            next_label = 1 if row[0] is None else row[0] + 1
            cur.execute("INSERT INTO persons (name, label_id) VALUES (?, ?)", (name, next_label))
            return cur.lastrowid

    def get_person_by_name(self, name: str):
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("SELECT id, name, label_id FROM persons WHERE name=?", (name,))
            return cur.fetchone()

    def get_person_by_label(self, label_id: int):
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("SELECT id, name FROM persons WHERE label_id=?", (label_id,))
            return cur.fetchone()

    def get_all_persons(self):
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("SELECT id, name, label_id FROM persons ORDER BY id")
            return cur.fetchall()

    def save_face_image(self, person_id: int, face_img: np.ndarray) -> str:
        person_dir = os.path.join(self.faces_dir, str(person_id))
        os.makedirs(person_dir, exist_ok=True)
        count = len(os.listdir(person_dir))
        filepath = os.path.join(person_dir, f"{count + 1}.jpg")
        cv2.imwrite(filepath, face_img)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("INSERT INTO face_images (person_id, filepath) VALUES (?, ?)",
                         (person_id, filepath))
        return filepath

    def get_all_training_data(self):

        faces = []
        labels = []
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("""
                SELECT p.label_id, fi.filepath
                FROM face_images fi
                JOIN persons p ON fi.person_id = p.id
            """)
            for label_id, filepath in cur.fetchall():
                if os.path.exists(filepath):
                    img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        faces.append(img)
                        labels.append(label_id)
        return faces, labels

    def person_exists(self, name: str) -> bool:
        return self.get_person_by_name(name) is not None
