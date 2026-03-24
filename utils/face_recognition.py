"""
Algorithm 2: Face Recognition
Uses OpenCV LBPH (Local Binary Patterns Histogram) + Joblib storage.
Trained using LFW dataset (Notebook 01_LFW_Face_Recognition.ipynb).
Recognises whether the exam-taker is the same registered student.
"""
import cv2
import numpy as np
import os
import joblib
import pickle
from config import FACE_ENCODINGS_PATH, FACE_CONFIDENCE

class FaceRecognizer:
    def __init__(self):
        self.recognizer  = cv2.face.LBPHFaceRecognizer_create()
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.label_map   = {}   # label_int → student_id
        self.student_map = {}   # student_id → label_int
        self.trained     = False
        self._load_model()

    def _load_model(self):
        """Load saved face encodings and model from disk (joblib)."""
        if os.path.exists(FACE_ENCODINGS_PATH):
            try:
                data = joblib.load(FACE_ENCODINGS_PATH)
                self.label_map   = data.get('label_map', {})
                self.student_map = data.get('student_map', {})
                model_path = FACE_ENCODINGS_PATH.replace('.pkl', '_model.yml')
                if os.path.exists(model_path):
                    self.recognizer.read(model_path)
                    self.trained = True
            except Exception as e:
                print(f"[FaceRecognizer] Load error: {e}")

    def _save_model(self):
        """Persist face encodings and model to disk."""
        os.makedirs(os.path.dirname(FACE_ENCODINGS_PATH), exist_ok=True)
        data = {'label_map': self.label_map, 'student_map': self.student_map}
        joblib.dump(data, FACE_ENCODINGS_PATH)
        model_path = FACE_ENCODINGS_PATH.replace('.pkl', '_model.yml')
        self.recognizer.write(model_path)

    def _preprocess(self, frame):
        """Convert to grayscale and detect face region."""
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(faces) == 0:
            return None
        x, y, w, h = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
        face_roi   = gray[y:y+h, x:x+w]
        return cv2.resize(face_roi, (100, 100))

    def register_student(self, student_id, student_name, frame):
        """Register a new student, save ROI, and retrain model on all students."""
        face = self._preprocess(frame)
        if face is None:
            return False, 'No face detected in the frame.'

        # Save ROI to disk for retraining
        faces_dir = os.path.join(os.path.dirname(FACE_ENCODINGS_PATH), 'registered_faces')
        os.makedirs(faces_dir, exist_ok=True)
        cv2.imwrite(os.path.join(faces_dir, f"{student_id}.png"), face)

        # Reload ALL faces and Retrain
        all_faces = []
        all_labels = []
        self.student_map = {}
        self.label_map = {}

        for i, filename in enumerate(os.listdir(faces_dir)):
            if filename.endswith('.png'):
                sid = filename.replace('.png', '')
                img = cv2.imread(os.path.join(faces_dir, filename), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    # LBPH requires same size
                    img = cv2.resize(img, (100, 100))
                    all_faces.append(img)
                    all_labels.append(i)
                    self.student_map[sid] = i
                    self.label_map[i] = sid

        if not all_faces:
            return False, "Failed to load any face images for training."

        self.recognizer.train(all_faces, np.array(all_labels))
        self.trained = True
        self._save_model()
        return True, f'Face registered for {student_name}.'

    def recognize(self, frame, expected_student_id):
        """
        Recognize the face in the frame.

        Args:
            frame               (ndarray): webcam frame
            expected_student_id (str):     student who should be in frame

        Returns:
            recognized (bool), identity (str), confidence (float)
        """
        if not self.trained:
            # If model not trained yet, skip recognition (pass-through)
            return True, expected_student_id, 100.0

        face = self._preprocess(frame)
        if face is None:
            return False, 'No Face', 0.0

        try:
            label, confidence = self.recognizer.predict(face)
            # LBPH: lower confidence = better match (0 = perfect)
            recognized_id = self.label_map.get(label, 'Unknown')
            # LBPH distance ~70-80 is usually "moderate" match. 
            # We treat < 100 as potential matches.
            similarity = max(0.0, 100.0 - confidence)
            
            # Use FACE_CONFIDENCE from config (e.g. 0.4 meaning 40% similarity)
            is_match = (recognized_id == expected_student_id) and (similarity >= FACE_CONFIDENCE * 100)
            return is_match, recognized_id, similarity
        except Exception as e:
            return False, 'Error', 0.0
