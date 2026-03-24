"""
Algorithm 1: Face Detection
Uses OpenCV Haar Cascade to detect whether a face is present or not.
No dataset required — uses pretrained XML cascade weights.
"""
import cv2
import numpy as np
import os

class FaceDetector:
    def __init__(self):
        # OpenCV built-in Haar Cascade — no download needed
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError("Failed to load Haar Cascade XML. Check OpenCV installation.")

    def detect(self, frame):
        """
        Detect faces in a frame.

        Args:
            frame: BGR image (numpy array)

        Returns:
            face_present (bool): True if at least 1 face found
            face_count   (int):  number of faces detected
            annotated    (ndarray): frame with drawn rectangles
        """
        gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray   = cv2.equalizeHist(gray)
        faces  = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        face_count   = len(faces)
        face_present = face_count > 0

        # Draw bounding boxes
        for (x, y, w, h) in faces:
            color = (0, 255, 0) if face_count == 1 else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            label = f'Face {face_count}'
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if not face_present:
            cv2.putText(frame, 'NO FACE DETECTED', (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        return face_present, face_count, frame

    def get_face_roi(self, frame):
        """Returns the largest face ROI or None."""
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(faces) == 0:
            return None, None
        # Largest face
        x, y, w, h = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
        return frame[y:y+h, x:x+w], (x, y, w, h)
