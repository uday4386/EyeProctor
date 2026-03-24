"""
Algorithm 6: Mouth Movement / Speaking Detection
Uses dlib 68 facial landmarks to compute Mouth Aspect Ratio (MAR).
If dlib unavailable, falls back to OpenCV Haar mouth cascade.
MAR > threshold indicates open/moving mouth (possible speaking).
"""
import cv2
import numpy as np
import os
from config import MAR_THRESHOLD

DLIB_AVAILABLE = False

class MouthMovementDetector:
    def __init__(self):
        self.face_cascade  = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.mouth_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_smile.xml'
        )

        self.use_dlib     = False
        self.prev_mar     = 0.0
        self.mar_history  = []  # rolling window for smoothing

        if DLIB_AVAILABLE:
            self.detector  = dlib.get_frontal_face_detector()
            model_path     = 'models/shape_predictor_68_face_landmarks.dat'
            if os.path.exists(model_path):
                self.predictor = dlib.shape_predictor(model_path)
                self.use_dlib  = True
            else:
                print("[MouthDetector] dlib model not found — using OpenCV smile cascade.")

    # ── MAR Calculation ───────────────────────────────────────────────────────
    def _mouth_aspect_ratio(self, landmarks):
        """
        MAR = (||p51-p59|| + ||p52-p58|| + ||p53-p57||) / (2 * ||p48-p54||)
        Mouth landmarks: 48-67
        """
        def pt(i):
            return np.array([landmarks.part(i).x, landmarks.part(i).y], dtype=np.float64)

        A = np.linalg.norm(pt(51) - pt(59))
        B = np.linalg.norm(pt(52) - pt(58))
        C = np.linalg.norm(pt(53) - pt(57))
        D = np.linalg.norm(pt(48) - pt(54))
        mar = (A + B + C) / (2.0 * D + 1e-6)
        return mar

    def _detect_dlib(self, frame):
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray)
        if not faces:
            return False, 0.0, frame

        face      = faces[0]
        landmarks = self.predictor(gray, face)
        mar       = self._mouth_aspect_ratio(landmarks)

        # Smooth over last 5 frames
        self.mar_history.append(mar)
        if len(self.mar_history) > 5:
            self.mar_history.pop(0)
        avg_mar = np.mean(self.mar_history)

        moving = avg_mar > MAR_THRESHOLD

        # Draw mouth region
        mouth_pts = np.array(
            [(landmarks.part(i).x, landmarks.part(i).y) for i in range(48, 68)],
            dtype=np.int32
        )
        cv2.polylines(frame, [mouth_pts], True,
                      (0, 0, 255) if moving else (0, 255, 0), 2)
        cv2.putText(frame, f'MAR: {avg_mar:.2f} | {"SPEAKING" if moving else "SILENT"}',
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 255) if moving else (0, 255, 0), 2)
        return moving, avg_mar, frame

    def _detect_opencv(self, frame):
        """Fallback: use smile/mouth Haar cascade."""
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

        if len(faces) == 0:
            return False, 0.0, frame

        x, y, w, h = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
        # Only look in lower half of face for mouth
        lower_y    = y + h//2
        roi_gray   = gray[lower_y:y+h, x:x+w]
        roi_color  = frame[lower_y:y+h, x:x+w]

        mouths = self.mouth_cascade.detectMultiScale(
            roi_gray, scaleFactor=1.7, minNeighbors=22, minSize=(25, 15)
        )

        mouth_open = len(mouths) > 0
        mar_approx = 0.7 if mouth_open else 0.2

        for (mx, my, mw, mh) in mouths:
            cv2.rectangle(roi_color, (mx, my), (mx+mw, my+mh), (0, 0, 255), 2)

        cv2.putText(frame, f'Mouth: {"OPEN/SPEAKING" if mouth_open else "CLOSED"}',
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 255) if mouth_open else (0, 255, 0), 2)
        return mouth_open, mar_approx, frame

    def detect(self, frame):
        """
        Detect mouth movement / speaking.

        Returns:
            mouth_moving (bool):   True if speaking detected
            mar_score    (float):  Mouth Aspect Ratio value
            annotated    (ndarray): frame with annotations
        """
        if self.use_dlib:
            return self._detect_dlib(frame)
        return self._detect_opencv(frame)
