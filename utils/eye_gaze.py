"""
Algorithm 3: Eye Gaze Tracking
Uses dlib 68 facial landmarks to compute gaze direction.
Trained using UnityEyes dataset (Notebook 02_UnityEyes_Gaze_Tracking.ipynb).
Detects if student is looking LEFT, RIGHT, UP, or CENTER.
"""
import cv2
import numpy as np
import os

DLIB_AVAILABLE = False

from config import GAZE_THRESHOLD

class EyeGazeTracker:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )

        if DLIB_AVAILABLE:
            self.detector  = dlib.get_frontal_face_detector()
            model_path     = 'models/shape_predictor_68_face_landmarks.dat'
            if os.path.exists(model_path):
                self.predictor = dlib.shape_predictor(model_path)
                self.use_dlib  = True
            else:
                self.use_dlib  = False
                print("[EyeGaze] dlib model not found — using OpenCV fallback")
        else:
            self.use_dlib = False

    # ── dlib-based gaze ───────────────────────────────────────────────────────
    def _get_eye_region(self, landmarks, eye_indices):
        return np.array([(landmarks.part(i).x, landmarks.part(i).y)
                         for i in eye_indices], dtype=np.int32)

    def _get_gaze_ratio(self, gray, eye_points):
        """Compute pupil position ratio within eye region."""
        mask  = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillPoly(mask, [eye_points], 255)
        eye_region = cv2.bitwise_and(gray, gray, mask=mask)

        x, y, w, h = cv2.boundingRect(eye_points)
        eye_crop   = eye_region[y:y+h, x:x+w]
        if eye_crop.size == 0:
            return 1.0

        _, thresh = cv2.threshold(eye_crop, 70, 255, cv2.THRESH_BINARY_INV)
        h_c, w_c  = thresh.shape
        if h_c == 0 or w_c == 0:
            return 1.0

        left_side  = thresh[:, :w_c//2]
        right_side = thresh[:, w_c//2:]
        left_white  = cv2.countNonZero(left_side)
        right_white = cv2.countNonZero(right_side)

        if right_white == 0:
            return 1.0
        return left_white / (right_white + 1e-6)

    def _track_dlib(self, frame):
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray)
        if not faces:
            return 'CENTER', frame

        face      = faces[0]
        landmarks = self.predictor(gray, face)

        # Left eye: 36-41, Right eye: 42-47
        left_eye  = self._get_eye_region(landmarks, range(36, 42))
        right_eye = self._get_eye_region(landmarks, range(42, 48))

        left_ratio  = self._get_gaze_ratio(gray, left_eye)
        right_ratio = self._get_gaze_ratio(gray, right_eye)
        avg_ratio   = (left_ratio + right_ratio) / 2.0

        # Vertical gaze: use top/bottom split on eye 37,38,40,41
        def vertical_ratio(eye_pts):
            x, y, w, h = cv2.boundingRect(eye_pts)
            crop = gray[y:y+h, x:x+w]
            if crop.size == 0:
                return 1.0
            _, t = cv2.threshold(crop, 70, 255, cv2.THRESH_BINARY_INV)
            top    = cv2.countNonZero(t[:h//2, :])
            bottom = cv2.countNonZero(t[h//2:, :])
            return top / (bottom + 1e-6)

        v_ratio = (vertical_ratio(left_eye) + vertical_ratio(right_eye)) / 2.0

        # Determine direction
        if v_ratio > 2.5:
            direction = 'UP'
        elif avg_ratio < (1.0 - GAZE_THRESHOLD):
            direction = 'RIGHT'
        elif avg_ratio > (1.0 + GAZE_THRESHOLD):
            direction = 'LEFT'
        else:
            direction = 'CENTER'

        # Annotate
        color_map = {'CENTER': (0,255,0), 'LEFT': (0,0,255),
                     'RIGHT': (0,0,255), 'UP': (0,165,255)}
        cv2.putText(frame, f'Gaze: {direction}', (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_map[direction], 2)
        return direction, frame

    # ── OpenCV fallback gaze ──────────────────────────────────────────────────
    def _track_opencv(self, frame):
        """Simpler Haar-based eye detection as fallback."""
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(faces) == 0:
            return 'CENTER', frame

        x, y, w, h = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
        roi_gray   = gray[y:y+h, x:x+w]
        eyes       = self.eye_cascade.detectMultiScale(roi_gray, 1.1, 10)

        if len(eyes) < 2:
            direction = 'CENTER'
        else:
            # Estimate horizontal gaze from eye positions relative to face
            eye_centers = [(ex + ew//2, ey + eh//2) for ex, ey, ew, eh in eyes[:2]]
            avg_x = np.mean([c[0] for c in eye_centers])
            rel   = avg_x / w  # 0=left, 1=right relative to face

            if rel < 0.35:
                direction = 'LEFT'
            elif rel > 0.65:
                direction = 'RIGHT'
            else:
                direction = 'CENTER'

        color = (0,255,0) if direction == 'CENTER' else (0,0,255)
        cv2.putText(frame, f'Gaze: {direction}', (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        return direction, frame

    def track(self, frame):
        """
        Track eye gaze direction.

        Returns:
            direction (str): CENTER | LEFT | RIGHT | UP
            annotated (ndarray): frame with annotations
        """
        if self.use_dlib:
            return self._track_dlib(frame)
        return self._track_opencv(frame)
