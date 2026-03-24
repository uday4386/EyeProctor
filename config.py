import os

# ─── Admin Credentials (no DB needed) ─────────────────────────────────────────
ADMIN_USERNAME = 'admin'
ADMIN_PASSWORD = 'admin@1234'
USE_SSL        = True  # Toggle for local testing (adhoc)

# ─── File Paths ───────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
DATA_DIR       = os.path.join(BASE_DIR, 'data')
STUDENTS_FILE  = os.path.join(DATA_DIR, 'students.json')
VIOLATIONS_FILE= os.path.join(DATA_DIR, 'violations.json')
MODELS_DIR     = os.path.join(BASE_DIR, 'models')

# Face recognition model path (saved via joblib after training)
FACE_MODEL_PATH = os.path.join(MODELS_DIR, 'face_recognizer.pkl')
FACE_ENCODINGS_PATH = os.path.join(MODELS_DIR, 'face_encodings.pkl')

# ─── Detection Thresholds ─────────────────────────────────────────────────────
GAZE_THRESHOLD        = 0.3    # ratio for eye gaze deviation
MAR_THRESHOLD         = 0.6    # Mouth Aspect Ratio threshold for speaking
FACE_CONFIDENCE       = 0.1    # lowered to 0.1 for high tolerance in demo
OBJECT_CONFIDENCE     = 0.5    # min confidence for object detection
