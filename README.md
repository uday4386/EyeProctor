# 🎓 Online Exam Proctoring System — Using Computer Vision

A real-time exam integrity monitoring system built with **Flask + OpenCV + Python**.
Automatically monitors candidates via webcam using 6 computer vision algorithms.

---

## 🗂️ Project Structure

```
exam_proctoring/
├── app.py                    ← Flask main application
├── config.py                 ← Admin credentials & config
├── requirements.txt          ← Python dependencies
│
├── data/
│   ├── students.json         ← Registered students (no DB)
│   └── violations.json       ← Violation logs (no DB)
│
├── models/                   ← Trained model files (Joblib)
│   └── README.txt
│
├── utils/
│   ├── face_detection.py     ← Algorithm 1: Face Detection (Haar Cascade)
│   ├── face_recognition.py   ← Algorithm 2: Face Recognition (LBPH)
│   ├── eye_gaze.py           ← Algorithm 3: Eye Gaze Tracking (dlib/OpenCV)
│   ├── multi_person.py       ← Algorithm 4: Multiple Person (HOG+SVM)
│   ├── object_detection.py   ← Algorithm 5: Object Detection (MobileNet-SSD)
│   └── mouth_detection.py    ← Algorithm 6: Mouth Movement (MAR/dlib)
│
├── notebooks/
│   ├── 01_LFW_Face_Recognition.ipynb    ← Train face recognizer on LFW dataset
│   └── 02_UnityEyes_Gaze_Tracking.ipynb ← Train gaze classifier on UnityEyes
│
├── templates/
│   ├── base.html             ← Base layout
│   ├── index.html            ← Home/landing page
│   ├── register.html         ← Student registration (webcam face capture)
│   ├── student_login.html    ← Student login
│   ├── admin_login.html      ← Admin login
│   ├── exam.html             ← Exam room with live proctoring
│   └── dashboard.html        ← Admin violation dashboard
│
└── static/
    └── css/style.css         ← Dark security HUD theme
```

---

## ⚙️ Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Datasets (for Notebooks)
| Notebook | Dataset | Link |
|----------|---------|------|
| 01_LFW_Face_Recognition | LFW Dataset (~173 MB) | https://www.kaggle.com/datasets/jessicali9530/lfw-dataset |
| 02_UnityEyes_Gaze_Tracking | Eye Gaze Detection (~120 MB) | https://www.kaggle.com/datasets/hazemfahmy/eye-gaze-detection |

### 3. (Optional) Download dlib face landmark model
```bash
# Download shape_predictor_68_face_landmarks.dat for better gaze + mouth detection
wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
bunzip2 shape_predictor_68_face_landmarks.dat.bz2
mv shape_predictor_68_face_landmarks.dat models/
```

### 4. Run Flask app
```bash
python app.py
```

### 5. Access in browser
```
http://localhost:5000
```

---

## 🔐 Admin Login
- **URL:** http://localhost:5000/admin
- **Username:** admin
- **Password:** admin@1234
- *(Change in `config.py` before deployment)*

---

## 🧠 Algorithms Summary

| # | Algorithm | Method | Dataset |
|---|-----------|--------|---------|
| 1 | Face Detection | OpenCV Haar Cascade | Built-in (no dataset) |
| 2 | Face Recognition | LBPH Face Recognizer | LFW Dataset |
| 3 | Eye Gaze Tracking | dlib 68-landmarks / SVM | UnityEyes Dataset |
| 4 | Multiple Person Detection | HOG + SVM | Built-in (no dataset) |
| 5 | Object Detection | MobileNet-SSD DNN | COCO pretrained |
| 6 | Mouth Movement | MAR (Mouth Aspect Ratio) | dlib landmarks |

---

## 📦 Storage (No Database!)
- Students → `data/students.json`
- Face encodings → `models/face_encodings.pkl` (Joblib)
- Violations → `data/violations.json`
- Admin credentials → `config.py` (hardcoded)

---

## 🌐 Tech Stack
- **Frontend:** HTML5, CSS3 (Dark Security theme)
- **Backend:** Flask (Python)
- **CV:** OpenCV, dlib
- **ML:** Scikit-learn, NumPy, Pandas
- **Storage:** Joblib, JSON files
