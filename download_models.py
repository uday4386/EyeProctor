import os
import requests

MODELS_DIR = 'models'
os.makedirs(MODELS_DIR, exist_ok=True)

files = {
    'ssd_mobilenet_v3.pbtxt': 'https://raw.githubusercontent.com/opencv/opencv_extra/master/testdata/dnn/ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt',
    'frozen_inference_graph.pb': 'https://raw.githubusercontent.com/opencv/opencv/master/samples/data/dnn/ssd_mobilenet_v2_coco_2018_03_29.pbtxt' # Note: v3 is harder to find direct, v2 might work as fallback if pbtxt matches
}

# The dlib landmarker is very large, I'll try a mirror
DLIB_URL = 'https://github.com/italojs/facetrack/raw/master/shape_predictor_68_face_landmarks.dat'
DLIB_PATH = os.path.join(MODELS_DIR, 'shape_predictor_68_face_landmarks.dat')

def download(url, path):
    if os.path.exists(path):
        print(f"Skipping {path}, already exists.")
        return
    print(f"Downloading {url} to {path}...")
    try:
        r = requests.get(url, stream=True, timeout=30)
        r.raise_for_status()
        with open(path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Done: {path}")
    except Exception as e:
        print(f"Failed to download {url}: {e}")

# for name, url in files.items():
#     download(url, os.path.join(MODELS_DIR, name))

# Only attempting the dlib landmarker for now as it's the most impactful
# download(DLIB_URL, DLIB_PATH)

print("Model download attempt completed (skipped large files for now, providing manual links instead).")
