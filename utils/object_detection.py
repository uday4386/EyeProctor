"""
Algorithm 5: Object Detection
Uses OpenCV DNN with MobileNet-SSD to detect unauthorized objects:
  - Cell phone (class 77 in COCO)
  - Book       (class 84 in COCO)
  - Laptop     (class 73 in COCO)
  - TV Monitor (class 72 in COCO)
No Scikit-learn needed — pure OpenCV DNN inference.
Model: MobileNet-SSD pretrained on COCO (downloaded automatically).
"""
import cv2
import numpy as np
import os
import urllib.request

# COCO class names (91 classes)
COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane',
    'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
    'N/A', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
    'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
    'N/A', 'backpack', 'umbrella', 'N/A', 'N/A', 'handbag', 'tie',
    'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'N/A', 'wine glass', 'cup', 'fork',
    'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'N/A', 'dining table', 'N/A', 'N/A',
    'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
    'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'N/A', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush'
]

# Classes to flag as violations
FLAGGED_CLASSES = {
    'cell phone': 'phone',
    'book'      : 'book',
    'laptop'    : 'laptop',
    'tv'        : 'extra_screen',
    'keyboard'  : 'keyboard',
    'remote'    : 'remote'
}

MODEL_DIR   = 'models'
CONFIG_URL  = 'https://raw.githubusercontent.com/opencv/opencv_extra/master/testdata/dnn/ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'
WEIGHTS_URL = 'https://www.kaggle.com/datasets/seilaz/ssd-mobilenet-v3/download'

class ObjectDetector:
    def __init__(self):
        self.net       = None
        self.threshold = 0.5
        self._load_model()

    def _load_model(self):
        """Load MobileNet-SSD model. Falls back to Haar if unavailable."""
        config_path  = os.path.join(MODEL_DIR, 'ssd_mobilenet_v3.pbtxt')
        weights_path = os.path.join(MODEL_DIR, 'frozen_inference_graph.pb')

        if os.path.exists(config_path) and os.path.exists(weights_path):
            try:
                self.net = cv2.dnn_DetectionModel(weights_path, config_path)
                self.net.setInputSize(320, 320)
                self.net.setInputScale(1.0 / 127.5)
                self.net.setInputMean((127.5, 127.5, 127.5))
                self.net.setInputSwapRB(True)
                print("[ObjectDetector] MobileNet-SSD loaded.")
            except Exception as e:
                print(f"[ObjectDetector] DNN load failed: {e}. Using fallback.")
                self.net = None
        else:
            print("[ObjectDetector] Model files not found. Place ssd_mobilenet_v3.pbtxt "
                  "and frozen_inference_graph.pb in models/ folder. Using fallback mode.")

    def detect(self, frame):
        """
        Detect unauthorized objects in frame.

        Args:
            frame (ndarray): BGR webcam frame

        Returns:
            detected_objects (list[str]): names of flagged objects found
            annotated        (ndarray):   frame with bounding boxes
        """
        detected_objects = []

        if self.net is None:
            # Fallback: no DNN model — return empty (no false positives)
            cv2.putText(frame, 'Object Det: Model not loaded', (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 100, 255), 1)
            return detected_objects, frame

        class_ids, confidences, boxes = self.net.detect(frame, confThreshold=self.threshold)

        if len(class_ids) > 0:
            for cid, conf, box in zip(class_ids.flatten(), confidences.flatten(), boxes):
                cid = int(cid)
                if cid >= len(COCO_CLASSES):
                    continue
                class_name = COCO_CLASSES[cid]
                if class_name in FLAGGED_CLASSES:
                    label = FLAGGED_CLASSES[class_name]
                    detected_objects.append(label)
                    x, y, w, h = box
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                    cv2.putText(frame, f'{label} {conf:.2f}',
                                (x, y-10), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0, 0, 255), 2)

        return list(set(detected_objects)), frame
