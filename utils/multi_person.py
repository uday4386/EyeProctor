"""
Algorithm 4: Multiple Person Detection
Uses OpenCV HOG + SVM person detector to count people in frame.
No external dataset needed — OpenCV built-in weights.
Flags violation if more than 1 person is detected.
"""
import cv2
import numpy as np

class MultiPersonDetector:
    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame):
        """
        Detect number of persons in frame.

        Args:
            frame (ndarray): BGR webcam frame

        Returns:
            person_count (int): number of persons found
            annotated    (ndarray): frame with bounding boxes
        """
        # Resize for speed
        h, w = frame.shape[:2]
        scale = 480 / max(h, w)
        resized = cv2.resize(frame, (int(w*scale), int(h*scale)))

        boxes, weights = self.hog.detectMultiScale(
            resized,
            winStride=(8, 8),
            padding=(4, 4),
            scale=1.05
        )

        person_count = len(boxes)

        # Scale boxes back to original size
        if person_count > 0:
            for (x, y, bw, bh) in boxes:
                x1 = int(x / scale)
                y1 = int(y / scale)
                x2 = int((x + bw) / scale)
                y2 = int((y + bh) / scale)
                color = (0, 255, 0) if person_count == 1 else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Status label
        status = f'Persons: {person_count}'
        color  = (0, 255, 0) if person_count <= 1 else (0, 0, 255)
        cv2.putText(frame, status, (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        if person_count > 1:
            cv2.putText(frame, '⚠ MULTIPLE PERSONS', (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        return person_count, frame
