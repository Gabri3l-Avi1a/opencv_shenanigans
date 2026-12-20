import os
import time
import urllib.request
import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


class Mesh_Creator:
    def __init__(self, num_hands=2):
        if not os.path.exists(MODEL_PATH):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.start = time.time()
        self.last_ts = -1

    def process(self, frame):
        img_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

        ts = int((time.time() - self.start) * 1000)
        if ts <= self.last_ts:
            ts = self.last_ts + 1
        self.last_ts = ts

        result = self.detector.detect_for_video(mp_image, ts)

        hands = {}
        for hand, handedness in zip(result.hand_landmarks, result.handedness):
            raw = handedness[0].category_name 
            if raw=="Left":
                label="Right"
            else: label="Left"
            
            hands[label] = hand
            self._draw(frame, hand, label)

        return hands

    def _draw(self, frame, hand, label):
        h, w = frame.shape[:2]
        points = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
        color = (0, 255, 0) if label == "Left" else (255, 128, 0)

        for a, b in CONNECTIONS:
            cv.line(frame, points[a], points[b], color, 2)
        for p in points:
            cv.circle(frame, p, 4, (0, 0, 255), -1)

        x = min(p[0] for p in points)
        y = max(min(p[1] for p in points) - 15, 25)
        cv.putText(frame, label, (x, y), cv.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    def close(self):
        self.detector.close()
