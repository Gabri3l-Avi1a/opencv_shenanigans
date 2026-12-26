import os
import time
import urllib.request

import cv2 as cv
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "blaze_face_short_range.tflite")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
             "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")

# Change this to use a different font (.ttf or .otf)
FONT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "mojangles.otf")
FONT_SIZE = 22
MINECRAFT_USERNAME="SpaceCraft532"


class Face_Detector:
    def __init__(self):
        self.cam = cv.VideoCapture(0)
        self.cam.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
        self.cam.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
        self.cam.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
        self.cam.set(cv.CAP_PROP_BUFFERSIZE, 1)
        self.result = None  # latest detection, set by the callback
        self.font = ImageFont.truetype(FONT_PATH, 20)

    def on_result(self, result, output_image, timestamp_ms):
        # Runs on MediaPipe's thread, so only store here and draw in the main loop
        self.result = result

    def draw(self, frame):
        if self.result is None:
            return
        for detection in self.result.detections:
            box = detection.bounding_box
            x, y = box.origin_x, box.origin_y

            text = MINECRAFT_USERNAME
            nametag_gap_y=y-70
            nametag_padding_x=70
            nametag_height=round((box.width+2*nametag_padding_x)/7.7)
            padding=round(nametag_height/10)  # 1 of the tag's 10 "Minecraft pixels"

            # Pick the font size that makes the text fill the height between the paddings
            _, top, _, bottom = ImageFont.truetype(FONT_PATH, 100).getbbox(text, anchor="ls")
            font = ImageFont.truetype(FONT_PATH, round(100*(nametag_height-2*padding)/(bottom-top)))

            # Size the rectangle around the text at that font size
            left, top, right, bottom = font.getbbox(text, anchor="ls")
            center_x = x+box.width//2
            rect_left = center_x-(right-left)//2-padding
            rect_right = rect_left+(right-left)+2*padding
            rect_top = nametag_gap_y-(bottom-top)-2*padding

            overlay = frame.copy()
            cv.rectangle(overlay, (rect_left, rect_top), (rect_right, nametag_gap_y), (0, 0, 0), -1)
            cv.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

            image = Image.fromarray(frame)
            ImageDraw.Draw(image).text((rect_left+padding-left, nametag_gap_y-padding-bottom), text, font=font, fill=(255, 255, 255), anchor="ls")
            frame[:] = np.array(image)

    def run(self):
        if not self.cam.isOpened():
            raise RuntimeError("Could not open webcam.")

        if not os.path.exists(MODEL_PATH):
            print("Downloading face model...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
            min_detection_confidence=0.5,
            result_callback=self.on_result,
        )

        last_timestamp = -1
        try:
            with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:
                while True:
                    ret, frame = self.cam.read()
                    if not ret:
                        break

                    frame = cv.flip(frame, 1)

                    # OpenCV gives BGR, MediaPipe wants RGB
                    rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                    timestamp_ms = max(int(time.monotonic() * 1000), last_timestamp + 1)
                    last_timestamp = timestamp_ms
                    detector.detect_async(mp_image, timestamp_ms)

                    self.draw(frame)
                    cv.imshow("Live Webcam", frame)

                    # Press q to quit
                    if cv.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            self.cam.release()
            cv.destroyAllWindows()


if __name__ == "__main__":
    Face_Detector().run()