import os
import cv2 as cv
from Mesh_Creator import Mesh_Creator
from Gesture_Recognizer import Gesture_Recognizer

BASE = os.path.dirname(os.path.abspath(__file__))
IMG_SIZE = 400

COMBOS = {
    ("fist", "fist"): "kawaii_mbappe.png",
    ("open_palm", "open_palm"): "absolute_cinema.png",
    ("open_palm", "fist"): "geodude.png",
    ("pinch", "point"): "ayo_sussy.png",
    ("pinch", "pinch"): "finger_gun1.png",
    ("finger_gun", "finger_gun"): "aegyo.png",
    ("pinch", "open_palm"): "whiplash.png",
    ("pinch", "four"):"whiplash.png",
    ("gimmick_fc", "open_palm"): "lebonbon.png",
    ("open_palm", "four"):"1000_iq.png",
}

SINGLES = {
    "thumbs_up": "thumbs_up.png",
    "point": "pointdexter.png",
    "pinch": "hohoho.png",
    "open_palm": "mei_mei.png",
    "fist": "lazygenius.png",
    "gimmick_fc":"gimmick_fc.png",
    "finger_gun":"finger_gun.png",
    "four": "four.png",
    "european_three": "euro_three.png",
    "american_three": "american_three.png"
}


def load(path_name):
    img = cv.imread(os.path.join(BASE, "images", path_name))
    if img is None:
        print(f"Missing image: {path_name}")
        return None
    return cv.resize(img, (IMG_SIZE, IMG_SIZE))


def load_images():
    combos = {}
    for (a, b), name in COMBOS.items():
        img = load(name)
        if img is not None:
            combos[(a, b)] = img
            combos[(b, a)] = img

    singles = {}
    for gesture, name in SINGLES.items():
        img = load(name)
        if img is not None:
            singles[gesture] = img

    return combos, singles


def overlay(frame, img):
    w = frame.shape[1]
    frame[10:10 + IMG_SIZE, w - IMG_SIZE - 10:w - 10] = img


def main():
    cam = cv.VideoCapture(0)
    cam.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*'MJPG'))
    cam.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
    cam.set(cv.CAP_PROP_BUFFERSIZE, 1)
    if not cam.isOpened():
        raise RuntimeError("Could not open webcam.")

    mesh = Mesh_Creator(num_hands=2)
    recognizer = Gesture_Recognizer()
    combo_images, single_images = load_images()

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        frame = cv.flip(frame, 1)
        hands = mesh.process(frame)
        results = recognizer.recognize(hands, frame.shape[1] / frame.shape[0])

        shown = False

        if "Left" in results and "Right" in results:
            combo = (results["Left"][0], results["Right"][0])
            if combo in combo_images:
                overlay(frame, combo_images[combo])
                shown = True

        if not shown and len(results)==1:
            for label in ("Right", "Left"):
                gesture = results.get(label, (None,))[0]
                if gesture in single_images:
                    overlay(frame, single_images[gesture])
                    break

        y = 40
        for label, (gesture, pattern) in results.items():
            cv.putText(frame, f"{label}: {gesture} {pattern} {recognizer.debug[label]}", (10, y),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            y += 35

        cv.imshow("Finger_Detector", frame)

        if cv.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    mesh.close()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
