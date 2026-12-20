import math
from collections import Counter

FINGER_JOINTS = [(5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)]

FINGER_ANGLE = 140
THUMB_OUT = 1.3
PINCH_RATIO = 0.4


class Gesture_Recognizer:
    def __init__(self, window=6, agree=0.66):
        self.window = window
        self.agree = agree
        self.history = {}
        self.current = {}
        self.debug = {}
        self.aspect = 1.0

    def pt(self, hand, i):
        p = hand[i]
        return (p.x * self.aspect, p.y, p.z * self.aspect)

    def dist(self, hand, a, b):
        return math.dist(self.pt(hand, a), self.pt(hand, b))

    def angle(self, hand, a, b, c):
        pa, pb, pc = self.pt(hand, a), self.pt(hand, b), self.pt(hand, c)
        v1 = [i - j for i, j in zip(pa, pb)]
        v2 = [i - j for i, j in zip(pc, pb)]
        dot = sum(i * j for i, j in zip(v1, v2))
        n = math.hypot(*v1) * math.hypot(*v2) + 1e-9
        return math.degrees(math.acos(max(-1.0, min(1.0, dot / n))))

    
    def features(self, hand):
        scale = self.dist(hand, 0, 9) + 1e-9
        fingers = tuple(1 if self.angle(hand, m, p, d) > FINGER_ANGLE else 0
                        for m, p, d in FINGER_JOINTS)
        thumb_ratio = self.dist(hand, 4, 17) / (self.dist(hand, 2, 17) + 1e-9)
        thumb = 1 if thumb_ratio > THUMB_OUT else 0
        ratio = self.dist(hand, 4, 8) / scale
        reach = self.dist(hand, 0, 8) / scale
        self.thumb_ratio = thumb_ratio
        return thumb, fingers, ratio, reach

    def classify(self, thumb, fingers, ratio, reach):
        index, middle, ring, pinky = fingers
        rest = (middle, ring, pinky)

        if ratio < PINCH_RATIO and rest == (1, 1, 1):
            return "pinch"

        if fingers == (1, 1, 1, 1):
            return "open_palm" if thumb else "four"
        if fingers == (0, 0, 0, 0):
            return "thumbs_up" if thumb else "fist"
        if fingers == (1, 0, 0, 0):
            return "finger_gun" if thumb else "point"
        if fingers == (1, 1, 0, 0):
            return "european_three" if thumb else "gimmick_fc"
        if fingers == (1, 1, 1, 0):
            return "None" if thumb else "american_three"
        return None

    def recognize(self, hands, aspect=1.0):
        self.aspect = aspect

        for label in list(self.history):
            if label not in hands:
                del self.history[label]
                self.current.pop(label, None)
                self.debug.pop(label, None)

        results = {}
        for label, hand in hands.items():
            thumb, fingers, ratio, reach = self.features(hand)
            raw = self.classify(thumb, fingers, ratio, reach)
            self.debug[label] = f"r={ratio:.2f} reach={reach:.2f} th={self.thumb_ratio:.2f}"

            hist = self.history.setdefault(label, [])
            hist.append(raw)
            del hist[:-self.window]

            if len(hist) == self.window:
                gesture, count = Counter(hist).most_common(1)[0]
                if count / self.window >= self.agree:
                    self.current[label] = gesture

            results[label] = (self.current.get(label), (thumb,) + fingers)

        return results
