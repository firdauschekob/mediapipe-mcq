import os
import time

import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "hand_landmarker.task")

# Standard 21-landmark hand skeleton connections (thumb, index, middle, ring, pinky, palm).
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # palm base
]


class HandDetector:
    """
    HandDetector wraps MediaPipe's Tasks-API HandLandmarker to detect and track
    hands in video frames. The public interface (findHands / findPositions /
    fingersUp / release) mirrors the legacy mp.solutions-based module so callers
    do not need to change.

    Attributes:
    - maxHands (int): Maximum number of hands to detect.
    - detectionCon (float): Minimum hand-detection confidence threshold.
    - trackCon (float): Minimum tracking confidence threshold.
    """

    def __init__(self, mode=False, maxHands=2, complexity=1, detectionCon=0.5, trackCon=0.5):
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon
        self.tip_IDS = [4, 8, 12, 16, 20]  # Indices of fingertips

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Hand landmark model not found: {MODEL_PATH}\n"
                "Download it from "
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/1/hand_landmarker.task"
            )

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self.maxHands,
            min_hand_detection_confidence=self.detectionCon,
            min_hand_presence_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

        self.results = None
        self.landmarks = {}
        self._last_ts = 0  # strictly-increasing timestamp (ms) for VIDEO mode

    def _next_timestamp(self):
        ts = int(time.perf_counter() * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def findHands(self, frame, draw=True):
        """
        Detects hands in the provided BGR frame and draws the skeleton if specified.

        Returns the (optionally annotated) frame.
        """
        frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        self.results = self.landmarker.detect_for_video(mp_image, self._next_timestamp())

        if draw and self.results.hand_landmarks:
            h, w, _ = frame.shape
            for hand in self.results.hand_landmarks:
                pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
                for a, b in HAND_CONNECTIONS:
                    cv.line(frame, pts[a], pts[b], (255, 255, 255), 2)
                for (cx, cy) in pts:
                    cv.circle(frame, (cx, cy), 4, (255, 0, 255), cv.FILLED)

        return frame

    def findPositions(self, frame, handNo=0, draw=False):
        """
        Returns a dict {landmark_id: (x_px, y_px)} for the requested hand.
        """
        self.landmarks = {}
        if self.results and self.results.hand_landmarks:
            if handNo < len(self.results.hand_landmarks):
                h, w, _ = frame.shape
                for id, lm in enumerate(self.results.hand_landmarks[handNo]):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    self.landmarks[id] = (cx, cy)
                    if draw:
                        cv.circle(frame, (cx, cy), 10, (255, 0, 255), cv.FILLED)

        return self.landmarks

    def fingersUp(self):
        """
        Returns a list of 0/1 flags for [thumb, index, middle, ring, pinky].
        """
        if len(self.landmarks) == 0:
            return []

        fingers = []
        wrist_x = self.landmarks[0][0]
        thumb_x = self.landmarks[self.tip_IDS[0]][0]

        if thumb_x > wrist_x:  # right hand: thumb tip right of wrist
            fingers.append(1 if self.landmarks[self.tip_IDS[0]][0] > self.landmarks[self.tip_IDS[0] - 2][0] else 0)
        else:                  # left hand
            fingers.append(1 if self.landmarks[self.tip_IDS[0]][0] < self.landmarks[self.tip_IDS[0] - 2][0] else 0)

        for ID in range(1, 5):
            fingers.append(1 if self.landmarks[self.tip_IDS[ID]][1] < self.landmarks[self.tip_IDS[ID] - 2][1] else 0)

        return fingers

    def release(self):
        """Releases the MediaPipe HandLandmarker resources."""
        self.landmarker.close()


def main():
    pTime = 0
    cap = cv.VideoCapture(0)
    detector = HandDetector()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv.flip(frame, 1)
        frame = detector.findHands(frame)
        detector.findPositions(frame)

        cTime = time.time()
        fps = 1 / (cTime - pTime) if pTime else 0
        pTime = cTime
        cv.putText(frame, f'FPS: {int(fps)}', (10, 50), cv.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 2)

        cv.imshow('Hands', frame)
        if cv.waitKey(1) & 0xFF == ord('p'):
            break

    cap.release()
    detector.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
