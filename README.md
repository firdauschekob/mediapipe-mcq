# Gesture-Controlled MCQ Quiz

A realtime, hand-gesture-controlled multiple-choice quiz built with **MediaPipe**
(hand tracking) and **OpenCV** (camera + UI).

- **Pinch** (thumb tip + index tip together) over an option box to **select** an answer.
- **Swipe right** (move your hand quickly left → right) to go to the **next question**.
- Questions are loaded from `questions.json`, so you can edit the quiz without touching code.
- Press **`q`** to quit.

## Setup

```bash
pip install -r requirements.txt
```

Download the hand-landmark model (once) into the `models/` folder:

```bash
python -c "import urllib.request, os; os.makedirs('models',exist_ok=True); urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task','models/hand_landmarker.task')"
```

## Run

```bash
python mcq_gesture.py
```

## Files

| File | Purpose |
|------|---------|
| `mcq_gesture.py` | Main app: quiz state, UI, pinch-to-click + swipe-right gestures. |
| `hand_tracking.py` | `HandDetector` wrapper around MediaPipe Tasks `HandLandmarker`. |
| `questions.json` | Quiz data (`q`, 4 `options`, 0-based `answer` index). |
| `models/hand_landmarker.task` | MediaPipe model bundle (downloaded, ~7.8 MB). |

## Editing the quiz

Each question is an object with exactly four options and a 0-based correct index:

```json
{ "q": "What does CPU stand for?",
  "options": ["Central Processing Unit", "Computer Personal Unit",
              "Central Print Unit", "Control Power Unit"],
  "answer": 0 }
```

## Notes

This project targets the modern MediaPipe **Tasks API** (`HandLandmarker`), which is
what ships for current Python versions (the legacy `mediapipe.solutions.hands` API is
not available on Python 3.12+). `HandDetector` keeps a simple
`findHands` / `findPositions` / `fingersUp` / `release` interface.
