import json
import os
import random
import time
from collections import deque

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import hand_tracking as htm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
QUESTIONS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "questions.json")
CAM_WIDTH, CAM_HEIGHT = 1280, 720    # 1920,1080 for Full HD (slower); 640,480 for max speed
CAM_FPS = 30                        # set to 0 to use the camera's default
DETECT_WIDTH = 640                  # MediaPipe runs on this width; display stays at full res

PINCH_RATIO  = 0.28          # pinch dist as a fraction of palm length (auto-scales with hand distance)
PINCH_MIN_PX = 15            # clamp: smallest allowed pinch threshold (hand very far)
PINCH_MAX_PX = 70            # clamp: largest allowed pinch threshold (hand very close)
PINCH_THRESHOLD = 30         # fallback px if palm reference is unavailable
POINTER_RATIO   = 0.11       # pointer ring radius as a fraction of palm length (auto-scales with distance)
POINTER_MIN_PX  = 8          # clamp: smallest pointer ring radius (hand very far)
POINTER_MAX_PX  = 30         # clamp: largest pointer ring radius (hand very close)
SWIPE_WINDOW = 0.6            # seconds: max time for a swipe to complete
SWIPE_COOLDOWN = 1.0          # seconds: ignore further swipes after one fires
SWIPE_START_FRAC = 0.35       # swipe must begin left of this fraction of width
SWIPE_END_FRAC = 0.65         # ...and end right of this fraction of width
QUESTION_TIME = 10.0          # seconds per question before auto-advancing (unanswered)
FEEDBACK_HOLD = 0.5           # seconds to show right/wrong before auto-advancing
CARD_ALPHA    = 0.45          # opacity of all card backgrounds (0.0 = invisible, 1.0 = solid)

TIMER_RADIUS  = 52            # px radius of the countdown arc

SHOW_SKELETON = True          # True = draw hand skeleton overlay; False = hide it

BANNER_WIDTH_FRAC  = 1.0       # question banner width as a fraction of frame width (1.0 = full width)
BANNER_HEIGHT_FRAC = 0.200     # question banner bottom edge as a fraction of frame height

# Option card corner layout
OPTION_CARD_W     = 200        # width of each corner card (px)
OPTION_CARD_H     = 155        # height of each corner card (px)
OPTION_CORNER_PAD = 70         # gap between card and screen edge (px)
OPTION_TOP_FRAC   = 0.31       # top cards: start Y as fraction of frame height
OPTION_BOTTOM_PAD = 60         # bottom cards: gap from bottom edge (px)

# ---------------------------------------------------------------------------
# Color palette  (BGR)
# ---------------------------------------------------------------------------
WHITE        = (245, 245, 245)
MUTED        = (140, 135, 128)
BG           = (120, 110, 100)
CARD         = (211, 211, 211)
BANNER_BG    = (80, 40, 20)    
DIVIDER      = (72,  68,  64)
BADGE_BG     = (80,  75,  70)

ACCENT       = (45, 185, 255)
HOVER_CARD   = (65,  58,  50)
HOVER_B      = (255, 140,  60)
PINCH_COLOR  = (80, 210,  70)    # fingertip pointers turn this colour while pinching

CORRECT_CARD = (35,  62,  35)
CORRECT_B    = (80, 210,  70)
WRONG_CARD   = (35,  35,  80)
WRONG_B      = (70,  70, 225)

OPTION_LABELS = ["A", "B", "C", "D"]


# ---------------------------------------------------------------------------
# PIL text layer — one BGR<->RGB round-trip per frame for all text
# ---------------------------------------------------------------------------
_font_cache: dict = {}
_text_queue: list = []


def _pil_font(size: int, bold: bool = False):
    key = (size, bold)
    if key not in _font_cache:
        names = (["arialbd.ttf", "calibrib.ttf", "segoeuib.ttf"]
                 if bold else ["arial.ttf", "calibri.ttf", "segoeui.ttf"])
        for name in names:
            try:
                _font_cache[key] = ImageFont.truetype(name, size)
                break
            except OSError:
                pass
        if key not in _font_cache:
            _font_cache[key] = ImageFont.load_default()
    return _font_cache[key]


def queue_text(text, xy, size, color_bgr, bold=False, anchor="lt"):
    """Queue a PIL text draw; flushed once per frame by flush_text()."""
    _text_queue.append((str(text), xy, size, color_bgr, bold, anchor))


def flush_text(frame):
    """Render all queued text onto frame — one BGR<->RGB round-trip total."""
    if not _text_queue:
        return
    img = Image.fromarray(frame[:, :, ::-1])   # BGR -> RGB
    draw = ImageDraw.Draw(img)
    for text, xy, size, color_bgr, bold, anchor in _text_queue:
        rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
        draw.text(xy, text, font=_pil_font(size, bold), fill=rgb, anchor=anchor)
    frame[:] = np.array(img)[:, :, ::-1]       # RGB -> BGR
    _text_queue.clear()


def pil_text_size(text, size, bold=False):
    font = _pil_font(size, bold)
    bb = font.getbbox(text)
    return bb[2] - bb[0], bb[3] - bb[1]


def px(base, h):
    """Scale a 720p-baseline font size proportionally to the actual frame height."""
    return max(10, int(base * h / 720))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_questions(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Questions file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError("questions.json must be a non-empty list of questions.")
    for i, item in enumerate(data):
        if "q" not in item or "options" not in item or "answer" not in item:
            raise ValueError(f"Question {i} must have 'q', 'options' and 'answer'.")
        if len(item["options"]) != 4:
            raise ValueError(f"Question {i} must have exactly 4 options.")
        if not (0 <= item["answer"] < 4):
            raise ValueError(f"Question {i} 'answer' must be an index 0-3.")
    return data


def point_in_rect(px_, py_, rect):
    x1, y1, x2, y2 = rect
    return x1 <= px_ <= x2 and y1 <= py_ <= y2


def wrap_text(text, size, max_width, bold=False):
    font = _pil_font(size, bold)
    words = text.split()
    lines, current = [], ""
    for word in words:
        trial = word if not current else current + " " + word
        bb = font.getbbox(trial)
        if (bb[2] - bb[0]) <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def draw_multiline(lines, org, size, color, bold=False, line_gap=6, center=False):
    """Queue multiline text; returns y after the last line.
    When center=True, org[0] is the horizontal centre of the text block."""
    x, y = org
    font = _pil_font(size, bold)
    anc = "mt" if center else "lt"
    for line in lines:
        queue_text(line, (x, y), size, color, bold, anchor=anc)
        bb = font.getbbox(line)
        y += (bb[3] - bb[1]) + line_gap
    return y


# ---------------------------------------------------------------------------
# Shape helpers — anti-aliased edges
# ---------------------------------------------------------------------------
def _fill_rrect(img, x1, y1, x2, y2, r, color):
    cv.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, cv.FILLED)
    cv.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, cv.FILLED)
    for ccx, ccy in [(x1+r, y1+r), (x2-r, y1+r), (x1+r, y2-r), (x2-r, y2-r)]:
        cv.circle(img, (ccx, ccy), r, color, cv.FILLED, cv.LINE_AA)


def fill_rrect(frame, x1, y1, x2, y2, r, color, alpha=1.0):
    r = min(r, (x2 - x1) // 2, (y2 - y1) // 2)
    if alpha < 1.0:
        layer = frame.copy()
        _fill_rrect(layer, x1, y1, x2, y2, r, color)
        cv.addWeighted(layer, alpha, frame, 1.0 - alpha, 0, frame)
    else:
        _fill_rrect(frame, x1, y1, x2, y2, r, color)


def stroke_rrect(frame, x1, y1, x2, y2, r, color, thickness=2):
    r = min(r, (x2 - x1) // 2, (y2 - y1) // 2)
    aa = cv.LINE_AA
    cv.line(frame, (x1+r, y1),   (x2-r, y1),   color, thickness, aa)
    cv.line(frame, (x1+r, y2),   (x2-r, y2),   color, thickness, aa)
    cv.line(frame, (x1,   y1+r), (x1,   y2-r), color, thickness, aa)
    cv.line(frame, (x2,   y1+r), (x2,   y2-r), color, thickness, aa)
    cv.ellipse(frame, (x1+r, y1+r), (r,r), 0, 180, 270, color, thickness, aa)
    cv.ellipse(frame, (x2-r, y1+r), (r,r), 0, 270, 360, color, thickness, aa)
    cv.ellipse(frame, (x1+r, y2-r), (r,r), 0,  90, 180, color, thickness, aa)
    cv.ellipse(frame, (x2-r, y2-r), (r,r), 0,   0,  90, color, thickness, aa)


def option_rects(w, h):
    p   = OPTION_CORNER_PAD
    W   = OPTION_CARD_W
    H   = OPTION_CARD_H
    top = int(h * OPTION_TOP_FRAC)
    bot = h - OPTION_BOTTOM_PAD
    return [
        (p,         top,     p + W,     top + H),
        (w - p - W, top,     w - p,     top + H),
        (p,         bot - H, p + W,     bot),
        (w - p - W, bot - H, w - p,     bot),
    ]


# ---------------------------------------------------------------------------
# UI rendering
# ---------------------------------------------------------------------------
def render_question(frame, question, q_index, total, score, hovered, answered, selected,
                    answer_time=0.0, question_start_time=0.0):
    h, w, _ = frame.shape
    correct = question["answer"]

    # Subtle tint
    overlay = frame.copy()
    cv.rectangle(overlay, (0, 0), (w, h), BG, cv.FILLED)
    cv.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)

    # ── Progress bar ─────────────────────────────────────────────────────────
    bar_h = 5
    cv.rectangle(frame, (0, 0), (w, bar_h), CARD, cv.FILLED)
    cv.rectangle(frame, (0, 0), (int(w * q_index / total), bar_h), ACCENT, cv.FILLED)

    # ── Question area (solid, no rounded corners) ────────────────────────────
    tp = 20                        # text padding from banner edges
    Q_TOP = bar_h + 6
    Q_BOT = int(h * BANNER_HEIGHT_FRAC)
    bw = int(w * BANNER_WIDTH_FRAC)
    B_L = (w - bw) // 2            # banner left edge (centred)
    B_R = B_L + bw                # banner right edge
    bcx = (B_L + B_R) // 2         # banner horizontal centre
    cv.rectangle(frame, (B_L, Q_TOP), (B_R, Q_BOT), BANNER_BG, cv.FILLED)

    sz_label = px(20, h)
    queue_text(f"Q {q_index + 1} / {total}", (B_L + tp, Q_TOP + 6),
               sz_label, ACCENT, bold=True, anchor="lt")
    queue_text(f"Score: {score}", (B_R - tp, Q_TOP + 6),
               sz_label, MUTED, anchor="rt")

    div_y = Q_TOP + sz_label + 12
    cv.line(frame, (B_L, div_y), (B_R, div_y), DIVIDER, 1)

    # Question text — vertically centred in the area below the divider
    sz_q = px(30, h)
    q_lines = wrap_text(question["q"], sz_q, bw - tp * 2)
    font_q = _pil_font(sz_q)
    line_h_q = font_q.getbbox("Ay")[3] + 8
    block_h = len(q_lines) * line_h_q - 8
    text_y = div_y + (Q_BOT - div_y - block_h) // 2
    draw_multiline(q_lines, (bcx, text_y), sz_q, WHITE, line_gap=8, center=True)

    # Feedback drain bar (spans the banner)
    if answered:
        elapsed = time.time() - answer_time
        remaining = max(0.0, 1.0 - elapsed / FEEDBACK_HOLD)
        drain_color = CORRECT_B if selected == correct else WRONG_B
        cv.rectangle(frame, (B_L, Q_BOT - 5), (B_R, Q_BOT - 1), DIVIDER, cv.FILLED)
        cv.rectangle(frame, (B_L, Q_BOT - 5), (B_L + int(bw * remaining), Q_BOT - 1), drain_color, cv.FILLED)

    # ── Countdown timer (centre screen) ──────────────────────────────────────
    TIMER_R = TIMER_RADIUS
    timer_cx = w // 2
    timer_cy = h // 2

    if not answered:
        elapsed = time.time() - question_start_time
        remaining = max(0.0, QUESTION_TIME - elapsed)
        frac = remaining / QUESTION_TIME
        secs = int(remaining) + 1
        timer_col = CORRECT_B if frac > 0.5 else (ACCENT if frac > 0.25 else WRONG_B)
    else:
        frac, secs, timer_col = 0.0, 0, MUTED

    cv.circle(frame, (timer_cx, timer_cy), TIMER_R, DIVIDER, 3, cv.LINE_AA)
    if frac > 0:
        cv.ellipse(frame, (timer_cx, timer_cy), (TIMER_R, TIMER_R),
                   -90, 0, int(360 * frac), timer_col, 3, cv.LINE_AA)
    if not answered:
        queue_text(str(secs), (timer_cx, timer_cy), px(34, h),
                   timer_col, bold=True, anchor="mm")

    # ── Option cards ─────────────────────────────────────────────────────────
    rects = option_rects(w, h)
    RADIUS = 18
    BADGE_R = max(22, int(h * 0.032))
    sz_opt = px(24, h)
    sz_letter = px(24, h)

    for idx, (x1, y1, x2, y2) in enumerate(rects):
        cy = (y1 + y2) // 2

        if answered:
            if idx == correct:
                card_col, border_col, badge_col = CORRECT_CARD, CORRECT_B, CORRECT_B
            elif idx == selected:
                card_col, border_col, badge_col = WRONG_CARD, WRONG_B, WRONG_B
            else:
                card_col, border_col, badge_col = CARD, None, BADGE_BG
        else:
            if idx == hovered:
                card_col, border_col, badge_col = HOVER_CARD, HOVER_B, HOVER_B
            else:
                card_col, border_col, badge_col = CARD, None, BADGE_BG

        fill_rrect(frame, x1, y1, x2, y2, RADIUS, card_col, alpha=CARD_ALPHA)
        if border_col:
            stroke_rrect(frame, x1, y1, x2, y2, RADIUS, border_col, thickness=3)

        badge_cx = x1 + BADGE_R + 20
        cv.circle(frame, (badge_cx, cy), BADGE_R, badge_col, cv.FILLED, cv.LINE_AA)
        queue_text(OPTION_LABELS[idx], (badge_cx, cy), sz_letter,
                   WHITE, bold=True, anchor="mm")

        text_x = badge_cx + BADGE_R + 18
        max_tw = x2 - text_x - 16
        opt_lines = wrap_text(question["options"][idx], sz_opt, max_tw)
        font_obj = _pil_font(sz_opt)
        line_h = font_obj.getbbox("A")[3] + 6
        start_y = cy - (len(opt_lines) * line_h) // 2
        draw_multiline(opt_lines, (text_x, start_y), sz_opt, WHITE, line_gap=6)

    # ── Footer hint ───────────────────────────────────────────────────────────
    queue_text("Pinch to answer   |   Swipe right to skip   |   q to quit",
               (w // 2, h - 6), px(14, h), MUTED, anchor="mb")

    return rects


def render_final(frame, score, total):
    h, w, _ = frame.shape

    overlay = frame.copy()
    cv.rectangle(overlay, (0, 0), (w, h), BG, cv.FILLED)
    cv.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    card_w, card_h = int(w * 0.55), int(h * 0.52)
    cx, cy = w // 2, h // 2
    x1, y1 = cx - card_w // 2, cy - card_h // 2
    x2, y2 = cx + card_w // 2, cy + card_h // 2
    fill_rrect(frame, x1, y1, x2, y2, 24, CARD, alpha=0.95)
    stroke_rrect(frame, x1, y1, x2, y2, 24, ACCENT, thickness=2)

    title_sz = px(46, h)
    queue_text("Quiz Complete!", (cx, y1 + 24), title_sz,
               ACCENT, bold=True, anchor="mt")
    div_y = y1 + 24 + title_sz + 12
    cv.line(frame, (x1 + 40, div_y), (x2 - 40, div_y), DIVIDER, 1)

    pct = int(score / total * 100)
    queue_text(f"{score}  /  {total}", (cx, cy - 10), px(64, h),
               WHITE, bold=True, anchor="mm")

    score_color = CORRECT_B if pct >= 70 else (ACCENT if pct >= 40 else WRONG_B)
    queue_text(f"{pct}%  correct", (cx, cy + px(38, h)), px(26, h),
               score_color, anchor="mt")

    queue_text("Press  q  to exit", (cx, y2 - 16), px(20, h),
               MUTED, anchor="mb")


# ---------------------------------------------------------------------------
# Swipe detection
# ---------------------------------------------------------------------------
def detect_swipe_right(history, frame_w):
    if len(history) < 2:
        return False
    now = history[-1][0]
    start_x = end_x = None
    for t, x in history:
        if now - t <= SWIPE_WINDOW:
            if start_x is None:
                start_x = x
            end_x = x
    if start_x is None or end_x is None:
        return False
    return (start_x < SWIPE_START_FRAC * frame_w and
            end_x > SWIPE_END_FRAC * frame_w)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    questions = random.sample(load_questions(QUESTIONS_FILE), 10)
    total = len(questions)

    cap = cv.VideoCapture(0, cv.CAP_DSHOW)
    if not cap.isOpened():
        raise Exception("Couldn't open the webcam")
    cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    if CAM_FPS > 0:
        cap.set(cv.CAP_PROP_FPS, CAM_FPS)

    detector = htm.HandDetector(maxHands=1, detectionCon=0.7, trackCon=0.7)

    q_index = 0
    score = 0
    answered = False
    selected = -1
    finished = False

    was_pinching = False
    pos_history = deque(maxlen=30)
    last_swipe_time = 0.0
    answer_time = 0.0
    question_start_time = time.time()

    window = "Gesture MCQ Quiz"
    cv.namedWindow(window, cv.WINDOW_NORMAL)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv.flip(frame, 1)
        h, w, _ = frame.shape

        detect_h = int(h * DETECT_WIDTH / w)
        small = cv.resize(frame, (DETECT_WIDTH, detect_h))
        detector.findHands(small, draw=False)
        small_lm = detector.findPositions(small)
        sx, sy = w / DETECT_WIDTH, h / detect_h
        landmarks = {k: (int(x * sx), int(y * sy)) for k, (x, y) in small_lm.items()}

        if landmarks and SHOW_SKELETON:
            for a, b in htm.HAND_CONNECTIONS:
                if a in landmarks and b in landmarks:
                    cv.line(frame, landmarks[a], landmarks[b], (200, 200, 200), 2)
            for lx, ly in landmarks.values():
                cv.circle(frame, (lx, ly), 4, ACCENT, cv.FILLED, cv.LINE_AA)

        hovered = -1
        cursor = None
        thumb_cursor = None
        pinch_active = False
        palm_len = 0.0

        if landmarks:
            x_index, y_index = landmarks[8]
            x_thumb, y_thumb = landmarks[4]
            cursor = (x_index, y_index)
            thumb_cursor = (x_thumb, y_thumb)

            now = time.time()
            pos_history.append((now, x_index))

            length = np.linalg.norm([x_index - x_thumb, y_index - y_thumb])

            # Dynamic pinch threshold: scale by palm length (wrist→mid knuckle),
            # which stays constant while pinching. Closer hand = bigger palm = bigger
            # threshold; further hand = smaller palm = smaller threshold.
            if 0 in landmarks and 9 in landmarks:
                px0, py0 = landmarks[0]
                px9, py9 = landmarks[9]
                palm_len = np.linalg.norm([px9 - px0, py9 - py0])
                pinch_threshold = min(PINCH_MAX_PX, max(PINCH_MIN_PX, PINCH_RATIO * palm_len))
            else:
                pinch_threshold = PINCH_THRESHOLD

            is_pinching = length < pinch_threshold
            pinch_active = is_pinching
            pinch_mid = ((x_index + x_thumb) // 2, (y_index + y_thumb) // 2)

            if not finished:
                rects = option_rects(w, h)
                hit_point = pinch_mid if is_pinching else cursor
                for idx, rect in enumerate(rects):
                    if point_in_rect(hit_point[0], hit_point[1], rect):
                        hovered = idx
                        break

                if is_pinching and not was_pinching and not answered and hovered != -1:
                    selected = hovered
                    answered = True
                    answer_time = now
                    if selected == questions[q_index]["answer"]:
                        score += 1

                if (now - last_swipe_time > SWIPE_COOLDOWN and
                        detect_swipe_right(pos_history, w)):
                    last_swipe_time = now
                    pos_history.clear()
                    q_index += 1
                    answered = False
                    selected = -1
                    question_start_time = now
                    if q_index >= total:
                        finished = True

            was_pinching = is_pinching
        else:
            was_pinching = False

        now_t = time.time()
        timed_out = not answered and not finished and (now_t - question_start_time) >= QUESTION_TIME
        feedback_done = answered and not finished and (now_t - answer_time) >= FEEDBACK_HOLD
        if timed_out or feedback_done:
            q_index += 1
            answered = False
            selected = -1
            pos_history.clear()
            question_start_time = now_t
            if q_index >= total:
                finished = True

        if finished:
            render_final(frame, score, total)
        else:
            render_question(frame, questions[q_index], q_index, total,
                            score, hovered, answered, selected, answer_time, question_start_time)
            if pinch_active:
                col = PINCH_COLOR
            elif hovered != -1:
                col = HOVER_B
            else:
                col = WHITE
            # Pointer size scales with palm length (closer hand = bigger pointer)
            if palm_len > 0:
                ring_r = int(min(POINTER_MAX_PX, max(POINTER_MIN_PX, POINTER_RATIO * palm_len)))
            else:
                ring_r = 16
            dot_r = max(3, ring_r * 7 // 16)
            for pt in (cursor, thumb_cursor):
                if pt is not None:
                    cv.circle(frame, pt, ring_r, col, 2, cv.LINE_AA)
                    cv.circle(frame, pt, dot_r, col, cv.FILLED, cv.LINE_AA)

        # Flush all queued PIL text in one BGR<->RGB round-trip
        flush_text(frame)

        cv.imshow(window, frame)

        if cv.waitKey(1) & 0xFF in (ord('q'), ord('p')):
            break

    cap.release()
    detector.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
