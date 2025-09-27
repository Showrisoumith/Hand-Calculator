"""
Hand-Gesture Calculator
---------------------------------------------------------------
Gestures                         ➜  Token sent to expression
---------------------------------------------------------------
Index                   (0 1 0 0 0)  ➜  1
Index + Middle          (0 1 1 0 0)  ➜  2
Index + Middle + Ring   (0 1 1 1 0)  ➜  3
Index + Mid + Ring + Pk (0 1 1 1 1)  ➜  4
Thumb                   (1 0 0 0 0)  ➜  5
Thumb + Index           (1 1 0 0 0)  ➜  6
Thumb + Index + Middle  (1 1 1 0 0)  ➜  7
Thumb + Idx + Mid + Rng (1 1 1 1 0)  ➜  8
All five fingers        (1 1 1 1 1)  ➜  9
Fist (all down)         (0 0 0 0 0)  ➜  0
Pinky                   (0 0 0 0 1)  ➜  +
Pinky + Ring            (0 0 0 1 1)  ➜  –
Thumb + Pinky           (1 0 0 0 1)  ➜  ÷
Thumb + Index + Pinky   (1 1 0 0 1)  ➜  ×
Mid + Ring + Pinky      (0 0 1 1 1)  ➜  =
---------------------------------------------------------------
Vector order = (Thumb, Index, Middle, Ring, Pinky)
Only the exact finger sets above trigger actions.
"""

import cv2
import time
import mediapipe as mp

# ── MediaPipe setup ──────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands = mp_hands.Hands(
        max_num_hands=1,
        model_complexity=0,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7)

# ── Gesture map: tuple[5] -> symbol ──────────────────────────
GESTURE_MAP = {
    (0,1,0,0,0): '1',
    (0,1,1,0,0): '2',
    (0,1,1,1,0): '3',
    (0,1,1,1,1): '4',
    (1,0,0,0,0): '5',
    (1,1,0,0,0): '6',
    (1,1,1,0,0): '7',
    (1,1,1,1,0): '8',
    (1,1,1,1,1): '9',
    (0,0,0,0,0): '0',
    (0,0,0,0,1): '+',
    (0,0,0,1,1): '-',
    (1,0,0,0,1): '/',
    (1,1,0,0,1): '*',
    (0,0,1,1,1): '=',
}

# ── Utility: finger-state extraction ─────────────────────────
TIP_IDS = (4, 8, 12, 16, 20)          # Thumb,Idx,Mid,Rng,Pk tips
def finger_vector(lm, handed='Right'):
    """Returns a 5-tuple of 0/1 for (T,I,M,R,P)."""
    finger = [0]*5
    # Thumb side test is different for L/R hand
    if handed == 'Right':
        finger[0] = int(lm[TIP_IDS[0]].x < lm[TIP_IDS[0]-1].x)
    else:
        finger[0] = int(lm[TIP_IDS[0]].x > lm[TIP_IDS[0]-1].x)
    # Other four: compare tip y with pip y (tip higher ⇒ up)
    for i in range(1,5):
        finger[i] = int(lm[TIP_IDS[i]].y < lm[TIP_IDS[i]-2].y)
    return tuple(finger)

# ── Expression builder state ─────────────────────────────────
expression = ""        # raw string: e.g. "12+4"
result     = ""        # last evaluation
prev_token = None      # to avoid rapid repeats
last_time  = 0         # simple debounce timer
DEBOUNCE   = 0.6       # seconds between accepted tokens

# ── Main loop ────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
print("[i] Press ESC in the video window to quit.")
while True:
    ok, frame = cap.read()
    if not ok: break
    frame = cv2.flip(frame, 1)
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res   = hands.process(rgb)

    token = None
    if res.multi_hand_landmarks:
        hnd = res.multi_hand_landmarks[0]
        handedness = res.multi_handedness[0].classification[0].label # 'Left'/'Right'
        fv  = finger_vector(hnd.landmark, handedness)
        token = GESTURE_MAP.get(fv)

        mp_draw.draw_landmarks(frame, hnd, mp_hands.HAND_CONNECTIONS)

    # debounced acceptance
    now = time.time()
    if token and token != prev_token and (now-last_time) > DEBOUNCE:
        last_time = now
        prev_token = token

        if token == '=':
            try:
                result = str(eval(expression))
            except Exception:
                result = "Error"
            expression = result      # allow chaining  (e.g. result + next op)
        else:
            expression += token

    elif token is None:
        prev_token = None           # reset when no valid gesture detected

    # ── On-screen text ───────────────────────────────────────
    cv2.rectangle(frame,(0,0),(frame.shape[1],100),(0,0,0),-1)
    cv2.putText(frame, f"Expr: {expression}", (10,35),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    cv2.putText(frame, f"Res : {result}", (10,75),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Hand-Gesture Calculator", frame)
    if cv2.waitKey(1) & 0xFF == 27:    # ESC closes
        break

cap.release()
cv2.destroyAllWindows()