import time
import cv2
import mediapipe as mp
import autopy
import numpy as np
from pynput.mouse import Controller, Button
from math import hypot

# =========================
# Config / params (dễ chỉnh)
# =========================
W_CAM, H_CAM = 640, 480
FRAME_R = 100
SMOOTHING = 7.0
CLICK_COOLDOWN = 0.5       # giây giữa 2 click
CLICK_THRESHOLD_RATIO = 0.05 # tỉ lệ so với min(width,height)
RIGHT_CLICK_THRESHOLD_RATIO = 0.055
SCROLL_SENSITIVITY = 1.0    # mặc định giảm để bớt nhạy
CURSOR_GAIN = 0.9           # hệ số nhân cho bước di chuyển (0..1 -> giảm tốc)
SCROLL_SMOOTH = 0.75
SCROLL_MIN_VY = 2.0         # ignore very small moves
RIGHT_CLICK_COOLDOWN = 1

# =========================
# Khởi tạo
# =========================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, W_CAM)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H_CAM)
if not cap.isOpened():
    raise RuntimeError("Không mở được camera. Kiểm tra device hoặc quyền truy cập camera.")

mouse_ctl = Controller()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1,
                      min_detection_confidence=0.7,
                      min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# màn hình (cast int cho an toàn)
try:
    wScr, hScr = autopy.screen.size()
    wScr, hScr = int(wScr), int(hScr)
except Exception:
    wScr, hScr = 1920, 1080

# trạng thái
plocX, plocY = 0.0, 0.0
clocX, clocY = 0.0, 0.0
prev_y8 = None
scroll_vy = 0.0
last_click_time = 0.0
last_right_click_time = 0.0
control_enabled = True

def clamp(v, a, b):
    return max(a, min(b, v))

def draw_overlay(frame, fps, status_text):
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    cv2.putText(frame, status_text, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
    # show sensitivity settings
    cv2.putText(frame, f"CursorGain:{CURSOR_GAIN:.2f} Smooth:{SMOOTHING:.1f} ScrollSens:{SCROLL_SENSITIVITY:.2f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,0), 1)

# =========================
# Vòng lặp chính
# =========================
try:
    last_time = time.time()

    while True:
        success, frame = cap.read()
        if not success:
            print("Warning: cannot read frame from camera")
            break

        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape

        # lấy ảnh và detect hand
        imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(imgRGB)

        # vẽ vùng hoạt động
        cv2.rectangle(frame, (FRAME_R, FRAME_R), (w-FRAME_R, h-FRAME_R), (255,0,255), 2)

        status = "Idle"

        if results.multi_hand_landmarks and control_enabled:
            lm = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

            x8 = lm.landmark[8].x * w
            y8 = lm.landmark[8].y * h
            x4 = lm.landmark[4].x * w
            y4 = lm.landmark[4].y * h
            x12 = lm.landmark[12].x * w
            y12 = lm.landmark[12].y * h
            x16 = lm.landmark[16].x * w
            y16 = lm.landmark[16].y * h

            cv2.circle(frame, (int(x8), int(y8)), 10, (255,0,255), cv2.FILLED)

            # --- Ánh xạ sang toạ độ màn hình (với clamp) ---
            # mapping vùng FRAME_R..w-FRAME_R -> 0..wScr
            x3 = np.interp(x8, (FRAME_R, w-FRAME_R), (0, wScr))
            y3 = np.interp(y8, (FRAME_R, h-FRAME_R), (0, hScr))

            # smoothing + gain (giảm nhạy di chuyển khi CURSOR_GAIN < 1)
            clocX = plocX + (x3 - plocX) / SMOOTHING * CURSOR_GAIN
            clocY = plocY + (y3 - plocY) / SMOOTHING * CURSOR_GAIN

            # clamp to screen bounds
            clocX = clamp(clocX, 0, wScr - 1)
            clocY = clamp(clocY, 0, hScr - 1)

            try:
                autopy.mouse.move(int(clocX), int(clocY))
            except Exception:
                pass

            # --- Cuộn trang: dùng khoảng cách ngón trỏ - middle (8-12) với tỉ lệ ---
            dist_8_12 = hypot(x8 - x12, y8 - y12)
            # threshold dựa trên kích thước ảnh
            scroll_thresh = CLICK_THRESHOLD_RATIO * min(w, h)
            if prev_y8 is None:
                prev_y8 = y8

            if dist_8_12 < scroll_thresh:
                raw_vy = prev_y8 - y8
                if abs(raw_vy) < SCROLL_MIN_VY:
                    raw_vy = 0

                scroll_vy = scroll_vy * SCROLL_SMOOTH + raw_vy * (1 - SCROLL_SMOOTH)
                # limit scroll per frame
                max_scroll = 50
                scroll_amount = int(clamp(scroll_vy * SCROLL_SENSITIVITY, -max_scroll, max_scroll))
                try:
                    mouse_ctl.scroll(0, scroll_amount)
                    status = f"Scrolling {scroll_amount}"
                except Exception:
                    pass

            prev_y8 = y8

            # --- Click chuột: giãn theo tỉ lệ ảnh để ổn ở nhiều độ phân giải ---
            dist_click = hypot(x8 - x4, y8 - y4)
            click_thresh_px = CLICK_THRESHOLD_RATIO * min(w, h)
            now = time.time()
            if dist_click < click_thresh_px and (now - last_click_time) > CLICK_COOLDOWN:
                cv2.circle(frame, (int(x8), int(y8)), 10, (0,255,0), cv2.FILLED)
                try:
                    # use pynput for clicks (consistent with scroll)
                    mouse_ctl.click(Button.left, 1)
                    last_click_time = now
                    status = "Click"
                except Exception:
                    pass
            else:
                # check for right-click gesture (middle ↔ ring)
                dist_right = hypot(x12 - x16, y12 - y16)
                right_thresh_px = RIGHT_CLICK_THRESHOLD_RATIO * min(w, h)
                if dist_right < right_thresh_px and (now - last_right_click_time) > RIGHT_CLICK_COOLDOWN:
                    # draw feedback at middle finger
                    cv2.circle(frame, (int(x12), int(y12)), 10, (0,0,255), cv2.FILLED)
                    try:
                        mouse_ctl.click(Button.right, 1)
                        last_right_click_time = now
                        status = "RightClick"
                    except Exception:
                        pass

            plocX, plocY = clocX, clocY

        # hiển thị overlay + fps
        curr_time = time.time()
        fps = 1.0 / (curr_time - last_time) if (curr_time - last_time) > 0 else 0.0
        last_time = curr_time
        draw_overlay(frame, fps, status if control_enabled else "Paused (press 's' to resume)")

        cv2.imshow("AI Mouse Control", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            control_enabled = not control_enabled
        # Adjust scroll sensitivity: '[' decrease, ']' increase
        elif key == ord(']'):
            SCROLL_SENSITIVITY += 0.2
        elif key == ord('['):
            SCROLL_SENSITIVITY = max(0.1, SCROLL_SENSITIVITY - 0.2)
        # Adjust cursor gain: ',' decrease, '.' increase
        elif key == ord('.'):
            CURSOR_GAIN = min(1.5, CURSOR_GAIN + 0.05)
        elif key == ord(','):
            CURSOR_GAIN = max(0.1, CURSOR_GAIN - 0.05)
        # Adjust smoothing: '+' increase (slower), '-' decrease (faster)
        elif key == ord('+') or key == ord('='):
            SMOOTHING = min(50.0, SMOOTHING + 1.0)
        elif key == ord('-'):
            SMOOTHING = max(1.0, SMOOTHING - 1.0)

finally:
    try:
        hands.close()
    except Exception:
        pass
    try:
        cap.release()
    except Exception:
        pass
    cv2.destroyAllWindows()