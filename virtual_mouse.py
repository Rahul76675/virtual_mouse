import cv2
import numpy as np
import mediapipe as mp
import autopy

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

screen_w, screen_h = autopy.screen.size()
prev_loc_x, prev_loc_y = 0, 0
curr_loc_x, curr_loc_y = 0, 0
smoothening = 15  # Increased for smoother/slower movement

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    h, w, c = img.shape
    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            lm_list = []
            for id, lm in enumerate(hand_lms.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((cx, cy))

            if lm_list:
                x1, y1 = lm_list[8]
                x2, y2 = lm_list[4]

                # Adjust margins here if you want to limit sudden jumps
                screen_x = np.interp(x1, (150, w - 150), (0, screen_w))
                screen_y = np.interp(y1, (150, h - 150), (0, screen_h))

                curr_loc_x = prev_loc_x + (screen_x - prev_loc_x) / smoothening
                curr_loc_y = prev_loc_y + (screen_y - prev_loc_y) / smoothening

                # FIX: Remove screen_w - curr_loc_x to avoid left-right flip
                autopy.mouse.move(curr_loc_x, curr_loc_y)
                prev_loc_x, prev_loc_y = curr_loc_x, curr_loc_y

                cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)

                distance = np.hypot(x2 - x1, y2 - y1)
                if distance < 40:
                    autopy.mouse.click()
                    cv2.circle(img, (x1, y1), 15, (0, 255, 0), cv2.FILLED)

            mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Virtual Mouse", img)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

