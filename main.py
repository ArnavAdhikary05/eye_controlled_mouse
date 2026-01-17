import cv2
import mediapipe as mp
import pyautogui
import numpy as np

pyautogui.FAILSAFE = False
screen_w, screen_h = pyautogui.size()

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def eye_aspect_ratio(eye, landmarks, w, h):
    p1 = (landmarks[eye[0]].x * w, landmarks[eye[0]].y * h)
    p2 = (landmarks[eye[1]].x * w, landmarks[eye[1]].y * h)
    p3 = (landmarks[eye[2]].x * w, landmarks[eye[2]].y * h)
    p4 = (landmarks[eye[3]].x * w, landmarks[eye[3]].y * h)
    p5 = (landmarks[eye[4]].x * w, landmarks[eye[4]].y * h)
    p6 = (landmarks[eye[5]].x * w, landmarks[eye[5]].y * h)

    return (euclidean(p2, p6) + euclidean(p3, p5)) / (2.0 * euclidean(p1, p4))

EAR_THRESHOLD = 0.20
CONSEC_FRAMES = 2
blink_counter = 0

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        landmarks = result.multi_face_landmarks[0].landmark

        left_ear = eye_aspect_ratio(LEFT_EYE, landmarks, w, h)
        right_ear = eye_aspect_ratio(RIGHT_EYE, landmarks, w, h)
        ear = (left_ear + right_ear) / 2

        if ear < EAR_THRESHOLD:
            blink_counter += 1
        else:
            if blink_counter >= CONSEC_FRAMES:
                pyautogui.click()
                print("Click")
            blink_counter = 0

        # Move mouse
        x = int(landmarks[1].x * screen_w)
        y = int(landmarks[1].y * screen_h)
        pyautogui.moveTo(x, y, duration=0.03)

    cv2.imshow("Eye Controlled Mouse", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
