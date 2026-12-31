from pathlib import Path
import time
import cv2
import mediapipe as mp
import numpy as np

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
]


def extract_landmark_array(hand_landmarks) -> np.ndarray:
    """Convert 21 MediaPipe Task landmarks into a (21, 3) float32 array."""
    return np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks],
        dtype=np.float32,
    )


def draw_hand_skeleton(frame: np.ndarray, hand_landmarks) -> None:
    h, w, _ = frame.shape
    points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, points[start_idx], points[end_idx], (139, 92, 246), 2)

    for x, y in points:
        cv2.circle(frame, (x, y), 4, (56, 189, 248), -1)


def main() -> None:
    model_path = Path(__file__).resolve().parent / "hand_landmarker.task"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Missing model file at {model_path}. Download hand_landmarker.task there first."
        )

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open webcam (index 0). Check camera permissions or close other apps using it."
        )

    start_time = time.monotonic()
    last_timestamp_ms = -1

    with HandLandmarker.create_from_options(options) as landmarker:
        print("Webcam started. Press 'q' in the video window to quit.")

        while True:
            ok, frame = cap.read()
            if not ok:
                print("Warning: failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            status_text = "No hand detected"

            if result.hand_landmarks:
                hand_landmarks = result.hand_landmarks[0]
                coords = extract_landmark_array(hand_landmarks)
                draw_hand_skeleton(frame, hand_landmarks)

                wrist_x, wrist_y, _ = coords[0]
                status_text = f"Hand detected (21 pts) | Wrist: ({wrist_x:.2f}, {wrist_y:.2f})"

            cv2.putText(
                frame,
                status_text,
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (56, 189, 248),
                2,
            )

            cv2.imshow("SignBridge AI - Hand Tracker", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()