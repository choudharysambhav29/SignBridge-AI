import csv
from pathlib import Path
import sys
import time
import cv2
import mediapipe as mp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ai.preprocessing import FEATURE_DIM, normalize_landmarks

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

STARTER_LABELS = ["A", "B", "C", "L", "V"]


def extract_landmark_array(hand_landmarks) -> np.ndarray:
    return np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)


def draw_hand_skeleton(frame: np.ndarray, hand_landmarks) -> None:
    h, w, _ = frame.shape
    points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, points[start_idx], points[end_idx], (139, 92, 246), 2)
    for x, y in points:
        cv2.circle(frame, (x, y), 4, (56, 189, 248), -1)


def count_samples_per_label(csv_path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not csv_path.exists():
        return counts
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row.get("label", "").strip()
            if label:
                counts[label] = counts.get(label, 0) + 1
    return counts


def append_sample(csv_path: Path, label: str, features: np.ndarray) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    headers = [f"f{i}" for i in range(FEATURE_DIM)] + ["label"]

    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(headers)
        writer.writerow([f"{val:.6f}" for val in features.tolist()] + [label])


def main() -> None:
    model_path = PROJECT_ROOT / "backend" / "vision" / "hand_landmarker.task"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model file at {model_path}")

    dataset_path = PROJECT_ROOT / "data" / "landmarks_dataset.csv"
    counts = count_samples_per_label(dataset_path)

    label_idx = 0
    current_label = STARTER_LABELS[label_idx]
    recording = False
    last_save_time = 0.0
    save_interval_s = 0.08  # ~12 samples/sec while holding 'r'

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
        raise RuntimeError("Could not open webcam (index 0).")

    start_time = time.monotonic()
    last_timestamp_ms = -1

    print("Controls: [n] next label | [r] toggle record | [s] save 1 sample | [q] quit")

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            latest_features = None

            if result.hand_landmarks:
                hand_landmarks = result.hand_landmarks[0]
                draw_hand_skeleton(frame, hand_landmarks)
                raw = extract_landmark_array(hand_landmarks)
                try:
                    latest_features = normalize_landmarks(raw)
                except ValueError:
                    latest_features = None

            now = time.monotonic()
            if recording and latest_features is not None and (now - last_save_time) >= save_interval_s:
                append_sample(dataset_path, current_label, latest_features)
                counts[current_label] = counts.get(current_label, 0) + 1
                last_save_time = now

            saved_for_label = counts.get(current_label, 0)
            rec_state = "REC ON" if recording else "PAUSED"
            hud = f"Label: {current_label} ({saved_for_label}) | {rec_state}"

            cv2.putText(frame, hud, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (56, 189, 248), 2)
            cv2.putText(
                frame,
                "[n] Next Label  [r] Record  [s] Snap 1  [q] Quit",
                (16, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (226, 232, 240),
                1,
            )

            cv2.imshow("SignBridge AI - Dataset Collector", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("n"):
                recording = False
                label_idx = (label_idx + 1) % len(STARTER_LABELS)
                current_label = STARTER_LABELS[label_idx]
            elif key == ord("r"):
                recording = not recording
            elif key == ord("s") and latest_features is not None:
                append_sample(dataset_path, current_label, latest_features)
                counts[current_label] = counts.get(current_label, 0) + 1

    cap.release()
    cv2.destroyAllWindows()
    print("Dataset saved to:", dataset_path)
    print("Counts:", counts)


if __name__ == "__main__":
    main()