import json
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageSequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "best_gesture_model_stage1.keras"
LABELS_PATH = PROJECT_ROOT / "models" / "gesture_labels.json"

GIFS_DIR = PROJECT_ROOT / "assets" / "gifs"

EFFECT_GIFS = {
    "like": GIFS_DIR / "like1.gif",
    "dislike": GIFS_DIR / "sad2.gif",
    "peace": GIFS_DIR / "stars1.gif",
}

IMG_SIZE = (224, 224)
CAMERA_INDEX = 0

CONFIDENCE_THRESHOLD = 0.75
SMOOTHING_WINDOW = 5
MIN_VOTES_FOR_EFFECT = 3

ROI_SIZE = 300

EFFECT_DURATION_FRAMES = 70
EFFECT_COOLDOWN_FRAMES = 20


def load_labels(labels_path: Path) -> list[str]:
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    with labels_path.open("r", encoding="utf-8") as file:
        labels = json.load(file)

    if not isinstance(labels, list) or len(labels) == 0:
        raise ValueError("gesture_labels.json must contain a non-empty list of class names.")

    return labels


def load_model(model_path: Path) -> tf.keras.Model:
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    return tf.keras.models.load_model(model_path)


def load_gif_frames(gif_path: Path) -> list[np.ndarray]:
    if not gif_path.exists():
        print(f"GIF not found, effect will be skipped: {gif_path}")
        return []

    image = Image.open(gif_path)
    frames = []

    for frame in ImageSequence.Iterator(image):
        rgba_frame = frame.convert("RGBA")
        frames.append(np.array(rgba_frame))

    print(f"Loaded GIF: {gif_path.name}, frames: {len(frames)}")
    return frames


def load_all_effects() -> dict[str, list[np.ndarray]]:
    effects = {}

    for label, gif_path in EFFECT_GIFS.items():
        effects[label] = load_gif_frames(gif_path)

    return effects


def get_center_roi(frame: np.ndarray, roi_size: int):
    height, width = frame.shape[:2]

    roi_size = min(roi_size, width, height)

    center_x = width // 2
    center_y = height // 2

    left = center_x - roi_size // 2
    top = center_y - roi_size // 2
    right = left + roi_size
    bottom = top + roi_size

    return left, top, right, bottom


def prepare_roi_for_model(frame_bgr: np.ndarray, roi_box) -> np.ndarray:
    left, top, right, bottom = roi_box

    crop_bgr = frame_bgr[top:bottom, left:right]

    if crop_bgr.size == 0:
        raise ValueError("Empty ROI crop.")

    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    crop_rgb = cv2.resize(crop_rgb, IMG_SIZE)

    # Не ділимо на 255, бо EfficientNetB0 preprocessing був усередині моделі.
    crop_array = crop_rgb.astype(np.float32)
    crop_array = np.expand_dims(crop_array, axis=0)

    return crop_array


def predict_gesture(model: tf.keras.Model, labels: list[str], input_array: np.ndarray):
    probabilities = model.predict(input_array, verbose=0)[0]

    class_index = int(np.argmax(probabilities))
    confidence = float(probabilities[class_index])
    label = labels[class_index]

    return label, confidence, probabilities


def get_confirmed_label(prediction_history: deque) -> str | None:
    valid_predictions = [
        label for label, confidence in prediction_history
        if confidence >= CONFIDENCE_THRESHOLD and label != "other"
    ]

    if not valid_predictions:
        return None

    counter = Counter(valid_predictions)
    most_common_label, votes = counter.most_common(1)[0]

    if votes >= MIN_VOTES_FOR_EFFECT:
        return most_common_label

    return None


def overlay_rgba_on_bgr(frame_bgr: np.ndarray, overlay_rgba: np.ndarray, opacity: float = 1.0) -> np.ndarray:
    frame_h, frame_w = frame_bgr.shape[:2]

    overlay_resized = cv2.resize(
        overlay_rgba,
        (frame_w, frame_h),
        interpolation=cv2.INTER_AREA,
    )

    overlay_rgb = overlay_resized[:, :, :3]
    overlay_alpha = overlay_resized[:, :, 3] / 255.0
    overlay_alpha = np.clip(overlay_alpha * opacity, 0.0, 1.0)

    overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)

    alpha = overlay_alpha[:, :, np.newaxis]

    blended = frame_bgr.astype(np.float32) * (1 - alpha) + overlay_bgr.astype(np.float32) * alpha
    return blended.astype(np.uint8)


class GifEffectPlayer:
    def __init__(self, effects: dict[str, list[np.ndarray]]):
        self.effects = effects
        self.active_label = None
        self.frame_index = 0
        self.remaining_frames = 0
        self.cooldown_frames = 0

    def trigger(self, label: str):
        if label not in self.effects:
            return

        if not self.effects[label]:
            return

        if self.cooldown_frames > 0:
            return

        # Якщо той самий ефект уже активний, не перезапускаємо його щокадру.
        if self.active_label == label and self.remaining_frames > 0:
            return

        self.active_label = label
        self.frame_index = 0
        self.remaining_frames = EFFECT_DURATION_FRAMES
        self.cooldown_frames = EFFECT_COOLDOWN_FRAMES

    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self.cooldown_frames > 0:
            self.cooldown_frames -= 1

        if self.active_label is None:
            return frame_bgr

        frames = self.effects.get(self.active_label, [])

        if not frames or self.remaining_frames <= 0:
            self.active_label = None
            return frame_bgr

        gif_frame = frames[self.frame_index % len(frames)]

        frame_bgr = overlay_rgba_on_bgr(frame_bgr, gif_frame, opacity=1.0)

        self.frame_index += 1
        self.remaining_frames -= 1

        if self.remaining_frames <= 0:
            self.active_label = None

        return frame_bgr


def draw_interface(frame, roi_box, raw_label, confidence, confirmed_label, roi_size):
    left, top, right, bottom = roi_box

    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

    cv2.putText(
        frame,
        "Put your hand inside the box",
        (left, max(30, top - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.rectangle(frame, (10, 10), (700, 125), (0, 0, 0), -1)

    cv2.putText(
        frame,
        f"Prediction: {raw_label} ({confidence:.2f})",
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if confirmed_label is None:
        result_text = f"Threshold result: waiting... >= {CONFIDENCE_THRESHOLD}"
    else:
        result_text = f"Threshold result: {confirmed_label}"

    cv2.putText(
        frame,
        result_text,
        (20, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"ROI size: {roi_size} | +/- change size | q quit",
        (20, 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )


def main():
    global ROI_SIZE

    print("Loading model...")
    model = load_model(MODEL_PATH)

    labels = load_labels(LABELS_PATH)
    print("Labels:", labels)

    print("Loading GIF effects...")
    effects = load_all_effects()
    effect_player = GifEffectPlayer(effects)

    print("Opening camera...")
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError("Could not open camera. Try changing CAMERA_INDEX from 0 to 1.")

    prediction_history = deque(maxlen=SMOOTHING_WINDOW)

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Could not read frame from camera.")
            break

        frame = cv2.flip(frame, 1)

        roi_box = get_center_roi(frame, ROI_SIZE)

        raw_label = "none"
        confidence = 0.0
        confirmed_label = None

        try:
            input_array = prepare_roi_for_model(frame, roi_box)
            raw_label, confidence, _ = predict_gesture(model, labels, input_array)

            prediction_history.append((raw_label, confidence))
            confirmed_label = get_confirmed_label(prediction_history)

            if confirmed_label is not None:
                effect_player.trigger(confirmed_label)

        except Exception as error:
            raw_label = "error"
            confidence = 0.0
            confirmed_label = None
            print(f"Prediction error: {error}")

        frame = effect_player.apply(frame)

        draw_interface(
            frame=frame,
            roi_box=roi_box,
            raw_label=raw_label,
            confidence=confidence,
            confirmed_label=confirmed_label,
            roi_size=ROI_SIZE,
        )

        cv2.imshow("Gesture Recognition Test App", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key in [ord("-"), ord("_")]:
            ROI_SIZE = max(150, ROI_SIZE - 20)

        if key in [ord("+"), ord("=")]:
            ROI_SIZE = min(600, ROI_SIZE + 20)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()