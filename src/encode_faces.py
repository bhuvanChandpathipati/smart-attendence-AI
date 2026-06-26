"""
src/encode_faces.py
Builds the face-recognition model using OpenCV's LBPH (Local Binary
Patterns Histograms) face recognizer — a lightweight, classical
algorithm that ships in opencv-contrib-python with no separate compile
step (unlike dlib).

Walks the dataset/ directory (one folder per student, named by
roll_number), extracts a face crop from every valid image, trains an
LBPH model on those crops, and persists:
  - models/lbph_model.yml      (the trained OpenCV recognizer)
  - models/label_map.pkl       (maps the recognizer's integer labels
                                 back to roll_number strings)

LBPH is less accurate than dlib's deep-learning encodings, especially
across lighting/angle/expression changes, but it has no native build
dependency, which is the tradeoff this project intentionally makes.
"""

import logging
import os
import pickle
from datetime import datetime, timezone

import cv2
import numpy as np

from src.capture_faces import detect_faces

logger = logging.getLogger(__name__)

FACE_SIZE = (200, 200)  # all face crops are normalized to this size before training


def _extract_face_crop(image_bgr):
    """
    Detect the single largest face in an image and return a normalized
    grayscale crop suitable for LBPH training/prediction. Returns None
    if no face is found.
    """
    faces = detect_faces(image_bgr)
    if not faces:
        return None

    # If multiple faces somehow appear, use the largest box (closest to camera).
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    face_crop = gray[y:y + h, x:x + w]
    face_crop = cv2.resize(face_crop, FACE_SIZE)
    face_crop = cv2.equalizeHist(face_crop)
    return face_crop


def build_encodings(dataset_dir, output_path):
    """
    Recompute the LBPH model from every student folder in dataset_dir.

    output_path is used as the base path: this function writes
      <output_path_without_ext>.yml   (the LBPH model)
      <output_path_without_ext>_labels.pkl  (label_id -> roll_number map)

    Returns a summary dict of what was processed. Raises ValueError if
    no usable face images were found anywhere in the dataset.
    """
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    base_path, _ = os.path.splitext(output_path)
    model_path = base_path + ".yml"
    label_map_path = base_path + "_labels.pkl"

    faces = []
    labels = []
    label_to_roll = {}
    roll_to_label = {}
    skipped = []
    processed_students = 0

    next_label = 0
    for roll_number in sorted(os.listdir(dataset_dir)):
        student_dir = os.path.join(dataset_dir, roll_number)
        if not os.path.isdir(student_dir):
            continue

        image_files = [
            f for f in sorted(os.listdir(student_dir))
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        if not image_files:
            logger.warning("No images found for student '%s'; skipping.", roll_number)
            continue

        if roll_number not in roll_to_label:
            roll_to_label[roll_number] = next_label
            label_to_roll[next_label] = roll_number
            next_label += 1
        label_id = roll_to_label[roll_number]

        student_face_count = 0
        for image_file in image_files:
            image_path = os.path.join(student_dir, image_file)
            image_bgr = cv2.imread(image_path)
            if image_bgr is None:
                skipped.append(image_path)
                continue

            face_crop = _extract_face_crop(image_bgr)
            if face_crop is None:
                logger.warning("No face found in %s; skipping.", image_path)
                skipped.append(image_path)
                continue

            faces.append(face_crop)
            labels.append(label_id)
            student_face_count += 1

        if student_face_count > 0:
            processed_students += 1
            logger.info("Processed %d image(s) for student '%s'.", student_face_count, roll_number)

    if not faces:
        raise ValueError(
            "No valid face images were found. Check that dataset/ contains "
            "student subfolders with clear, single-face images."
        )

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    recognizer.save(model_path)

    with open(label_map_path, "wb") as f:
        pickle.dump({
            "label_to_roll": label_to_roll,
            "built_at": datetime.now(timezone.utc).isoformat(),
        }, f)

    summary = {
        "students_processed": processed_students,
        "total_faces": len(faces),
        "skipped_images": skipped,
        "model_path": model_path,
        "label_map_path": label_map_path,
    }
    logger.info(
        "LBPH training complete: %d students, %d face samples, %d skipped images.",
        processed_students, len(faces), len(skipped),
    )
    return summary


def load_recognizer(output_path):
    """
    Load the trained LBPH recognizer + label map, given the same
    output_path passed to build_encodings(). Returns (recognizer,
    label_to_roll, built_at), or (None, {}, None) if no model exists yet.
    """
    base_path, _ = os.path.splitext(output_path)
    model_path = base_path + ".yml"
    label_map_path = base_path + "_labels.pkl"

    if not os.path.exists(model_path) or not os.path.exists(label_map_path):
        return None, {}, None

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(model_path)

    with open(label_map_path, "rb") as f:
        data = pickle.load(f)

    return recognizer, data["label_to_roll"], data.get("built_at")


if __name__ == "__main__":
    # Allows running `python -m src.encode_faces` standalone for debugging,
    # independent of the Flask app/config.
    import sys
    logging.basicConfig(level=logging.INFO)

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    dataset_dir = os.path.join(base_dir, "dataset")
    output_path = os.path.join(base_dir, "models", "lbph_model.pkl")

    try:
        result = build_encodings(dataset_dir, output_path)
        print(result)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
