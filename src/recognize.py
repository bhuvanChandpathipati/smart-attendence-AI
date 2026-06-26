"""
src/recognize.py
Given a webcam frame (or uploaded image), detect all faces present and
match each against the trained OpenCV LBPH recognizer.

Returns structured results so app.py can log attendance and the
frontend can display matches.
"""

import logging

import cv2

from src.capture_faces import detect_faces

logger = logging.getLogger(__name__)

FACE_SIZE = (200, 200)  # must match the size used in encode_faces.py


class RecognitionError(Exception):
    pass


def _prep_face_for_prediction(image_bgr, box):
    x, y, w, h = box
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    face_crop = gray[y:y + h, x:x + w]
    face_crop = cv2.resize(face_crop, FACE_SIZE)
    face_crop = cv2.equalizeHist(face_crop)
    return face_crop


def recognize_faces_in_image(image_bgr, recognizer, label_to_roll, max_distance=70.0):
    """
    Detect every face in image_bgr and match it against the trained
    LBPH recognizer.

    LBPH's predict() returns a "distance" where LOWER means a better
    match (opposite of a similarity score). max_distance is the cutoff
    above which a face is treated as "Unknown" — OpenCV's own docs
    suggest values below ~50 are confident matches, 50-80 borderline,
    above that unreliable. We default to 70 and expose it as tunable.

    Returns a list of dicts:
        {
            "roll_number": str | None,   # None means "Unknown"
            "confidence": float,         # 0.0-1.0, higher is better
            "location": (x, y, w, h),
        }
    """
    if image_bgr is None:
        raise RecognitionError("No image data provided.")

    boxes = detect_faces(image_bgr)
    if not boxes:
        return []

    results = []
    has_trained_model = recognizer is not None and len(label_to_roll) > 0

    for box in boxes:
        match_result = {
            "roll_number": None,
            "confidence": 0.0,
            "location": tuple(int(v) for v in box),
        }

        if has_trained_model:
            face_crop = _prep_face_for_prediction(image_bgr, box)
            label_id, distance = recognizer.predict(face_crop)

            if distance <= max_distance and label_id in label_to_roll:
                match_result["roll_number"] = label_to_roll[label_id]
                # Convert LBPH distance (0=best, unbounded=worst) into an
                # intuitive 0-1 confidence score for the UI.
                match_result["confidence"] = round(
                    max(0.0, 1.0 - (distance / max_distance)), 4
                )

        results.append(match_result)

    return results


def recognize_best_match(image_bgr, recognizer, label_to_roll, max_distance=70.0):
    """
    Convenience wrapper for the common "single person checking in" case.
    Returns the single highest-confidence known match, or None if no
    known face is found in the frame.
    """
    matches = recognize_faces_in_image(image_bgr, recognizer, label_to_roll, max_distance=max_distance)
    known_matches = [m for m in matches if m["roll_number"] is not None]
    if not known_matches:
        return None
    return max(known_matches, key=lambda m: m["confidence"])
