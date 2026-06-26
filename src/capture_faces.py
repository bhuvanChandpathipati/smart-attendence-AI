"""
src/capture_faces.py
Handles capturing and validating face images for a student, either from
an uploaded image file or a webcam frame (base64 from the browser).

Uses OpenCV's Haar cascade classifier for face detection — no dlib/C++
build step required, since OpenCV ships prebuilt wheels.

This module does NOT talk to MongoDB directly — it only handles image
I/O and face-presence validation. app.py wires it into the request flow.
"""

import base64
import logging
import os
import re

import cv2
import numpy as np

logger = logging.getLogger(__name__)

DATA_URL_PATTERN = re.compile(r"^data:image/\w+;base64,")

# OpenCV ships this cascade file inside its own package data — no
# separate download needed.
_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_face_cascade = cv2.CascadeClassifier(_CASCADE_PATH)


class FaceCaptureError(Exception):
    """Raised when a captured image doesn't contain a usable face."""


def decode_base64_image(data_url):
    """
    Decode a base64 data-URL (as sent by a <canvas>/webcam capture in the
    browser) into an OpenCV BGR image array.
    """
    try:
        encoded = DATA_URL_PATTERN.sub("", data_url)
        binary = base64.b64decode(encoded)
        np_arr = np.frombuffer(binary, dtype=np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None:
            raise FaceCaptureError("Could not decode the captured image.")
        return image
    except Exception as exc:
        raise FaceCaptureError(f"Invalid image data: {exc}") from exc


def detect_faces(image_bgr):
    """
    Run Haar cascade face detection on a BGR image.
    Returns a list of (x, y, w, h) boxes.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = _face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=6,
        minSize=(80, 80),
    )
    return list(faces)


def validate_single_face(image_bgr):
    """
    Confirm the image contains exactly one clearly detectable face.
    Returns the face box (x, y, w, h) on success.

    Raises FaceCaptureError if zero or multiple faces are found, since
    ambiguous capture data corrupts the training set silently otherwise.
    """
    faces = detect_faces(image_bgr)

    if len(faces) == 0:
        raise FaceCaptureError("No face detected in the image. Try better lighting.")
    if len(faces) > 1:
        raise FaceCaptureError(
            f"Detected {len(faces)} faces — please capture one person at a time."
        )
    return faces[0]


def save_face_image(image_bgr, save_dir, index):
    """Save a validated face image to disk under the student's folder."""
    os.makedirs(save_dir, exist_ok=True)
    filename = f"img_{index:03d}.jpg"
    filepath = os.path.join(save_dir, filename)
    cv2.imwrite(filepath, image_bgr)
    return filepath


def capture_from_upload(file_storage, save_dir, index):
    """
    Validate and save an uploaded image file (werkzeug FileStorage).
    Returns the saved filepath.
    """
    np_arr = np.frombuffer(file_storage.read(), dtype=np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise FaceCaptureError("Uploaded file is not a valid image.")

    validate_single_face(image)
    return save_face_image(image, save_dir, index)


def capture_from_webcam_frame(data_url, save_dir, index):
    """
    Validate and save a single webcam frame sent from the browser as a
    base64 data URL. Returns the saved filepath.
    """
    image = decode_base64_image(data_url)
    validate_single_face(image)
    return save_face_image(image, save_dir, index)


def count_existing_photos(save_dir):
    if not os.path.isdir(save_dir):
        return 0
    return len([
        f for f in os.listdir(save_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
