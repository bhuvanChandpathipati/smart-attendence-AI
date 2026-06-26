"""
config.py
Centralized configuration for SmartAttendanceAI.
All secrets and environment-specific values are loaded from environment
variables (via .env in development). Never hardcode secrets here.
"""

import os
from datetime import timedelta
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


def _require_env(name: str, default=None):
    """
    Fetch an environment variable. Raises at startup if a required
    production secret is missing, rather than silently running insecurely.
    """
    value = os.environ.get(name, default)
    if value is None:
        raise RuntimeError(
            f"Required environment variable '{name}' is not set. "
            f"Check your .env file or deployment config."
        )
    return value


class Config:
    """Base configuration shared across all environments."""

    # --- Flask core ---
    SECRET_KEY = _require_env("SECRET_KEY")
    FLASK_ENV = os.environ.get("FLASK_ENV", "production")
    DEBUG = False
    TESTING = False

    # --- Session / auth ---
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("SESSION_COOKIE_SECURE", "true").lower() == "true"
    PERMANENT_SESSION_LIFETIME = timedelta(
        hours=int(os.environ.get("SESSION_LIFETIME_HOURS", "8"))
    )

    # --- MongoDB ---
    MONGO_URI = _require_env("MONGO_URI")
    MONGO_DB_NAME = os.environ.get("MONGO_DB_NAME", "smart_attendance")

    # --- File storage / paths ---
    DATASET_DIR = os.path.join(BASE_DIR, "dataset")
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
    ENCODINGS_FILE = os.path.join(MODELS_DIR, "lbph_model.pkl")

    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH_MB", "16")) * 1024 * 1024
    ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg"}

    # --- Face recognition tuning (OpenCV LBPH) ---
    # LBPH predict() returns a distance where LOWER is a better match.
    # Faces with a distance above this cutoff are treated as "Unknown".
    # OpenCV's own guidance: <50 confident, 50-80 borderline, >80 unreliable.
    FACE_MATCH_MAX_DISTANCE = float(os.environ.get("FACE_MATCH_MAX_DISTANCE", "70"))
    MIN_PHOTOS_PER_STUDENT = int(os.environ.get("MIN_PHOTOS_PER_STUDENT", "8"))

    # --- Attendance rules ---
    # Minimum minutes between two recognitions before another attendance
    # record is logged for the same person on the same day.
    DUPLICATE_LOG_WINDOW_MINUTES = int(os.environ.get("DUPLICATE_LOG_WINDOW_MINUTES", "5"))

    # --- Rate limiting (login brute-force protection) ---
    LOGIN_ATTEMPT_LIMIT = int(os.environ.get("LOGIN_ATTEMPT_LIMIT", "5"))
    LOGIN_LOCKOUT_MINUTES = int(os.environ.get("LOGIN_LOCKOUT_MINUTES", "15"))


class DevelopmentConfig(Config):
    DEBUG = True
    FLASK_ENV = "development"
    SESSION_COOKIE_SECURE = False


class ProductionConfig(Config):
    DEBUG = False
    FLASK_ENV = "production"


class TestingConfig(Config):
    TESTING = True
    DEBUG = True
    SESSION_COOKIE_SECURE = False
    MONGO_DB_NAME = os.environ.get("MONGO_DB_NAME", "smart_attendance") + "_test"


def get_config():
    env = os.environ.get("FLASK_ENV", "production").lower()
    if env == "development":
        return DevelopmentConfig
    if env == "testing":
        return TestingConfig
    return ProductionConfig
