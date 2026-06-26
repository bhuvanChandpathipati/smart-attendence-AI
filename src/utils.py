"""
src/utils.py
Shared helper functions used across the app: file validation, image
handling, date helpers, and small formatting utilities.
"""

import os
import uuid
from datetime import datetime, timezone
from functools import wraps

from flask import session, redirect, url_for, flash, current_app


def allowed_file(filename, allowed_extensions):
    """Check a filename has an extension in the allowed set."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in allowed_extensions
    )


def secure_unique_filename(original_filename):
    """
    Generate a collision-proof filename while preserving the original
    extension. Prevents path traversal and overwrite issues.
    """
    ext = ""
    if "." in original_filename:
        ext = original_filename.rsplit(".", 1)[1].lower()
    unique_name = uuid.uuid4().hex
    return f"{unique_name}.{ext}" if ext else unique_name


def today_str():
    """Return today's date as YYYY-MM-DD (UTC)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def now_utc():
    return datetime.now(timezone.utc)


def login_required(view_func):
    """Redirect to login if no authenticated user is in session."""
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)
    return wrapped


def admin_required(view_func):
    """Restrict a view to users with the 'admin' role."""
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        if session.get("role") != "admin":
            flash("You don't have permission to access that page.", "danger")
            return redirect(url_for("dashboard"))
        return view_func(*args, **kwargs)
    return wrapped


def student_dataset_path(roll_number):
    """Per-student folder where raw face-capture images are stored."""
    path = os.path.join(current_app.config["DATASET_DIR"], roll_number)
    os.makedirs(path, exist_ok=True)
    return path


def calculate_attendance_percentage(present_count, total_sessions):
    if total_sessions == 0:
        return 0.0
    return round((present_count / total_sessions) * 100, 2)
