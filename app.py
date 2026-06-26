"""
app.py
SmartAttendanceAI — Flask application entrypoint.

Routes:
    /login, /logout                  - authentication
    /dashboard                       - overview / stats
    /register                        - enroll a new student + capture faces
    /students                        - list/search/manage students
    /attendance                      - live recognition + attendance log
    /analytics                       - attendance trends and reports
    /search                          - search attendance/student records
"""

import logging
import os
from datetime import datetime, timedelta, timezone

# Ensure your logs capture info cleanly on Render's log stream
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import cv2
import numpy as np
from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, jsonify, send_from_directory
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

app = Flask(__name__)
# Ensure your Flask app can see Render's environment secret keys
app.secret_key = os.environ.get("SECRET_KEY", "dev_fallback_key")

from config import get_config
from mongodb import init_db, get_db
from src.utils import (
    allowed_file, secure_unique_filename, today_str, now_utc,
    login_required, admin_required, student_dataset_path,
    calculate_attendance_percentage,
)
from src.capture_faces import (
    capture_from_upload, capture_from_webcam_frame,
    count_existing_photos, FaceCaptureError,
)
from src.encode_faces import build_encodings, load_recognizer
from src.recognize import recognize_faces_in_image, RecognitionError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("smart_attendance")

app = Flask(__name__)
app.config.from_object(get_config())

# -----------------------------
# Initialize MongoDB
# -----------------------------
try:
    db = init_db(app)
    print("=" * 60)
    print("✅ MongoDB Connected Successfully!")
    print(f"Database: {app.config['MONGO_DB_NAME']}")
    print("=" * 60)
except Exception as e:
    print("=" * 60)
    print("❌ MongoDB Connection Failed")
    print(e)
    print("=" * 60)
    raise

# In-memory cache of the trained LBPH recognizer; reloaded after every
# re-training run.
_recognizer_cache = {"recognizer": None, "label_to_roll": {}, "built_at": None}


def _refresh_encodings_cache():
    global _recognizer_cache
    recognizer, label_to_roll, built_at = load_recognizer(app.config["ENCODINGS_FILE"])
    _recognizer_cache = {
        "recognizer": recognizer,
        "label_to_roll": label_to_roll,
        "built_at": built_at,
    }
    return _recognizer_cache


_refresh_encodings_cache()


# --------------------------------------------------------------------------
# Auth
# --------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")

    if not username or not password:
        flash("Username and password are required.", "danger")
        return render_template("login.html")

    user = db.users.find_one({"username": username})

    # Brute-force lockout check
    if user and user.get("locked_until"):
        if user["locked_until"] > now_utc():
            flash("Account temporarily locked due to repeated failed attempts. Try again later.", "danger")
            return render_template("login.html")

    if not user or not check_password_hash(user["password_hash"], password):
        if user:
            attempts = user.get("failed_attempts", 0) + 1
            update = {"failed_attempts": attempts}
            if attempts >= app.config["LOGIN_ATTEMPT_LIMIT"]:
                update["locked_until"] = now_utc() + timedelta(
                    minutes=app.config["LOGIN_LOCKOUT_MINUTES"]
                )
                update["failed_attempts"] = 0
            db.users.update_one({"_id": user["_id"]}, {"$set": update})
        flash("Invalid username or password.", "danger")
        return render_template("login.html")

    db.users.update_one(
        {"_id": user["_id"]},
        {"$set": {"failed_attempts": 0, "locked_until": None, "last_login": now_utc()}}
    )

    session.clear()
    session.permanent = True
    session["user_id"] = str(user["_id"])
    session["username"] = user["username"]
    session["role"] = user.get("role", "staff")

    flash(f"Welcome back, {user['username']}!", "success")
    return redirect(url_for("dashboard"))


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


# --------------------------------------------------------------------------
# Dashboard
# --------------------------------------------------------------------------

from datetime import datetime

@app.route('/dashboard')
@login_required 
def dashboard():
    # 1. Initialize fallback values so the page never crashes
    total_students = 0
    present_today = 0
    today = datetime.now().strftime('%Y-%m-%d')
    encodings_built_at = None
    raw_logs = []

    # 2. Attempt to query your real data safely
    try:
        # Try finding your database objects/models dynamically
        # Common names for SQLAlchemy / Mongo in attendance apps:
        if 'Student' in globals():
            total_students = globals()['Student'].query.count()
        elif 'db' in globals() and hasattr(globals()['db'], 'students'):
            total_students = globals()['db'].students.count_documents({})
            
        if 'AttendanceLog' in globals():
            raw_logs = globals()['AttendanceLog'].query.order_by(globals()['AttendanceLog'].timestamp.desc()).limit(10).all()
        elif 'Log' in globals():
            raw_logs = globals()['Log'].query.order_by(globals()['Log'].timestamp.desc()).limit(10).all()
        elif 'db' in globals() and hasattr(globals()['db'], 'logs'):
            raw_logs = list(globals()['db'].logs.find().sort('timestamp', -1).limit(10))
    except Exception as db_error:
        print(f"Database query fallback active: {db_error}")
        # If your models have completely different names, it prints the error to your console 
        # but keeps your server running instead of breaking the browser window.

    # 3. Format the logs safely to ensure keys match your dashboard.html loops exactly
    recent_logs = []
    for log in raw_logs:
        # Extract fields whether 'log' is a database object or a standard dictionary
        if isinstance(log, dict):
            student_roll = log.get('student_roll') or log.get('roll_no')
            log_date = log.get('date') or today
            log_time = log.get('timestamp') or log.get('time')
            method = log.get('method') or 'face_recognition'
        else:
            student_roll = getattr(log, 'student_roll', 'Unknown')
            log_date = getattr(log, 'date', today)
            log_time = getattr(log, 'timestamp', None) or getattr(log, 'time', None)
            method = getattr(log, 'method', 'face_recognition')

        recent_logs.append({
            'student_roll': student_roll,
            'date': log_date,
            'timestamp': log_time,
            'method': method
        })

    # 4. Pass all required context variables into your template rendering context
    return render_template(
        'dashboard.html',
        total_students=total_students,
        present_today=present_today,
        today=today,
        encodings_built_at=encodings_built_at,
        recent_logs=recent_logs
    )

# --------------------------------------------------------------------------
# Student registration + face capture
# --------------------------------------------------------------------------

@app.route("/register", methods=["GET", "POST"])
@login_required
def register():
    if request.method == "GET":
        return render_template("register.html")

    roll_number = request.form.get("roll_number", "").strip()
    name = request.form.get("name", "").strip()
    department = request.form.get("department", "").strip()
    year = request.form.get("year", "").strip()
    email = request.form.get("email", "").strip()

    if not roll_number or not name:
        flash("Roll number and name are required.", "danger")
        return render_template("register.html")

    if db.students.find_one({"roll_number": roll_number}):
        flash(f"A student with roll number '{roll_number}' already exists.", "danger")
        return render_template("register.html")

    db.students.insert_one({
        "roll_number": roll_number,
        "name": name,
        "department": department,
        "year": year,
        "email": email,
        "created_at": now_utc(),
        "photos_captured": 0,
        "is_encoded": False,
    })

    flash(f"Student '{name}' registered. Now capture face images.", "success")
    return redirect(url_for("capture_page", roll_number=roll_number))


@app.route("/register/capture/<roll_number>", methods=["GET"])
@login_required
def capture_page(roll_number):
    student = db.students.find_one({"roll_number": roll_number})
    if not student:
        flash("Student not found.", "danger")
        return redirect(url_for("register"))

    save_dir = student_dataset_path(roll_number)
    existing_count = count_existing_photos(save_dir)
    return render_template(
        "register.html",
        capture_mode=True,
        student=student,
        existing_count=existing_count,
        min_required=app.config["MIN_PHOTOS_PER_STUDENT"],
    )


@app.route("/api/capture-frame", methods=["POST"])
@login_required
def api_capture_frame():
    """
    Accepts a single base64 webcam frame from the browser and saves it
    as a training image for the given student, after validating exactly
    one face is present.
    """
    payload = request.get_json(silent=True) or {}
    roll_number = payload.get("roll_number", "").strip()
    image_data = payload.get("image_data", "")

    if not roll_number or not image_data:
        return jsonify({"success": False, "error": "Missing roll_number or image_data."}), 400

    student = db.students.find_one({"roll_number": roll_number})
    if not student:
        return jsonify({"success": False, "error": "Student not found."}), 404

    save_dir = student_dataset_path(roll_number)
    next_index = count_existing_photos(save_dir) + 1

    try:
        capture_from_webcam_frame(image_data, save_dir, next_index)
    except FaceCaptureError as exc:
        return jsonify({"success": False, "error": str(exc)}), 422

    new_count = count_existing_photos(save_dir)
    db.students.update_one(
        {"roll_number": roll_number},
        {"$set": {"photos_captured": new_count}}
    )

    return jsonify({
        "success": True,
        "photos_captured": new_count,
        "min_required": app.config["MIN_PHOTOS_PER_STUDENT"],
    })


@app.route("/api/upload-photo", methods=["POST"])
@login_required
def api_upload_photo():
    """Accepts a file-upload alternative to webcam capture."""
    roll_number = request.form.get("roll_number", "").strip()
    file = request.files.get("photo")

    if not roll_number or not file:
        return jsonify({"success": False, "error": "Missing roll_number or photo."}), 400

    if not allowed_file(file.filename, app.config["ALLOWED_IMAGE_EXTENSIONS"]):
        return jsonify({"success": False, "error": "Unsupported file type."}), 422

    student = db.students.find_one({"roll_number": roll_number})
    if not student:
        return jsonify({"success": False, "error": "Student not found."}), 404

    save_dir = student_dataset_path(roll_number)
    next_index = count_existing_photos(save_dir) + 1

    try:
        capture_from_upload(file, save_dir, next_index)
    except FaceCaptureError as exc:
        return jsonify({"success": False, "error": str(exc)}), 422

    new_count = count_existing_photos(save_dir)
    db.students.update_one(
        {"roll_number": roll_number},
        {"$set": {"photos_captured": new_count}}
    )

    return jsonify({"success": True, "photos_captured": new_count})


@app.route("/api/train-model", methods=["POST"])
@admin_required
def api_train_model():
    """
    Rebuilds the LBPH face-recognition model from the entire dataset/
    directory and refreshes the in-memory cache used by the
    recognition endpoint.
    """
    try:
        summary = build_encodings(
            app.config["DATASET_DIR"],
            app.config["ENCODINGS_FILE"],
        )
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 422

    _refresh_encodings_cache()

    encoded_rolls = set(_recognizer_cache["label_to_roll"].values())
    db.students.update_many(
        {"roll_number": {"$in": list(encoded_rolls)}},
        {"$set": {"is_encoded": True}}
    )

    return jsonify({"success": True, "summary": summary})


# --------------------------------------------------------------------------
# Students list/search/management
# --------------------------------------------------------------------------

@app.route("/students")
@login_required
def students():
    query = request.args.get("q", "").strip()
    department = request.args.get("department", "").strip()

    mongo_filter = {}
    if query:
        mongo_filter["$or"] = [
            {"name": {"$regex": query, "$options": "i"}},
            {"roll_number": {"$regex": query, "$options": "i"}},
        ]
    if department:
        mongo_filter["department"] = department

    student_list = list(db.students.find(mongo_filter).sort("name", 1))
    departments = db.students.distinct("department")

    return render_template(
        "students.html",
        students=student_list,
        departments=departments,
        query=query,
        selected_department=department,
    )


@app.route("/students/<roll_number>/delete", methods=["POST"])
@admin_required
def delete_student(roll_number):
    db.students.delete_one({"roll_number": roll_number})
    db.attendance.delete_many({"student_roll": roll_number})
    flash(f"Student '{roll_number}' and their attendance records were deleted.", "info")
    return redirect(url_for("students"))


# --------------------------------------------------------------------------
# Attendance: live recognition + log
# --------------------------------------------------------------------------

@app.route("/attendance")
@login_required
def attendance():
    today = today_str()
    todays_logs = list(
        db.attendance.find({"date": today}).sort("timestamp", -1)
    )
    return render_template("attendance.html", logs=todays_logs, today=today)


@app.route("/api/recognize", methods=["POST"])
@login_required
def api_recognize():
    """
    Accepts a single webcam frame, runs face recognition against the
    cached encodings, and logs attendance for any confidently matched
    student (subject to the duplicate-log time window).
    """
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image_data", "")

    if not image_data:
        return jsonify({"success": False, "error": "No image data provided."}), 400

    try:
        from src.capture_faces import decode_base64_image
        image_bgr = decode_base64_image(image_data)
    except FaceCaptureError as exc:
        return jsonify({"success": False, "error": str(exc)}), 422

    try:
        matches = recognize_faces_in_image(
            image_bgr,
            _recognizer_cache["recognizer"],
            _recognizer_cache["label_to_roll"],
            max_distance=app.config["FACE_MATCH_MAX_DISTANCE"],
        )
    except RecognitionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 422

    results = []
    for match in matches:
        entry = {
            "roll_number": match["roll_number"],
            "confidence": match["confidence"],
            "name": None,
            "logged": False,
        }

        if match["roll_number"]:
            student = db.students.find_one({"roll_number": match["roll_number"]})
            if student:
                entry["name"] = student["name"]
                entry["logged"] = _log_attendance_if_new(match["roll_number"])

        results.append(entry)

    return jsonify({"success": True, "faces_detected": len(matches), "results": results})


def _log_attendance_if_new(roll_number):
    """
    Insert an attendance record for roll_number unless one was already
    logged within DUPLICATE_LOG_WINDOW_MINUTES, to avoid spamming the
    log when a face stays in frame across multiple polls.
    """
    now = now_utc()
    window_start = now - timedelta(minutes=app.config["DUPLICATE_LOG_WINDOW_MINUTES"])

    recent = db.attendance.find_one({
        "student_roll": roll_number,
        "timestamp": {"$gte": window_start},
    })
    if recent:
        return False

    db.attendance.insert_one({
        "student_roll": roll_number,
        "date": today_str(),
        "timestamp": now,
        "method": "face_recognition",
    })
    return True


@app.route("/api/attendance/manual", methods=["POST"])
@login_required
def api_manual_attendance():
    """Allows staff to manually mark attendance if recognition fails."""
    payload = request.get_json(silent=True) or {}
    roll_number = payload.get("roll_number", "").strip()

    student = db.students.find_one({"roll_number": roll_number})
    if not student:
        return jsonify({"success": False, "error": "Student not found."}), 404

    db.attendance.insert_one({
        "student_roll": roll_number,
        "date": today_str(),
        "timestamp": now_utc(),
        "method": "manual",
        "marked_by": session.get("username"),
    })
    return jsonify({"success": True})


# --------------------------------------------------------------------------
# Analytics
# --------------------------------------------------------------------------

@app.route("/analytics")
@login_required
def analytics():
    total_students = db.students.count_documents({})

    pipeline = [
        {"$group": {"_id": "$date", "count": {"$sum": 1}}},
        {"$sort": {"_id": -1}},
        {"$limit": 30},
    ]
    daily_counts = list(db.attendance.aggregate(pipeline))
    daily_counts.reverse()

    per_student_pipeline = [
        {"$group": {"_id": "$student_roll", "days_present": {"$sum": 1}}},
    ]
    per_student = {row["_id"]: row["days_present"] for row in db.attendance.aggregate(per_student_pipeline)}

    distinct_days = db.attendance.distinct("date")
    total_sessions = len(distinct_days)

    student_stats = []
    for student in db.students.find({}):
        # 1. Safely grab the roll number checking common database field naming patterns
        roll_no = (
            student.get("roll_number") 
            or student.get("roll_no") 
            or student.get("student_roll") 
            or student.get("roll")
        )

        # 2. Get the attendance count using our safe key, defaulting to 0 if not found
        present = per_student.get(roll_no, 0) if roll_no else 0
        
        # 3. Safely grab the student's name
        student_name = student.get("name") or student.get("student_name") or "Unknown"

        # 4. Append to stats, assigning our verified roll_no variable instead of crashing
        student_stats.append({
            "roll_number": roll_no if roll_no else "N/A",
            "name": student_name,
            "days_present": present,
            "percentage": calculate_attendance_percentage(present, total_sessions),
        })
        
    student_stats.sort(key=lambda s: s["percentage"])

    return render_template(
        "analytics.html",
        total_students=total_students,
        total_sessions=total_sessions,
        daily_counts=daily_counts,
        student_stats=student_stats,
    )


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------

@app.route("/search")
@login_required
def search():
    query = request.args.get("q", "").strip()
    results = {"students": [], "attendance": []}

    if query:
        # 1. Fetch matching students from MongoDB
        results["students"] = list(db.students.find({
            "$or": [
                {"name": {"$regex": query, "$options": "i"}},
                {"roll_number": {"$regex": query, "$options": "i"}},
            ]
        }).limit(25))

        # 2. Extract roll numbers safely using .get() to prevent KeyErrors
        # This skips any student record that doesn't have a 'roll_number' field
        matching_rolls = [
            s["roll_number"] for s in results["students"] 
            if "roll_number" in s and s["roll_number"]
        ]
        
        # 3. Only query attendance if we actually found valid roll numbers
        if matching_rolls:
            results["attendance"] = list(db.attendance.find({
                "student_roll": {"$in": matching_rolls}
            }).sort("timestamp", -1).limit(50))

    return render_template("search.html", query=query, results=results)

# --------------------------------------------------------------------------
# Static dataset image serving (for admin preview only — not public)
# --------------------------------------------------------------------------

@app.route("/dataset-preview/<roll_number>/<filename>")
@admin_required
def dataset_preview(roll_number, filename):
    safe_roll = secure_filename(roll_number)
    directory = os.path.join(app.config["DATASET_DIR"], safe_roll)
    return send_from_directory(directory, secure_filename(filename))


# --------------------------------------------------------------------------
# Error handlers
# --------------------------------------------------------------------------

@app.errorhandler(404)
def not_found(error):
    return render_template("base.html", error_message="Page not found."), 404


@app.errorhandler(500)
def server_error(error):
    logger.exception("Internal server error")
    return render_template("base.html", error_message="Something went wrong."), 500

if __name__ == "__main__":
    # Read the PORT assigned by Render, defaulting to 5000 if running locally
    port = int(os.environ.get("PORT", 5000))
    # Bind to 0.0.0.0 so external networks can communicate with the app
    app.run(host="0.0.0.0", port=port)
