# SmartAttendanceAI

Face-recognition-based attendance system built with Flask, MongoDB, and
OpenCV (Haar cascades + LBPH). Designed for classroom/lab attendance:
enroll students with a few face photos, train a recognition model, then run
live webcam attendance that logs check-ins automatically.

This project deliberately uses OpenCV's classical face recognizer (LBPH)
instead of the dlib-based `face_recognition` library. OpenCV ships prebuilt
wheels for every platform, so there's no C++ compiler / `cmake` toolchain to
install — at the cost of somewhat lower accuracy than a deep-learning-based
approach, especially across varied lighting, angles, and expressions. See
"Accuracy tradeoffs" below.

## Features

- **Secure staff login** — hashed passwords, account lockout after repeated
  failed attempts, session-based auth.
- **Student enrollment** — register students and capture face images via
  webcam or file upload, with automatic validation (rejects frames with zero
  or multiple faces).
- **Face recognition pipeline** — OpenCV Haar cascades for face detection,
  LBPH (Local Binary Patterns Histograms) for matching, persisted to
  `models/lbph_model.yml` + `models/lbph_model_labels.pkl`.
- **Live recognition** — webcam-based polling loop that matches faces against
  the trained model and logs attendance, with a duplicate-check window to
  avoid double-logging the same person.
- **Manual override** — staff can manually mark attendance if recognition
  fails (poor lighting, camera issues, etc).
- **Analytics** — daily check-in trends and per-student attendance
  percentage, sorted to surface low-attendance students first.
- **Search** — quick lookup of students and their attendance history.

## Project structure

```
SmartAttendanceAI/
├── app.py                 # Flask app + all routes
├── config.py               # Environment-based configuration
├── mongodb.py               # DB connection, indexes, admin bootstrap
├── requirements.txt
├── .env.example             # Copy to .env and fill in
├── .gitignore
├── Procfile                 # gunicorn entrypoint for deployment
├── dataset/                  # Raw face images, one folder per roll number
├── models/                   # lbph_model.yml + label map (generated, not committed)
├── uploads/                  # Scratch space for misc uploads
├── src/
│   ├── capture_faces.py      # Webcam/upload frame validation + saving (Haar cascade)
│   ├── encode_faces.py       # Trains & persists the LBPH model
│   ├── recognize.py          # Matches a frame against the trained model
│   └── utils.py              # Auth decorators, file helpers, date helpers
├── templates/                 # Jinja2 templates (dark, instrument-panel UI)
└── static/css/style.css       # Design system
```

## Setup

### 1. Prerequisites

- Python 3.10+
- MongoDB (local instance or MongoDB Atlas)

That's it — no C++ compiler, no `cmake`. `opencv-contrib-python` ships
prebuilt binary wheels for Windows, macOS, and Linux.

### 2. Install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and set, at minimum:

- `SECRET_KEY` — a long random string (`python -c "import secrets; print(secrets.token_hex(32))"`)
- `MONGO_URI` — your MongoDB connection string
- `DEFAULT_ADMIN_USERNAME` / `DEFAULT_ADMIN_PASSWORD` — bootstraps the first
  admin account on first run only (skip or change after first login)

### 4. Run

```bash
python app.py
```

Visit `http://localhost:5000`, log in with your bootstrap admin credentials.

## Usage flow

1. **Register** a student (roll number, name, department).
2. You'll be taken to the **capture** page — use the webcam to capture at
   least `MIN_PHOTOS_PER_STUDENT` (default 8) clear, single-face photos from
   varied angles and lighting. LBPH benefits more from sample variety than
   raw photo count.
3. Repeat for all students.
4. From the **Students** page, click **Train model** (admin only) — this
   retrains the LBPH model from the full dataset.
5. Go to **Live Attendance**, click **Start scanning** — the camera polls
   every 2 seconds, matches faces, and logs attendance automatically.
6. Check **Analytics** for trends and per-student attendance percentages, or
   **Search** to look up a specific student's history.

## Accuracy tradeoffs (read this)

LBPH is a classical (non-deep-learning) face recognizer. Compared to a
dlib/deep-learning approach, expect:

- **More sensitivity to lighting.** Capture photos under the same lighting
  conditions attendance will actually run in, if possible.
- **More sensitivity to angle and expression.** Capture straight-on, slight
  left, slight right, and a couple of natural expressions per student.
- **Smaller class sizes work better.** LBPH's accuracy degrades faster than
  deep methods as the number of enrolled students grows. It works well for
  a single classroom/lab roster; expect more false matches at large scale
  (e.g. whole-college-wide enrollment).
- **Tune `FACE_MATCH_MAX_DISTANCE`** in `.env` if you're getting too many
  "Unknown" results (raise it) or too many wrong matches (lower it). OpenCV's
  own guidance: distances under ~50 are confident matches, 50–80 borderline,
  above that unreliable. Default here is `70`.

If accuracy becomes a real blocker later, the `src/` modules are written as
a clean swap point — `capture_faces.py`, `encode_faces.py`, and
`recognize.py` could be re-implemented against `face_recognition`/dlib or a
cloud face API without touching `app.py`'s routes, provided the same
function signatures are kept.

## Security notes for production deployment

- Set `SESSION_COOKIE_SECURE=true` and serve over HTTPS only.
- Use a strong, unique `SECRET_KEY` — never reuse the development value.
- Restrict MongoDB network access (IP allowlist / VPC) and use a
  least-privilege database user.
- Rotate `DEFAULT_ADMIN_PASSWORD` immediately after first login, or remove
  the bootstrap env vars after the first admin account is created.
- Face image data (`dataset/`) and the trained model (`models/*.yml`,
  `models/*.pkl`) are biometric data — treat with the same care as other
  PII. They are gitignored by default; do not commit them or back them up
  to public storage.
- Consider adding an HTTPS-only reverse proxy (nginx) and a process manager
  in front of `gunicorn` for real deployments — see `Procfile` for the basic
  gunicorn command.

## Tuning recognition accuracy

In `.env`:

- `FACE_MATCH_MAX_DISTANCE` (default `70`) — LBPH match cutoff. Lower =
  stricter (fewer false positives, more "Unknown" results). Higher = looser
  (fewer "Unknown" results, more risk of wrong matches).
- `MIN_PHOTOS_PER_STUDENT` (default `8`) — more varied photos per student
  generally improves match robustness across lighting/angle changes.

## Deployment

```bash
git push heroku main
heroku config:set SECRET_KEY=... MONGO_URI=... DEFAULT_ADMIN_USERNAME=... DEFAULT_ADMIN_PASSWORD=...
```

The `Procfile` runs the app via `gunicorn`. Because this project uses only
`opencv-contrib-python` (no dlib), it deploys cleanly on standard buildpack
platforms (Heroku, Railway, Render) without needing a custom buildpack or
Docker image for native compilation.
