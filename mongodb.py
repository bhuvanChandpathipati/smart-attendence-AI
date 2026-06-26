"""
mongodb.py
MongoDB connection management and collection accessors.

Uses a single shared MongoClient (pymongo manages pooling internally,
so we don't need to open/close per-request).
"""

import logging
from datetime import datetime, timezone

from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.errors import PyMongoError
from werkzeug.security import generate_password_hash

logger = logging.getLogger(__name__)

_client = None
_db = None


def init_db(app):
    """
    Initialize the MongoDB connection using the Flask app's config.
    Call this once at app startup. Creates indexes if they don't exist.
    """
    global _client, _db

    mongo_uri = app.config["MONGO_URI"]
    db_name = app.config["MONGO_DB_NAME"]

    try:
        _client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
        # Force a round-trip to confirm the connection is actually alive.
        _client.admin.command("ping")
        _db = _client[db_name]
        logger.info("Connected to MongoDB database '%s'", db_name)
    except PyMongoError as exc:
         logger.exception("MongoDB Connection Error")
         raise

    _create_indexes()
    _ensure_default_admin(app)
    return _db


def get_db():
    if _db is None:
        raise RuntimeError("Database not initialized. Call init_db(app) first.")
    return _db


def _create_indexes():
    db = get_db()

    # Users: unique login username
    db.users.create_index([("username", ASCENDING)], unique=True)

    # Students: unique roll/registration number; index by name for search
    db.students.create_index(
    [("roll_number", ASCENDING)],
    unique=True,
    partialFilterExpression={
        "roll_number": {"$exists": True}
    }
)
    db.students.create_index([("name", ASCENDING)])
    db.students.create_index([("department", ASCENDING)])

    # Attendance: composite index for the most common query pattern
    # (lookup by student + date range), plus a date index for reports.
    db.attendance.create_index([("student_roll", ASCENDING), ("timestamp", DESCENDING)])
    db.attendance.create_index([("date", ASCENDING)])
    db.attendance.create_index([("timestamp", DESCENDING)])

    logger.info("MongoDB indexes verified.")


def _ensure_default_admin(app):
    """
    Create a default admin account on first run ONLY if no users exist
    and bootstrap credentials are supplied via environment variables.
    This avoids shipping a hardcoded default password.
    """
    import os

    db = get_db()
    if db.users.count_documents({}) > 0:
        return

    admin_username = os.environ.get("DEFAULT_ADMIN_USERNAME")
    admin_password = os.environ.get("DEFAULT_ADMIN_PASSWORD")

    if not admin_username or not admin_password:
        logger.warning(
            "No users exist and DEFAULT_ADMIN_USERNAME/DEFAULT_ADMIN_PASSWORD "
            "are not set. Skipping admin bootstrap — create a user manually."
        )
        return

    db.users.insert_one({
        "username": admin_username,
        "password_hash": generate_password_hash(admin_password),
        "role": "admin",
        "created_at": datetime.now(timezone.utc),
    })
    logger.info("Bootstrapped default admin user '%s'.", admin_username)
