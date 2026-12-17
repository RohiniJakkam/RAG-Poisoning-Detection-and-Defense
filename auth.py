"""SQLite-backed authentication for the RAG Poisoning Detection application.

Passwords are stored as PBKDF2-HMAC-SHA256 hashes with per-user random salts.
The first administrator is provisioned out-of-band with create_admin.py.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent
AUTH_DB = Path(os.getenv("AUTH_DB_PATH", str(ROOT / "auth.db"))).expanduser()
ITERATIONS = 310_000
SALT_BYTES = 16
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_SECONDS = 15 * 60


def get_connection() -> sqlite3.Connection:
    AUTH_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(AUTH_DB), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_auth_db() -> None:
    with get_connection() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE COLLATE NOCASE,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('admin','user')),
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS login_attempts (
            username TEXT PRIMARY KEY COLLATE NOCASE,
            failed_count INTEGER NOT NULL DEFAULT 0,
            locked_until REAL NOT NULL DEFAULT 0
        )""")
        conn.commit()


def admin_exists() -> bool:
    init_auth_db()
    with get_connection() as conn:
        return conn.execute("SELECT 1 FROM users WHERE role='admin' LIMIT 1").fetchone() is not None


def _password_hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS).hex()


def _validate_account(username: str, email: str, password: str) -> Optional[str]:
    if not username or not email or not password:
        return "All fields are required."
    if len(username) < 3 or len(username) > 40 or not re.fullmatch(r"[A-Za-z0-9_.-]+", username):
        return "Username must be 3–40 characters and use letters, numbers, dot, underscore or hyphen."
    if len(email) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
        return "Enter a valid email address."
    if len(password) < 12:
        return "Password must contain at least 12 characters."
    if len(password) > 256:
        return "Password is too long."
    return None


def create_user(username: str, email: str, password: str, role: str = "user") -> tuple[bool, str]:
    """Create a normal account. Admin creation is intentionally reserved for CLI bootstrap."""
    init_auth_db()
    username, email = username.strip(), email.strip().lower()
    error = _validate_account(username, email, password)
    if error:
        return False, error
    if role != "user":
        return False, "Only the secure bootstrap command can create administrator accounts."
    salt = secrets.token_bytes(SALT_BYTES)
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO users(username,email,password_hash,salt,role,created_at) VALUES(?,?,?,?,?,?)",
                (username, email, _password_hash(password, salt), salt.hex(), "user",
                 datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
        return True, "User account created successfully."
    except sqlite3.IntegrityError:
        return False, "That username or email address is already registered."


def create_initial_admin(username: str, email: str, password: str) -> tuple[bool, str]:
    init_auth_db()
    error = _validate_account(username.strip(), email.strip().lower(), password)
    if error:
        return False, error
    salt = secrets.token_bytes(SALT_BYTES)
    try:
        with get_connection() as conn:
            if conn.execute("SELECT 1 FROM users WHERE role='admin' LIMIT 1").fetchone():
                return False, "An administrator account already exists."
            conn.execute(
                "INSERT INTO users(username,email,password_hash,salt,role,created_at) VALUES(?,?,?,?,?,?)",
                (username.strip(), email.strip().lower(), _password_hash(password, salt), salt.hex(), "admin",
                 datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
        return True, "Initial administrator created successfully."
    except sqlite3.IntegrityError:
        return False, "That username or email address is already registered."


def _record_failure(username: str) -> None:
    now = time.time()
    with get_connection() as conn:
        row = conn.execute("SELECT failed_count FROM login_attempts WHERE username=?", (username,)).fetchone()
        count = (row["failed_count"] if row else 0) + 1
        locked_until = now + LOCKOUT_SECONDS if count >= MAX_FAILED_ATTEMPTS else 0
        conn.execute(
            "INSERT INTO login_attempts(username,failed_count,locked_until) VALUES(?,?,?) "
            "ON CONFLICT(username) DO UPDATE SET failed_count=excluded.failed_count, locked_until=excluded.locked_until",
            (username, count, locked_until),
        )
        conn.commit()


def authenticate_user(username: str, password: str) -> Optional[dict]:
    init_auth_db()
    username = username.strip()
    if not username or not password:
        return None
    now = time.time()
    with get_connection() as conn:
        attempt = conn.execute("SELECT failed_count,locked_until FROM login_attempts WHERE username=?", (username,)).fetchone()
        if attempt and attempt["locked_until"] > now:
            return None
        row = conn.execute(
            "SELECT id,username,email,password_hash,salt,role,is_active FROM users WHERE username=?",
            (username,),
        ).fetchone()
        if row is None or not row["is_active"]:
            _record_failure(username)
            return None
        candidate = _password_hash(password, bytes.fromhex(row["salt"]))
        if not hmac.compare_digest(candidate, row["password_hash"]):
            _record_failure(username)
            return None
        conn.execute("DELETE FROM login_attempts WHERE username=?", (username,))
        conn.commit()
    return {"id": row["id"], "username": row["username"], "email": row["email"], "role": row["role"]}



def get_user_by_id(user_id: int) -> Optional[dict]:
    """Fetch the current active account record for session revalidation."""
    init_auth_db()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id,username,email,role,is_active FROM users WHERE id=?",
            (user_id,),
        ).fetchone()
    if row is None or not row["is_active"]:
        return None
    return {"id": row["id"], "username": row["username"], "email": row["email"], "role": row["role"]}


def list_users() -> list[dict]:
    init_auth_db()
    with get_connection() as conn:
        rows = conn.execute("SELECT id,username,email,role,is_active,created_at FROM users ORDER BY id").fetchall()
    return [dict(row) for row in rows]


def set_user_active(user_id: int, active: bool, actor_id: int) -> tuple[bool, str]:
    init_auth_db()
    with get_connection() as conn:
        target = conn.execute("SELECT id,role,is_active FROM users WHERE id=?", (user_id,)).fetchone()
        if target is None:
            return False, "Account not found."
        if int(user_id) == int(actor_id) and not active:
            return False, "You cannot deactivate your own account."
        if target["role"] == "admin" and not active:
            admins = conn.execute("SELECT COUNT(*) AS n FROM users WHERE role='admin' AND is_active=1").fetchone()["n"]
            if admins <= 1:
                return False, "The last active administrator cannot be deactivated."
        conn.execute("UPDATE users SET is_active=? WHERE id=?", (1 if active else 0, user_id))
        conn.commit()
    return True, "Account status updated."
