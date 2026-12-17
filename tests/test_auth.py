import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import auth


def use_temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "AUTH_DB", tmp_path / "auth_test.db")
    auth.init_auth_db()


def test_admin_bootstrap_and_login(tmp_path, monkeypatch):
    use_temp_db(tmp_path, monkeypatch)
    ok, _ = auth.create_initial_admin("rootadmin", "admin@example.test", "A-very-strong-test-password")
    assert ok
    assert auth.admin_exists()
    assert auth.authenticate_user("rootadmin", "A-very-strong-test-password")["role"] == "admin"
    assert auth.authenticate_user("rootadmin", "wrong-password") is None


def test_only_user_creation_from_dashboard(tmp_path, monkeypatch):
    use_temp_db(tmp_path, monkeypatch)
    assert auth.create_initial_admin("rootadmin", "admin@example.test", "A-very-strong-test-password")[0]
    assert auth.create_user("student01", "student@example.test", "Another-strong-password") [0]
    assert auth.create_user("admin2", "admin2@example.test", "Another-strong-password", role="admin")[0] is False
    assert auth.authenticate_user("student01", "Another-strong-password")["role"] == "user"


def test_lockout_after_failed_logins(tmp_path, monkeypatch):
    use_temp_db(tmp_path, monkeypatch)
    assert auth.create_initial_admin("rootadmin", "admin@example.test", "A-very-strong-test-password")[0]
    for _ in range(auth.MAX_FAILED_ATTEMPTS):
        assert auth.authenticate_user("rootadmin", "bad-password") is None
    assert auth.authenticate_user("rootadmin", "A-very-strong-test-password") is None


def test_cannot_deactivate_last_admin_or_self(tmp_path, monkeypatch):
    use_temp_db(tmp_path, monkeypatch)
    assert auth.create_initial_admin("rootadmin", "admin@example.test", "A-very-strong-test-password")[0]
    admin = auth.authenticate_user("rootadmin", "A-very-strong-test-password")
    ok, message = auth.set_user_active(admin["id"], False, admin["id"])
    assert not ok
    assert "own account" in message
