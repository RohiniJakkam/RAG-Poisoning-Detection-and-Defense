"""Secure one-time CLI bootstrap for the first administrator account."""
import getpass

from auth import admin_exists, create_initial_admin, init_auth_db


def main():
    init_auth_db()
    if admin_exists():
        print("An administrator already exists. No changes made.")
        return
    print("Create the first RAG application administrator.")
    username = input("Admin username: ").strip()
    email = input("Admin email: ").strip()
    password = getpass.getpass("Admin password (minimum 12 characters): ")
    confirm = getpass.getpass("Confirm password: ")
    if password != confirm:
        raise SystemExit("Passwords do not match.")
    ok, message = create_initial_admin(username, email, password)
    print(message)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
