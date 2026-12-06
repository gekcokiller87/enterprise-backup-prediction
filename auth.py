import json
import os
import hmac
from pathlib import Path
import bcrypt


BASE_DIR = Path(__file__).resolve().parent
USER_DIR = BASE_DIR / "users"
USER_FILE = USER_DIR / "users.json"

USER_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# PASSWORD
# ============================================================

def hash_password(password: str) -> str:
    return bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt()
    ).decode("utf-8")


def verify_password(password: str, hashed_password: str) -> bool:
    try:
        return bcrypt.checkpw(
            password.encode("utf-8"),
            hashed_password.encode("utf-8")
        )
    except Exception:
        return False


# ============================================================
# USER STORAGE
# ============================================================

def create_default_user():
    if USER_FILE.exists():
        return

    users = {}

    USER_FILE.write_text(
        json.dumps(users, indent=4),
        encoding="utf-8"
    )


def load_users():
    create_default_user()

    try:
        return json.loads(
            USER_FILE.read_text(encoding="utf-8")
        )
    except Exception:
        return {}


def save_users(users):
    USER_FILE.write_text(
        json.dumps(users, indent=4),
        encoding="utf-8"
    )


# ============================================================
# AUTHENTICATION
# ============================================================

def authenticate(username: str, password: str):
    users = load_users()

    username = username.strip()

    if not username or not password:
        return None

    if username.casefold() == "admin":
        configured = os.environ.get("BACKUP_ADMIN_PASSWORD", "")
        if len(configured) >= 16 and hmac.compare_digest(password.encode(), configured.encode()):
            return {"username": "admin", "name": "Backup Administrator", "email": "", "role": "Admin"}
        return None

    if username not in users:
        return None

    user = users[username]

    if not user.get("enabled", True):
        return None

    stored_password = user.get("password", "")

    if not verify_password(password, stored_password):
        return None

    stored_role = user.get("role", "User")
    role_aliases = {
        "Administrator": "Admin",
        "Backup Operator": "Backup Operation",
    }

    return {
        "username": username,
        "name": user.get("name", username),
        "email": user.get("email", ""),
        "role": role_aliases.get(stored_role, stored_role)
    }


# ============================================================
# USER MANAGEMENT
# ============================================================

def add_user(
    username: str,
    name: str,
    email: str,
    password: str,
    role: str
):
    users = load_users()

    username = username.strip()

    if not username:
        return False, "Username cannot be empty."

    if username.casefold() == "admin" or username in users:
        return False, "Username already exists."

    if len(password) < 6:
        return False, "Password must contain at least 6 characters."

    allowed_roles = [
        "Admin",
        "Backup Operation",
        "User"
    ]

    if role not in allowed_roles:
        return False, "Invalid role."

    users[username] = {
        "name": name.strip() or username,
        "email": email.strip(),
        "role": role,
        "enabled": True,
        "password": hash_password(password)
    }

    save_users(users)

    return True, "User created successfully."


def update_role(username: str, role: str):
    users = load_users()

    if username not in users:
        return False, "User not found."

    allowed_roles = [
        "Admin",
        "Backup Operation",
        "User"
    ]

    if role not in allowed_roles:
        return False, "Invalid role."

    if username == "admin":
        return False, "Default administrator role cannot be changed."

    users[username]["role"] = role

    save_users(users)

    return True, "Role updated successfully."


def set_user_status(username: str, enabled: bool):
    users = load_users()

    if username not in users:
        return False, "User not found."

    if username == "admin":
        return False, "Default administrator cannot be disabled."

    users[username]["enabled"] = enabled

    save_users(users)

    return True, "Account status updated successfully."


def reset_password(username: str, new_password: str):
    users = load_users()

    if username not in users:
        return False, "User not found."

    if len(new_password) < 6:
        return False, "Password must contain at least 6 characters."

    users[username]["password"] = hash_password(
        new_password
    )

    save_users(users)

    return True, "Password reset successfully."


def delete_user(username: str):
    users = load_users()

    if username == "admin":
        return False, "Default administrator cannot be deleted."

    if username not in users:
        return False, "User not found."

    del users[username]

    save_users(users)

    return True, "User deleted successfully."


create_default_user()
