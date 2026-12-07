# ============================================================
# AI GARBAGE CLASSIFICATION AND SMART WASTE SEGREGATION
# EcoSort AI - Complete Flask Application
# TensorFlow 2.16.1 | Legacy Keras | CPU Friendly
# ============================================================

import os

# IMPORTANT: Set before importing TensorFlow
os.environ["TF_USE_LEGACY_KERAS"] = "1"

from pathlib import Path
from datetime import datetime
from functools import wraps

import sqlite3
import uuid
import io
import secrets
import getpass

from PIL import Image, UnidentifiedImageError

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    send_from_directory,
    send_file,
    session,
    make_response
)

from werkzeug.utils import secure_filename

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from waste_predictor import (
    WastePredictor,
    MODEL_PATH,
    LABELS_PATH
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "static" / "uploads"

DB_PATH = BASE_DIR / "data" / "predictions.db"

ALLOWED_EXTENSIONS = {
    "png", "jpg", "jpeg", "webp"
}

CONFIDENCE_THRESHOLD = 0.60

MAX_IMAGE_PIXELS = 20_000_000

app = Flask(__name__)

secret_key = os.environ.get("FLASK_SECRET_KEY")

if not secret_key:
    secret_key = secrets.token_hex(32)
    print("WARNING: Set FLASK_SECRET_KEY for persistent sessions.")

app.secret_key = secret_key

app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

app.config["SESSION_COOKIE_SECURE"] = (
    os.environ.get("COOKIE_SECURE", "0") == "1"
)

app.permanent_session_lifetime = 60 * 60 * 8

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH.parent.mkdir(parents=True, exist_ok=True)

_predictor = None


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_db():

    conn = sqlite3.connect(DB_PATH)

    conn.row_factory = sqlite3.Row

    return conn


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def init_db():

    with get_db() as conn:

        # Existing predictions table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                filename TEXT NOT NULL,

                waste_category TEXT NOT NULL,

                category_confidence REAL NOT NULL,

                biodegradability TEXT NOT NULL,

                biodegradability_confidence REAL,

                recyclability TEXT NOT NULL,

                recyclability_confidence REAL,

                note TEXT NOT NULL DEFAULT '',

                created_at TEXT NOT NULL

            )
        """)

        # Existing database migration
        cols = {
            row["name"]: row
            for row in conn.execute(
                "PRAGMA table_info(predictions)"
            )
        }

        if "note" not in cols:

            conn.execute("""
                ALTER TABLE predictions
                ADD COLUMN note TEXT NOT NULL DEFAULT ''
            """)

        cols = {
            row["name"]: row
            for row in conn.execute(
                "PRAGMA table_info(predictions)"
            )
        }

        needs_migration = (
            cols["biodegradability_confidence"]["notnull"]
            or cols["recyclability_confidence"]["notnull"]
        )

        if needs_migration:

            conn.execute("""
                CREATE TABLE predictions_new (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    filename TEXT NOT NULL,

                    waste_category TEXT NOT NULL,

                    category_confidence REAL NOT NULL,

                    biodegradability TEXT NOT NULL,

                    biodegradability_confidence REAL,

                    recyclability TEXT NOT NULL,

                    recyclability_confidence REAL,

                    note TEXT NOT NULL DEFAULT '',

                    created_at TEXT NOT NULL

                )
            """)

            conn.execute("""
                INSERT INTO predictions_new
                SELECT * FROM predictions
            """)

            conn.execute("DROP TABLE predictions")

            conn.execute("""
                ALTER TABLE predictions_new
                RENAME TO predictions
            """)

        # NEW USERS TABLE
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                username TEXT UNIQUE NOT NULL,

                email TEXT UNIQUE NOT NULL,

                password_hash TEXT NOT NULL,

                role TEXT NOT NULL DEFAULT 'user',

                created_at TEXT NOT NULL

            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_predictions_category
            ON predictions(waste_category)
        """)


# ============================================================
# USER CREATION
# ============================================================

def create_user(username, email, password, role="user"):

    username = username.strip()

    email = email.strip().lower()

    if not username or not email or len(password) < 8:
        raise ValueError(
            "Username and email are required; password must have at least 8 characters."
        )

    if role not in ("admin", "user"):
        raise ValueError("Invalid user role.")

    password_hash = generate_password_hash(password)

    with get_db() as conn:

        conn.execute("""

            INSERT INTO users (
                username,
                email,
                password_hash,
                role,
                created_at
            )

            VALUES (?, ?, ?, ?, ?)

        """, (
            username,
            email,
            password_hash,
            role,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))


# ============================================================
# FIRST ADMIN ACCOUNT
# ============================================================

def create_initial_admin():

    with get_db() as conn:

        total_users = conn.execute("""
            SELECT COUNT(*)
            FROM users
        """).fetchone()[0]

    if total_users == 0:

        username = os.environ.get(
            "ECOSORT_ADMIN_USERNAME",
            "admin"
        )

        email = os.environ.get(
            "ECOSORT_ADMIN_EMAIL",
            "admin@ecosort.local"
        )

        password = os.environ.get(
            "ECOSORT_ADMIN_PASSWORD"
        )

        if not password:

            password = secrets.token_urlsafe(16)

        create_user(
            username,
            email,
            password,
            "admin"
        )

        print("\n" + "=" * 55)
        print("       ECOSORT AI - INITIAL ADMIN ACCOUNT")
        print("=" * 55)
        print("Username:", username)
        print("Email:", email)
        print("Password:", password)
        print("=" * 55)
        print("SAVE THIS PASSWORD SECURELY.")
        print("=" * 55 + "\n")


# ============================================================
# FILE VALIDATION
# ============================================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ============================================================
# LOAD AI MODEL
# ============================================================

def predictor():

    global _predictor

    if _predictor is None:

        _predictor = WastePredictor(
            MODEL_PATH,
            LABELS_PATH
        )

    return _predictor


# ============================================================
# AUTHENTICATION DECORATORS
# ============================================================

def login_required(func):

    @wraps(func)
    def wrapper(*args, **kwargs):

        if not session.get("user_id"):

            flash(
                "Please login to continue.",
                "warning"
            )

            return redirect(url_for("login"))

        return func(*args, **kwargs)

    return wrapper


def admin_required(func):

    @wraps(func)
    def wrapper(*args, **kwargs):

        if not session.get("user_id"):

            flash(
                "Please login first.",
                "warning"
            )

            return redirect(url_for("login"))

        if session.get("role") != "admin":

            flash(
                "Administrator access required.",
                "danger"
            )

            return redirect(url_for("dashboard"))

        return func(*args, **kwargs)

    return wrapper


# ============================================================
# GLOBAL TEMPLATE VARIABLES
# ============================================================

@app.context_processor
def inject_globals():

    return {

        "app_name": "EcoSort AI",

        "current_user": session.get("username"),

        "current_role": session.get("role")

    }


# ============================================================
# PREVENT CACHED PROTECTED PAGES AFTER LOGOUT
# ============================================================

@app.after_request
def prevent_cache(response):

    if session.get("user_id"):

        response.headers["Cache-Control"] = (
            "no-store, no-cache, must-revalidate, private"
        )

        response.headers["Pragma"] = "no-cache"

        response.headers["Expires"] = "0"

    return response


# ============================================================
# LOGIN PAGE
# ============================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if session.get("user_id"):

        if session.get("role") == "admin":

            return redirect(url_for("admin_dashboard"))

        return redirect(url_for("dashboard"))

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        password = request.form.get(
            "password", ""
        )

        remember = request.form.get("remember")

        with get_db() as conn:

            user = conn.execute("""

                SELECT *
                FROM users

                WHERE username = ?
                   OR email = ?

            """, (
                username,
                username.lower()
            )).fetchone()

        if user and check_password_hash(
            user["password_hash"],
            password
        ):

            session.clear()

            session["user_id"] = user["id"]

            session["username"] = user["username"]

            session["role"] = user["role"]

            session.permanent = bool(remember)

            flash(
                "Login successful. Welcome to EcoSort AI!",
                "success"
            )

            if user["role"] == "admin":

                return redirect(
                    url_for("admin_dashboard")
                )

            return redirect(
                url_for("dashboard")
            )

        flash(
            "Invalid username or password.",
            "danger"
        )

    return render_template("login.html")


# ============================================================
# LOGOUT
# ============================================================

@app.route("/logout", methods=["GET", "POST"])
@login_required
def logout():

    session.clear()

    flash(
        "You have logged out successfully.",
        "success"
    )

    response = make_response(
        redirect(url_for("login"))
    )

    response.headers["Cache-Control"] = "no-store"

    return response


# ============================================================
# HOME PAGE AND IMAGE PREDICTION
# ============================================================

@app.route("/", methods=["GET", "POST"])
@login_required
def index():

    result = None

    if request.method == "POST":

        file = request.files.get("image")

        if not file or not file.filename:

            flash(
                "Please choose an image first.",
                "warning"
            )

            return redirect(url_for("index"))

        if not allowed_file(file.filename):

            flash(
                "Only PNG, JPG, JPEG and WEBP images are supported.",
                "warning"
            )

            return redirect(url_for("index"))

        safe_name = secure_filename(
            file.filename
        ) or "waste-image"

        unique_name = (
            f"{uuid.uuid4().hex}_{safe_name}"
        )

        save_path = UPLOAD_DIR / unique_name

        try:

            file.save(save_path)

            with Image.open(save_path) as img:

                if img.width * img.height > MAX_IMAGE_PIXELS:

                    raise ValueError(
                        "Image is too large."
                    )

                img.verify()

            result = predictor().predict(
                save_path,
                threshold=CONFIDENCE_THRESHOLD
            )

        except FileNotFoundError as exc:

            save_path.unlink(missing_ok=True)

            flash(str(exc), "danger")

            return redirect(url_for("index"))

        except (
            UnidentifiedImageError,
            OSError
        ):

            save_path.unlink(missing_ok=True)

            flash(
                "The uploaded file is not a valid image.",
                "danger"
            )

            return redirect(url_for("index"))

        except Exception as exc:

            save_path.unlink(missing_ok=True)

            app.logger.exception(
                "Image prediction failed"
            )

            flash(
                f"Could not analyze this image: {exc}",
                "danger"
            )

            return redirect(url_for("index"))

        result["image_url"] = url_for(
            "uploaded_file",
            filename=unique_name
        )

        created_at = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        with get_db() as conn:

            cur = conn.execute("""

                INSERT INTO predictions (

                    filename,
                    waste_category,
                    category_confidence,
                    biodegradability,
                    biodegradability_confidence,
                    recyclability,
                    recyclability_confidence,
                    note,
                    created_at

                )

                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)

            """, (

                unique_name,

                result["category"],

                result["category_confidence"],

                result["biodegradability"],

                result.get(
                    "biodegradability_confidence"
                ),

                result["recyclability"],

                result.get(
                    "recyclability_confidence"
                ),

                result.get("note", ""),

                created_at

            ))

            result["record_id"] = cur.lastrowid

    return render_template(
        "index.html",
        result=result
    )


# ============================================================
# DISPLAY UPLOADED IMAGES
# ============================================================

@app.route("/uploads/<path:filename>")
@login_required
def uploaded_file(filename):

    return send_from_directory(
        UPLOAD_DIR,
        filename
    )


# ============================================================
# COMMON ANALYTICS DATA
# ============================================================

def get_analytics():

    with get_db() as conn:

        total = conn.execute("""
            SELECT COUNT(*)
            FROM predictions
        """).fetchone()[0]

        recyclable = conn.execute("""
            SELECT COUNT(*)
            FROM predictions
            WHERE recyclability LIKE 'Recyclable%'
        """).fetchone()[0]

        biodegradable = conn.execute("""
            SELECT COUNT(*)
            FROM predictions
            WHERE biodegradability = 'Biodegradable'
        """).fetchone()[0]

        special = conn.execute("""
            SELECT COUNT(*)
            FROM predictions
            WHERE recyclability LIKE 'Special%'
        """).fetchone()[0]

        non_recyclable = max(
            0,
            total - recyclable - special
        )

        categories = conn.execute("""

            SELECT
                waste_category,
                COUNT(*) AS total

            FROM predictions

            GROUP BY waste_category

            ORDER BY total DESC

        """).fetchall()

        recent = conn.execute("""

            SELECT *
            FROM predictions

            ORDER BY id DESC

            LIMIT 10

        """).fetchall()

    recycling_percentage = (
        recyclable / total * 100
        if total > 0 else 0
    )

    return {

        "total": total,

        "recyclable": recyclable,

        "biodegradable": biodegradable,

        "special": special,

        "non_recyclable": non_recyclable,

        "recycling_percentage": recycling_percentage,

        "categories": categories,

        "recent": recent

    }


# ============================================================
# USER DASHBOARD
# ============================================================

@app.route("/dashboard")
@login_required
def dashboard():

    data = get_analytics()

    return render_template(
        "dashboard.html",
        **data
    )


# ============================================================
# ADMIN DASHBOARD
# ============================================================

@app.route("/admin")
@admin_required
def admin_dashboard():

    data = get_analytics()

    with get_db() as conn:

        total_users = conn.execute("""
            SELECT COUNT(*)
            FROM users
            WHERE role = 'user'
        """).fetchone()[0]

        users = conn.execute("""
            SELECT
                id,
                username,
                email,
                created_at

            FROM users

            ORDER BY id DESC

            LIMIT 100
        """).fetchall()

    return render_template(

        "admin.html",

        **data,

        total_users=total_users,

        recent_activity=data["recent"],

        users=users

    )


# ============================================================
# ANALYTICS DASHBOARD
# ============================================================

@app.route("/analytics")
@login_required
def analytics():

    data = get_analytics()

    return render_template(
        "analytics.html",
        **data
    )


# ============================================================
# RECYCLING IMPACT CALCULATOR
# ============================================================

@app.route("/impact")
@login_required
def impact():

    data = get_analytics()

    return render_template(
        "impact.html",
        **data
    )


# ============================================================
# PREDICTION HISTORY
# ============================================================

@app.route("/history")
@login_required
def history():

    with get_db() as conn:

        rows = conn.execute("""

            SELECT *
            FROM predictions

            ORDER BY id DESC

            LIMIT 100

        """).fetchall()

    return render_template(
        "history.html",
        rows=rows
    )


# ============================================================
# DELETE HISTORY RECORD
# ============================================================

@app.post("/history/delete/<int:record_id>")
@login_required
def delete_history(record_id):

    with get_db() as conn:

        row = conn.execute("""

            SELECT filename
            FROM predictions
            WHERE id = ?

        """, (record_id,)).fetchone()

        if row:

            image_path = (
                UPLOAD_DIR / row["filename"]
            )

            image_path.unlink(
                missing_ok=True
            )

            conn.execute("""

                DELETE FROM predictions
                WHERE id = ?

            """, (record_id,))

    flash(
        "Prediction record deleted successfully.",
        "success"
    )

    return redirect(
        url_for("history")
    )


# ============================================================
# PDF REPORT GENERATION
# ============================================================

@app.route("/report/<int:record_id>.pdf")
@login_required
def download_report(record_id):

    with get_db() as conn:

        row = conn.execute("""

            SELECT *
            FROM predictions
            WHERE id = ?

        """, (record_id,)).fetchone()

    if not row:

        flash(
            "That prediction record was not found.",
            "warning"
        )

        return redirect(url_for("history"))

    from reportlab.lib.pagesizes import A4

    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle
    )

    from reportlab.lib import colors

    from reportlab.lib.styles import getSampleStyleSheet

    from reportlab.lib.units import mm

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(

        buffer,

        pagesize=A4,

        rightMargin=20 * mm,

        leftMargin=20 * mm

    )

    styles = getSampleStyleSheet()

    story = [

        Paragraph(
            "EcoSort AI - Waste Classification Report",
            styles["Title"]
        ),

        Spacer(1, 8 * mm),

        Paragraph(
            "Single-image AI-assisted material classification",
            styles["Normal"]
        ),

        Spacer(1, 6 * mm)

    ]

    data = [

        ["Field", "Result"],

        ["Record ID", str(row["id"])],

        ["Date and time", row["created_at"]],

        ["Predicted material", row["waste_category"]],

        [
            "Model category confidence",
            f'{row["category_confidence"]:.2f}%'
        ],

        [
            "Biodegradability guidance",
            row["biodegradability"]
        ],

        [
            "Recyclability guidance",
            row["recyclability"]
        ],

        [
            "Image filename",
            row["filename"]
        ]

    ]

    table = Table(
        data,
        colWidths=[55 * mm, 105 * mm]
    )

    table.setStyle(TableStyle([

        (
            "BACKGROUND",
            (0, 0),
            (-1, 0),
            colors.HexColor("#14532d")
        ),

        (
            "TEXTCOLOR",
            (0, 0),
            (-1, 0),
            colors.white
        ),

        (
            "GRID",
            (0, 0),
            (-1, -1),
            0.5,
            colors.HexColor("#d1d5db")
        ),

        (
            "PADDING",
            (0, 0),
            (-1, -1),
            8
        ),

        (
            "VALIGN",
            (0, 0),
            (-1, -1),
            "TOP"
        )

    ]))

    story.extend([

        table,

        Spacer(1, 8 * mm),

        Paragraph(
            "Important Interpretation",
            styles["Heading2"]
        ),

        Paragraph(

            (
                row["note"]
                or "Disposal guidance is indicative only."
            )

            + (

                " Biodegradability and recyclability are "
                "rule-based guidance from the predicted "
                "material class. They are not independent "
                "neural-network predictions or separately "
                "measured confidence scores. Local collection "
                "rules and item condition can change the "
                "correct disposal route."

            ),

            styles["BodyText"]

        )

    ])

    doc.build(story)

    buffer.seek(0)

    return send_file(

        buffer,

        as_attachment=True,

        download_name=(
            f"ecosort_report_{record_id}.pdf"
        ),

        mimetype="application/pdf"

    )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/health")
def health():

    return {

        "status": "ok",

        "model_present": MODEL_PATH.exists(),

        "labels_present": LABELS_PATH.exists(),

        "database_present": DB_PATH.exists()

    }


# ============================================================
# ERROR HANDLERS
# ============================================================

@app.errorhandler(413)
def file_too_large(error):

    flash(
        "Image exceeds the 8 MB upload limit.",
        "danger"
    )

    return redirect(url_for("index"))


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    init_db()

    create_initial_admin()

    print("=" * 55)

    print("       ECOSORT AI - SMART WASTE SEGREGATION")

    print("=" * 55)

    print("Server: http://127.0.0.1:5001")

    print("Login: http://127.0.0.1:5001/login")

    print("CPU Mode: Enabled")

    print("=" * 55)

    app.run(

        host="127.0.0.1",

        port=5001,

        debug=False,

        threaded=True

    )