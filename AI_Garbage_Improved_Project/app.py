# ============================================================
# AI GARBAGE CLASSIFICATION AND SMART WASTE SEGREGATION
# EcoSort AI - Flask Application
# TensorFlow 2.16.1 | MobileNetV2 | Keras 3 | CPU Friendly
# 12 Waste Categories
# ============================================================

import os

# Set CPU mode BEFORE importing TensorFlow through waste_predictor.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import io
import sqlite3
import uuid
import secrets

from pathlib import Path
from datetime import datetime
from functools import wraps

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session,
    send_file,
    send_from_directory
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from werkzeug.utils import secure_filename

from PIL import (
    Image,
    ImageOps,
    UnidentifiedImageError
)

from waste_predictor import (
    WastePredictor,
    MODEL_PATH,
    LABELS_PATH
)


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "static" / "uploads"

DATA_DIR = BASE_DIR / "data"

DB_PATH = DATA_DIR / "predictions.db"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)

app.config["SECRET_KEY"] = os.environ.get(
    "ECOSORT_SECRET_KEY",
    secrets.token_hex(32)
)

app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)

ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "webp"
}

CONFIDENCE_THRESHOLD = 0.60

MAX_IMAGE_PIXELS = 20_000_000

predictor_instance = None


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_db():

    conn = sqlite3.connect(DB_PATH)

    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA foreign_keys = ON")

    return conn


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def init_db():

    with get_db() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                filename TEXT NOT NULL,

                waste_category TEXT NOT NULL,

                category_confidence REAL NOT NULL,

                biodegradability TEXT,

                biodegradability_confidence REAL,

                recyclability TEXT,

                recyclability_confidence REAL,

                note TEXT,

                created_at TEXT NOT NULL

            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                username TEXT UNIQUE NOT NULL,

                email TEXT UNIQUE NOT NULL,

                password_hash TEXT NOT NULL,

                role TEXT DEFAULT 'user',

                created_at TEXT NOT NULL

            )
        """)

        # Check existing database columns.
        columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(predictions)"
            ).fetchall()
        }

        migrations = {
            "note": "TEXT",
            "biodegradability_confidence": "REAL",
            "recyclability_confidence": "REAL"
        }

        # Add missing columns without deleting old records.
        for column_name, column_type in migrations.items():

            if column_name not in columns:

                conn.execute(
                    f"ALTER TABLE predictions ADD COLUMN "
                    f"{column_name} {column_type}"
                )

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_predictions_category
            ON predictions(waste_category)
        """)

        conn.commit()


# ============================================================
# USER MANAGEMENT
# ============================================================

def create_user(username, email, password, role="user"):

    username = username.strip()

    email = email.strip().lower()

    if not username or not email or not password:

        raise ValueError("All user fields are required.")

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

        conn.commit()


# ============================================================
# INITIAL ADMIN ACCOUNT
# ============================================================

def create_initial_admin():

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

    with get_db() as conn:

        existing = conn.execute("""

            SELECT id

            FROM users

            WHERE role = 'admin'

            LIMIT 1

        """).fetchone()

        if existing:

            return

        if not password:

            password = secrets.token_urlsafe(12)

            print("\n====================================")
            print("INITIAL ADMIN ACCOUNT")
            print("Username:", username)
            print("Email:", email)
            print("Temporary password:", password)
            print("Save this password securely.")
            print("====================================\n")

        conn.execute("""

            INSERT INTO users (

                username,
                email,
                password_hash,
                role,
                created_at

            )

            VALUES (?, ?, ?, 'admin', ?)

        """, (

            username,
            email,
            generate_password_hash(password),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        ))

        conn.commit()


# ============================================================
# AUTHENTICATION
# ============================================================

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if "user_id" not in session:

            flash(
                "Please login to continue.",
                "warning"
            )

            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper


def admin_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if "user_id" not in session:

            flash(
                "Please login first.",
                "warning"
            )

            return redirect(url_for("login"))

        if session.get("role") != "admin":

            flash(
                "Admin access required.",
                "danger"
            )

            return redirect(url_for("dashboard"))

        return function(*args, **kwargs)

    return wrapper


# ============================================================
# GLOBAL TEMPLATE VARIABLES
# ============================================================

@app.context_processor
def inject_global_values():

    return {

        "app_name": "EcoSort AI",

        "current_user": session.get("username"),

        "current_role": session.get("role")

    }


# ============================================================
# DISABLE PAGE CACHING
# ============================================================

@app.after_request
def prevent_page_caching(response):

    response.headers["Cache-Control"] = (
        "no-cache, no-store, must-revalidate"
    )

    response.headers["Pragma"] = "no-cache"

    response.headers["Expires"] = "0"

    return response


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
# LOAD AI PREDICTOR
# ============================================================

def get_predictor():

    global predictor_instance

    if predictor_instance is None:

        predictor_instance = WastePredictor(
            MODEL_PATH,
            LABELS_PATH
        )

    return predictor_instance


# ============================================================
# LOGIN
# ============================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if "user_id" in session:

        if session.get("role") == "admin":

            return redirect(url_for("admin_dashboard"))

        return redirect(url_for("dashboard"))

    if request.method == "POST":

        username = request.form.get(
            "username",
            ""
        ).strip()

        password = request.form.get(
            "password",
            ""
        )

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

            flash(
                "Login successful.",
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
            "Invalid username/email or password.",
            "danger"
        )

    return render_template("login.html")


# ============================================================
# LOGOUT
# ============================================================

@app.route("/logout")
def logout():

    session.clear()

    flash(
        "You have been logged out successfully.",
        "success"
    )

    return redirect(url_for("login"))


# ============================================================
# MAIN IMAGE CLASSIFICATION
# ============================================================

@app.route("/", methods=["GET", "POST"])
@login_required
def index():

    if request.method == "POST":

        if "image" not in request.files:

            flash(
                "Please select an image.",
                "warning"
            )

            return redirect(url_for("index"))

        file = request.files["image"]

        if file.filename == "":

            flash(
                "No image selected.",
                "warning"
            )

            return redirect(url_for("index"))

        if not allowed_file(file.filename):

            flash(
                "Only PNG, JPG, JPEG and WEBP images are allowed.",
                "danger"
            )

            return redirect(url_for("index"))

        original_filename = secure_filename(file.filename)

        if not original_filename or "." not in original_filename:

            flash(
                "Invalid filename.",
                "danger"
            )

            return redirect(url_for("index"))

        # All uploaded images are saved as JPEG.
        unique_filename = f"{uuid.uuid4().hex}.jpg"

        save_path = UPLOAD_DIR / unique_filename

        # ----------------------------------------------------
        # VALIDATE AND SAVE IMAGE
        # ----------------------------------------------------

        try:

            with Image.open(file) as image:

                if image.width * image.height > MAX_IMAGE_PIXELS:

                    flash(
                        "Image dimensions are too large.",
                        "danger"
                    )

                    return redirect(url_for("index"))

                image.verify()

            file.seek(0)

            with Image.open(file) as image:

                image = ImageOps.exif_transpose(image)

                if image.width * image.height > MAX_IMAGE_PIXELS:

                    flash(
                        "Image dimensions are too large.",
                        "danger"
                    )

                    return redirect(url_for("index"))

                image = image.convert("RGB")

                image.save(
                    save_path,
                    format="JPEG",
                    quality=95
                )

        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            Image.DecompressionBombError
        ):

            flash(
                "Invalid or corrupted image. Upload another image.",
                "danger"
            )

            return redirect(url_for("index"))

        # ----------------------------------------------------
        # RUN MOBILENETV2 PREDICTION
        # ----------------------------------------------------

        try:

            prediction = get_predictor().predict(
                save_path,
                threshold=CONFIDENCE_THRESHOLD
            )

        except Exception:

            save_path.unlink(missing_ok=True)

            app.logger.exception(
                "Prediction failed."
            )

            flash(
                "Prediction failed. Please check the model files.",
                "danger"
            )

            return redirect(url_for("index"))

        # ----------------------------------------------------
        # SAVE PREDICTION TO DATABASE
        # ----------------------------------------------------

        try:

            with get_db() as conn:

                cursor = conn.execute("""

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

                    unique_filename,

                    prediction["category"],

                    prediction["category_confidence"],

                    prediction["biodegradability"],

                    prediction["biodegradability_confidence"],

                    prediction["recyclability"],

                    prediction["recyclability_confidence"],

                    prediction["note"],

                    datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )

                ))

                record_id = cursor.lastrowid

                conn.commit()

        except Exception:

            save_path.unlink(missing_ok=True)

            app.logger.exception(
                "Could not save prediction to database."
            )

            flash(
                "Prediction completed, but saving the record failed.",
                "danger"
            )

            return redirect(url_for("index"))

        # ----------------------------------------------------
        # RESULT FOR EXISTING index.html
        # ----------------------------------------------------

        prediction["image_url"] = url_for(
            "uploaded_file",
            filename=unique_filename
        )

        prediction["record_id"] = record_id

        return render_template(
            "index.html",
            result=prediction
        )

    return render_template(
        "index.html",
        result=None
    )


# ============================================================
# SERVE UPLOADED IMAGES
# ============================================================

@app.route("/uploads/<path:filename>")
@login_required
def uploaded_file(filename):

    return send_from_directory(
        UPLOAD_DIR,
        filename
    )


# ============================================================
# ANALYTICS DATA
# ============================================================

def get_analytics():

    with get_db() as conn:

        total = conn.execute("""

            SELECT COUNT(*) AS count

            FROM predictions

        """).fetchone()["count"]

        # Ordinary recyclable items.
        recyclable = conn.execute("""

            SELECT COUNT(*) AS count

            FROM predictions

            WHERE recyclability = 'Recyclable'

        """).fetchone()["count"]

        # Special collection items such as batteries.
        special = conn.execute("""

            SELECT COUNT(*) AS count

            FROM predictions

            WHERE recyclability LIKE '%Special Collection%'

        """).fetchone()["count"]

        biodegradable = conn.execute("""

            SELECT COUNT(*) AS count

            FROM predictions

            WHERE biodegradability = 'Biodegradable'

        """).fetchone()["count"]

        non_recyclable = max(
            0,
            total - recyclable - special
        )

        total_recyclable = recyclable + special

        # Category statistics.
        categories = conn.execute("""

            SELECT

                waste_category,

                COUNT(*) AS total

            FROM predictions

            GROUP BY waste_category

            ORDER BY total DESC

        """).fetchall()

        # Latest prediction activity.
        recent = conn.execute("""

            SELECT *

            FROM predictions

            ORDER BY id DESC

            LIMIT 10

        """).fetchall()

    recycling_percentage = (

        round(
            (total_recyclable / total) * 100,
            2
        )

        if total > 0

        else 0

    )

    return {

        "total": total,

        "total_predictions": total,

        "recyclable": recyclable,

        "total_recyclable": total_recyclable,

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

            SELECT COUNT(*) AS count

            FROM users

        """).fetchone()["count"]

        users = conn.execute("""

            SELECT

                id,

                username,

                email,

                role,

                created_at

            FROM users

            ORDER BY id DESC

        """).fetchall()

    return render_template(

        "admin.html",

        **data,

        total_users=total_users,

        recent_activity=data["recent"],

        users=users

    )


# ============================================================
# ANALYTICS PAGE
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
# RECYCLING IMPACT PAGE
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

            image_path = UPLOAD_DIR / row["filename"]

            image_path.unlink(missing_ok=True)

            conn.execute("""

                DELETE FROM predictions

                WHERE id = ?

            """, (record_id,))

            conn.commit()

            flash(
                "Prediction record deleted successfully.",
                "success"
            )

        else:

            flash(
                "Prediction record not found.",
                "warning"
            )

    return redirect(url_for("history"))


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

    from reportlab.lib.enums import TA_CENTER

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

    confidence = row["category_confidence"]

    confidence_text = (
        f"{confidence:.2f}%"
        if confidence is not None
        else "Unavailable"
    )

    report_data = [

        ["Field", "Result"],

        ["Record ID", str(row["id"])],

        ["Date and time", row["created_at"]],

        ["Predicted material", row["waste_category"]],

        ["Model category confidence", confidence_text],

        [
            "Biodegradability guidance",
            row["biodegradability"] or "Unknown"
        ],

        [
            "Recyclability guidance",
            row["recyclability"] or "Unknown"
        ],

        [
            "Image filename",
            row["filename"]
        ]

    ]

    table = Table(
        report_data,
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

        download_name=f"ecosort_report_{record_id}.pdf",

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

    print("Model:", MODEL_PATH)

    print("Labels:", LABELS_PATH)

    print("CPU Mode: Enabled")

    print("=" * 55)

    app.run(

        host="127.0.0.1",

        port=5001,

        debug=False,

        threaded=True

    )