
"""Student Placement Prediction System - Flask Application."""

import csv
import io
import os
import re
import sys
import sqlite3

from functools import wraps
from pathlib import Path

import pandas as pd

from flask import (
    Flask, Response, flash, redirect, render_template,
    request, session, url_for
)

from werkzeug.security import (
    check_password_hash,
    generate_password_hash
)


# --------------------------------------------------
# PROJECT IMPORTS
# --------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parent))

import db as dbmod
from db import get_con, init_db

from recommender import (
    FEATURES,
    LABELS,
    LEARNING_RESOURCES,
    ADVICE,
    analyse,
    info
)

from exam import exam_bp
from compare import compare_bp


# --------------------------------------------------
# FLASK CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)

app.register_blueprint(exam_bp)
app.register_blueprint(compare_bp)

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "development-only-change-this-secret-key"
)

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=(
        os.environ.get("FLASK_ENV") == "production"
    )
)

init_db()


# --------------------------------------------------
# INPUT VALIDATION LIMITS
# --------------------------------------------------

LIMITS = {
    "cgpa": (0, 10, False),
    "ssc_percent": (0, 100, False),
    "hsc_percent": (0, 100, False),
    "ug_percent": (0, 100, False),
    "aptitude_score": (0, 100, False),
    "technical_score": (0, 100, False),
    "communication_score": (1, 10, False),
    "mock_interview_score": (0, 100, False),
    "internships": (0, 3, True),
    "certifications": (0, 6, True),
    "projects": (0, 5, True),
    "backlogs": (0, 5, True),
    "extracurricular": (0, 1, True),
}


# --------------------------------------------------
# ROLE REDIRECTION
# --------------------------------------------------

def redirect_to_workspace():
    """
    Redirect the logged-in user to the correct workspace.
    """

    role = session.get("role")

    if role == "student":
        return redirect(url_for("profile"))

    if role == "coordinator":
        return redirect(url_for("dashboard"))

    session.clear()

    return redirect(url_for("login"))


# --------------------------------------------------
# LEARNING DATA
# --------------------------------------------------

@app.context_processor
def inject_learning_data():

    return {
        "LEARNING_RESOURCES": LEARNING_RESOURCES,
        "ADVICE": ADVICE
    }


# --------------------------------------------------
# EXAM RESULT REDIRECTION
# --------------------------------------------------

@app.before_request
def exam_result_to_compare():

    match = re.fullmatch(
        r"/exam/result/(\d+)",
        request.path
    )

    if match and request.args.get("view") != "score":

        return redirect(
            f"/compare/{match.group(1)}"
        )


# --------------------------------------------------
# PROTECT EXAM AND COMPARISON BLUEPRINTS
# --------------------------------------------------

@app.before_request
def protect_student_blueprints():
    """
    Exam and comparison pages belong to student accounts.
    Coordinators and logged-out visitors cannot access them.
    """

    if request.blueprint not in ("exam", "compare"):
        return None

    if "user_id" not in session:

        flash(
            "Please log in as a student to access this page.",
            "warning"
        )

        return redirect(url_for("login"))

    if session.get("role") != "student":

        flash(
            "This page is available only to student accounts.",
            "danger"
        )

        return redirect_to_workspace()

    return None


# --------------------------------------------------
# LOGIN REQUIRED DECORATOR
# --------------------------------------------------

def login_required(role=None):

    def deco(f):

        @wraps(f)
        def wrapper(*args, **kwargs):

            if "user_id" not in session:

                flash(
                    "Please log in first.",
                    "warning"
                )

                return redirect(url_for("login"))

            if role and session.get("role") != role:

                flash(
                    "You do not have permission to open that page.",
                    "danger"
                )

                return redirect_to_workspace()

            return f(*args, **kwargs)

        return wrapper

    return deco


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

def validate(form):

    vals = {}
    errors = []

    for field, (lo, hi, is_int) in LIMITS.items():

        raw = form.get(field)

        if field == "extracurricular":

            if raw in ("Yes", "No"):
                raw = "1" if raw == "Yes" else "0"

        try:

            value = float(raw)

        except (TypeError, ValueError):

            errors.append(
                f"{LABELS[field]}: please enter a number."
            )

            continue

        if not (lo <= value <= hi):

            errors.append(
                f"{LABELS[field]} must be between {lo} and {hi}."
            )

            continue

        vals[field] = (
            int(value) if is_int else value
        )

    return vals, errors


# --------------------------------------------------
# STUDENT PROFILE DATABASE FUNCTIONS
# --------------------------------------------------

def get_profile(uid):

    con = get_con()

    try:

        row = con.execute(
            "SELECT * FROM student_profiles WHERE user_id=?",
            (uid,)
        ).fetchone()

        return {
            field: row[field]
            for field in FEATURES
        } if row else None

    finally:
        con.close()


def save_profile(uid, vals):

    con = get_con()

    try:

        exists = con.execute(
            "SELECT 1 FROM student_profiles WHERE user_id=?",
            (uid,)
        ).fetchone()

        if exists:

            sets = ", ".join(
                f"{field}=?" for field in FEATURES
            )

            con.execute(
                f"""
                UPDATE student_profiles
                SET {sets}, updated_at=CURRENT_TIMESTAMP
                WHERE user_id=?
                """,
                [vals[field] for field in FEATURES] + [uid]
            )

        else:

            cols = ", ".join(FEATURES)

            placeholders = ",".join(
                "?" for _ in FEATURES
            )

            con.execute(
                f"""
                INSERT INTO student_profiles
                (user_id, {cols})
                VALUES (?, {placeholders})
                """,
                [uid] + [vals[field] for field in FEATURES]
            )

        con.commit()

    finally:
        con.close()


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():

    if "user_id" in session:
        return redirect_to_workspace()

    return render_template("index.html")


# --------------------------------------------------
# ABOUT PAGE
# --------------------------------------------------

@app.route("/about")
def about():

    comparison_path = (
        Path(__file__).resolve().parent.parent
        / "report"
        / "model_comparison.csv"
    )

    comparisons = []

    if comparison_path.exists():

        comparisons = pd.read_csv(
            comparison_path
        ).to_dict("records")

    return render_template(
        "about.html",
        info=info,
        labels=LABELS,
        comparisons=comparisons
    )


# --------------------------------------------------
# LEARNING PAGE - STUDENTS ONLY
# --------------------------------------------------

@app.route("/learn/<feature>")
@login_required("student")
def learn(feature):

    if feature not in LEARNING_RESOURCES:

        flash(
            "That learning topic is not available.",
            "warning"
        )

        return redirect(url_for("predict"))

    return render_template(
        "learn.html",
        feature=feature,
        label=LABELS[feature],
        advice=ADVICE[feature],
        resources=LEARNING_RESOURCES[feature]
    )


# --------------------------------------------------
# ACCOUNT REGISTRATION
# --------------------------------------------------

@app.route("/register", methods=["GET", "POST"])
def register():

    if "user_id" in session:
        return redirect_to_workspace()

    if request.method == "POST":

        name = request.form.get(
            "name", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        selected_role = request.form.get(
            "role", ""
        ).strip().lower()

        if selected_role not in ("student", "coordinator"):

            flash(
                "Please select Student or Coordinator.",
                "danger"
            )

            return render_template(
                "register.html",
                selected_role=""
            )

        if (
            not name
            or len(name) > 100
            or not email
            or len(email) > 254
            or not re.fullmatch(
                r"[^@\s]+@[^@\s]+\.[^@\s]+",
                email
            )
            or len(password) < 6
        ):

            flash(
                "Enter a valid name, email and password "
                "of at least 6 characters.",
                "danger"
            )

            return render_template(
                "register.html",
                selected_role=selected_role
            )

        con = get_con()

        try:

            con.execute(
                """
                INSERT INTO users
                (name, email, password_hash, role)
                VALUES (?, ?, ?, ?)
                """,
                (
                    name,
                    email,
                    generate_password_hash(password),
                    selected_role
                )
            )

            con.commit()

        except sqlite3.IntegrityError:

            flash(
                "This email address is already registered.",
                "danger"
            )

            return render_template(
                "register.html",
                selected_role=selected_role
            )

        finally:
            con.close()

        flash(
            f"{selected_role.title()} account created successfully. "
            "Please log in.",
            "success"
        )

        return redirect(url_for("login"))

    return render_template(
        "register.html",
        selected_role="student"
    )


# --------------------------------------------------
# COORDINATOR CREATES ANOTHER COORDINATOR
# --------------------------------------------------

@app.route(
    "/coordinator/create-account",
    methods=["GET", "POST"]
)
@login_required("coordinator")
def create_coordinator_account():

    if request.method == "POST":

        name = request.form.get(
            "name", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        if (
            not name
            or len(name) > 100
            or not email
            or len(email) > 254
            or not re.fullmatch(
                r"[^@\s]+@[^@\s]+\.[^@\s]+",
                email
            )
            or len(password) < 6
        ):

            flash(
                "Enter a valid name, email and password "
                "of at least 6 characters.",
                "danger"
            )

            return render_template(
                "register.html",
                coordinator_creation=True
            )

        con = get_con()

        try:

            con.execute(
                """
                INSERT INTO users
                (name, email, password_hash, role)
                VALUES (?, ?, ?, ?)
                """,
                (
                    name,
                    email,
                    generate_password_hash(password),
                    "coordinator"
                )
            )

            con.commit()

        except sqlite3.IntegrityError:

            flash(
                "This email address is already registered.",
                "danger"
            )

            return render_template(
                "register.html",
                coordinator_creation=True
            )

        finally:
            con.close()

        flash(
            "Coordinator account created successfully.",
            "success"
        )

        return redirect(url_for("dashboard"))

    return render_template(
        "register.html",
        coordinator_creation=True
    )


# --------------------------------------------------
# USER LOGIN
# --------------------------------------------------

@app.route("/login", methods=["GET", "POST"])
def login():

    if "user_id" in session:
        return redirect_to_workspace()

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        selected_role = request.form.get(
            "role", ""
        ).strip().lower()

        if selected_role not in ("student", "coordinator"):

            flash(
                "Please select Student or Coordinator.",
                "danger"
            )

            return render_template("login.html")

        con = get_con()

        try:

            user = con.execute(
                """
                SELECT id, name, email, password_hash, role
                FROM users
                WHERE email=?
                """,
                (email,)
            ).fetchone()

        finally:

            con.close()

        if (
            user
            and check_password_hash(
                user["password_hash"],
                password
            )
        ):

            if user["role"] != selected_role:

                flash(
                    "The selected role does not match "
                    "your registered account.",
                    "danger"
                )

                return render_template("login.html")

            session.clear()

            session["user_id"] = user["id"]
            session["role"] = user["role"]
            session["name"] = user["name"]

            flash(
                "Login successful.",
                "success"
            )

            return redirect_to_workspace()

        flash(
            "Wrong email or password.",
            "danger"
        )

    return render_template("login.html")


# --------------------------------------------------
# USER LOGOUT
# --------------------------------------------------

@app.route("/logout")
def logout():

    session.clear()

    flash(
        "Logged out successfully.",
        "info"
    )

    return redirect(url_for("home"))


# --------------------------------------------------
# STUDENT PROFILE
# --------------------------------------------------

@app.route("/profile", methods=["GET", "POST"])
@login_required("student")
def profile():

    uid = session["user_id"]

    if request.method == "POST":

        vals, errors = validate(request.form)

        if errors:

            for error in errors:
                flash(error, "danger")

            return render_template(
                "profile.html",
                p=request.form,
                limits=LIMITS,
                labels=LABELS,
                features=FEATURES
            )

        save_profile(uid, vals)

        flash(
            "Student details saved successfully.",
            "success"
        )

        return redirect(url_for("predict"))

    profile_data = get_profile(uid) or {}

    if profile_data:

        profile_data["extracurricular"] = (
            "Yes"
            if profile_data["extracurricular"]
            else "No"
        )

    return render_template(
        "profile.html",
        p=profile_data,
        limits=LIMITS,
        labels=LABELS,
        features=FEATURES
    )


# --------------------------------------------------
# PLACEMENT PREDICTION - STUDENTS ONLY
# --------------------------------------------------

@app.route("/predict", methods=["GET", "POST"])
@login_required("student")
def predict():

    uid = session["user_id"]

    profile_data = get_profile(uid)

    if not profile_data:

        flash(
            "Please fill in your details first.",
            "warning"
        )

        return redirect(url_for("profile"))

    result = analyse(profile_data)

    whatif = None

    form_vals = dict(profile_data)

    if request.method == "POST":

        vals, errors = validate(request.form)

        if errors:

            for error in errors:
                flash(error, "danger")

        else:

            form_vals = vals

            whatif = analyse(vals)

    else:

        # Save normal placement prediction to history.
        con = get_con()

        try:

            con.execute(
                """
                INSERT INTO predictions
                (user_id, probability, band, gaps)
                VALUES (?, ?, ?, ?)
                """,
                (
                    uid,
                    result["probability"],
                    result["band"],
                    ",".join(result["gaps"])
                )
            )

            con.commit()

        finally:

            con.close()

    return render_template(
        "result.html",
        r=result,
        whatif=whatif,
        p=form_vals,
        limits=LIMITS,
        labels=LABELS,
        features=FEATURES
    )


# --------------------------------------------------
# PREDICTION HISTORY - STUDENTS ONLY
# --------------------------------------------------

@app.route("/history")
@login_required("student")
def history():

    con = get_con()

    try:

        rows = con.execute(
            """
            SELECT *
            FROM predictions
            WHERE user_id=?
            ORDER BY id DESC
            """,
            (session["user_id"],)
        ).fetchall()

    finally:

        con.close()

    return render_template(
        "history.html",
        rows=rows,
        labels=LABELS
    )


# --------------------------------------------------
# COORDINATOR DASHBOARD
# --------------------------------------------------

@app.route("/dashboard")
@login_required("coordinator")
def dashboard():

    band = request.args.get("band", "").strip()

    con = get_con()

    try:

        rows = con.execute(
            """
            SELECT
                u.id AS student_id,
                u.name,
                u.email,

                p.probability,
                p.band AS prediction_band,
                p.gaps,
                p.created_at AS prediction_created_at,

                e.id AS exam_attempt_id,
                e.final_score AS exam_score,
                e.submitted_at AS exam_submitted_at,

                CASE
                    WHEN e.id IS NULL THEN 'Not Assessed'
                    ELSE 'Assessed'
                END AS assessment_status

            FROM users u

            LEFT JOIN predictions p
            ON p.id = (
                SELECT MAX(p2.id)
                FROM predictions p2
                WHERE p2.user_id = u.id
            )

            LEFT JOIN exam_attempts e
            ON e.id = (
                SELECT MAX(e2.id)
                FROM exam_attempts e2
                WHERE e2.user_id = u.id
                AND e2.status IN ('submitted', 'evaluated')
            )

            WHERE u.role = 'student'

            ORDER BY
                CASE WHEN e.id IS NULL THEN 0 ELSE 1 END,
                p.probability ASC,
                u.name COLLATE NOCASE ASC

            """
        ).fetchall()

    finally:

        con.close()

    # Filter by completed examination status or prediction category.

    if band == "Not Assessed":

        rows = [
            row for row in rows
            if row["assessment_status"] == "Not Assessed"
        ]

    elif band == "Assessed":

        rows = [
            row for row in rows
            if row["assessment_status"] == "Assessed"
        ]

    elif band in (
        "Ready",
        "Needs Improvement",
        "At-Risk"
    ):

        rows = [
            row for row in rows
            if row["prediction_band"] == band
        ]

    elif band:

        band = ""

    return render_template(
        "dashboard.html",
        rows=rows,
        band=band,
        labels=LABELS
    )


# --------------------------------------------------
# BATCH CSV PROCESSING
# --------------------------------------------------

def _batch_frame(file_storage):

    df = pd.read_csv(file_storage)

    missing = [
        column
        for column in FEATURES
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            "Missing column(s): "
            + ", ".join(missing)
        )

    df = df[FEATURES].copy()

    if df["extracurricular"].dtype == object:

        df["extracurricular"] = (
            df["extracurricular"].map({
                "Yes": 1,
                "No": 0
            })
        )

    for column in FEATURES:

        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    if df.isna().any().any():

        raise ValueError(
            "The file has empty or non-numeric values."
        )

    return df


@app.route("/batch", methods=["GET", "POST"])
@login_required("coordinator")
def batch():

    if request.method == "POST":

        file = request.files.get("file")

        if (
            not file
            or not file.filename.lower().endswith(".csv")
        ):

            flash(
                "Please choose a CSV file.",
                "danger"
            )

            return redirect(url_for("batch"))

        try:

            df = _batch_frame(file)

        except Exception as error:

            flash(
                f"Could not read file: {error}",
                "danger"
            )

            return redirect(url_for("batch"))

        output = []

        for index, row in df.iterrows():

            result = analyse(row.to_dict())

            output.append({
                "row": index + 1,
                "probability": result["probability"],
                "band": result["band"],
                "top_gap": (
                    LABELS[result["gaps"][0]]
                    if result["gaps"]
                    else "-"
                )
            })

        session["batch_csv"] = (
            pd.DataFrame(output).to_csv(index=False)
        )

        bands = (
            pd.Series(
                [item["band"] for item in output]
            )
            .value_counts()
            .reindex(
                [
                    "Ready",
                    "Needs Improvement",
                    "At-Risk"
                ],
                fill_value=0
            )
        )

        gap_counts = (
            pd.Series([
                item["top_gap"]
                for item in output
                if item["top_gap"] != "-"
            ])
            .value_counts()
            .head(6)
        )

        return render_template(
            "batch.html",
            results=output,
            bands=bands.to_dict(),
            gaps=gap_counts.to_dict()
        )

    return render_template(
        "batch.html",
        results=None
    )


# --------------------------------------------------
# DOWNLOAD BATCH RESULTS
# --------------------------------------------------

@app.route("/batch/download")
@login_required("coordinator")
def batch_download():

    data = session.get(
        "batch_csv",
        "row,probability,band,top_gap\n"
    )

    return Response(
        data,
        mimetype="text/csv",
        headers={
            "Content-Disposition":
            "attachment; filename=batch_results.csv"
        }
    )


# --------------------------------------------------
# APPLICATION START
# --------------------------------------------------

if __name__ == "__main__":

    debug_mode = (
        os.environ.get("FLASK_DEBUG", "0") == "1"
    )

    app.run(
        debug=debug_mode
    )
