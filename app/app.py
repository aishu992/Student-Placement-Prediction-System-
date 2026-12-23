"""Student Placement Prediction System - Flask website (Days 36-51)."""
import csv, io, os, re, sys
from functools import wraps
from pathlib import Path

import pandas as pd
from flask import (Flask, Response, flash, redirect, render_template, request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

sys.path.insert(0, str(Path(__file__).resolve().parent))
import db as dbmod
from db import get_con, init_db
from recommender import FEATURES, LABELS, LEARNING_RESOURCES, ADVICE, analyse, info
from exam import exam_bp
from compare import compare_bp

app = Flask(__name__)
app.register_blueprint(exam_bp)
app.register_blueprint(compare_bp)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-to-a-long-random-text")
init_db()

# allowed ranges: (min, max, is_int)
LIMITS = {
    "cgpa": (0, 10, False), "ssc_percent": (0, 100, False), "hsc_percent": (0, 100, False),
    "ug_percent": (0, 100, False), "aptitude_score": (0, 100, False), "technical_score": (0, 100, False),
    "communication_score": (1, 10, False), "mock_interview_score": (0, 100, False),
    "internships": (0, 3, True), "certifications": (0, 6, True), "projects": (0, 5, True),
    "backlogs": (0, 5, True), "extracurricular": (0, 1, True),
}


# ---------- make learning data available to every template ----------
@app.context_processor
def inject_learning_data():
    return {"LEARNING_RESOURCES": LEARNING_RESOURCES, "ADVICE": ADVICE}


# ---------- after the exam, go straight to the comparison page ----------
@app.before_request
def exam_result_to_compare():
    """Send /exam/result/<id> to /compare/<id>.
    To still see the old score page, open /exam/result/<id>?view=score"""
    m = re.fullmatch(r"/exam/result/(\d+)", request.path)
    if m and request.args.get("view") != "score":
        return redirect(f"/compare/{m.group(1)}")


# ---------- helpers ----------
def login_required(role=None):
    def deco(f):
        @wraps(f)
        def wrapper(*a, **k):
            if "user_id" not in session:
                flash("Please log in first.", "warning")
                return redirect(url_for("login"))
            if role and session.get("role") != role:
                flash("You do not have permission to open that page.", "danger")
                return redirect(url_for("home"))
            return f(*a, **k)
        return wrapper
    return deco


def validate(form):
    """Server-side validation. Returns (values_dict, errors_list)."""
    vals, errors = {}, []
    for f, (lo, hi, is_int) in LIMITS.items():
        raw = form.get(f)
        if f == "extracurricular" and raw in ("Yes", "No"):
            raw = "1" if raw == "Yes" else "0"
        try:
            v = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{LABELS[f]}: please enter a number.")
            continue
        if not (lo <= v <= hi):
            errors.append(f"{LABELS[f]} must be between {lo} and {hi}.")
            continue
        vals[f] = int(v) if is_int else v
    return vals, errors


def get_profile(uid):
    con = get_con()
    row = con.execute("SELECT * FROM student_profiles WHERE user_id=?", (uid,)).fetchone()
    con.close()
    return {f: row[f] for f in FEATURES} if row else None


def save_profile(uid, vals):
    con = get_con()
    exists = con.execute("SELECT 1 FROM student_profiles WHERE user_id=?", (uid,)).fetchone()
    if exists:
        sets = ", ".join(f"{f}=?" for f in FEATURES)
        con.execute(f"UPDATE student_profiles SET {sets}, updated_at=CURRENT_TIMESTAMP WHERE user_id=?",
                    [vals[f] for f in FEATURES] + [uid])
    else:
        cols = ", ".join(FEATURES)
        con.execute(f"INSERT INTO student_profiles (user_id, {cols}) VALUES (?, {','.join('?' * len(FEATURES))})",
                    [uid] + [vals[f] for f in FEATURES])
    con.commit(); con.close()


# ---------- public pages ----------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    comparison_path = Path(__file__).resolve().parent.parent / "report" / "model_comparison.csv"
    comparisons = pd.read_csv(comparison_path).to_dict("records") if comparison_path.exists() else []
    return render_template("about.html", info=info, labels=LABELS, comparisons=comparisons)


@app.route("/learn/<feature>")
@login_required("student")
def learn(feature):
    if feature not in LEARNING_RESOURCES:
        flash("That learning topic is not available.", "warning")
        return redirect(url_for("predict"))
    return render_template("learn.html", feature=feature, label=LABELS[feature],
                           advice=ADVICE[feature], resources=LEARNING_RESOURCES[feature])


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        pw = request.form.get("password", "")
        role = request.form.get("role", "student")
        if role not in ("student", "coordinator"):
            role = "student"
        if not name or "@" not in email or len(pw) < 6:
            flash("Enter a name, a valid e-mail and a password of at least 6 characters.", "danger")
            return render_template("register.html")
        con = get_con()
        try:
            con.execute("INSERT INTO users (name,email,password_hash,role) VALUES (?,?,?,?)",
                        (name, email, generate_password_hash(pw), role))
            con.commit()
        except Exception:
            flash("That e-mail is already registered.", "danger")
            return render_template("register.html")
        finally:
            con.close()
        flash("Account created. Please log in.", "success")
        return redirect(url_for("login"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        pw = request.form.get("password", "")
        con = get_con()
        u = con.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        con.close()
        if u and check_password_hash(u["password_hash"], pw):
            session.clear()
            session["user_id"], session["role"], session["name"] = u["id"], u["role"], u["name"]
            return redirect(url_for("dashboard" if u["role"] == "coordinator" else "profile"))
        flash("Wrong e-mail or password.", "danger")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out.", "info")
    return redirect(url_for("home"))


# ---------- student pages ----------
@app.route("/profile", methods=["GET", "POST"])
@login_required("student")
def profile():
    uid = session["user_id"]
    if request.method == "POST":
        vals, errors = validate(request.form)
        if errors:
            for e in errors:
                flash(e, "danger")
            return render_template("profile.html", p=request.form, limits=LIMITS, labels=LABELS, features=FEATURES)
        save_profile(uid, vals)
        flash("Details saved.", "success")
        return redirect(url_for("predict"))
    p = get_profile(uid) or {}
    if p:
        p["extracurricular"] = "Yes" if p["extracurricular"] else "No"
    return render_template("profile.html", p=p, limits=LIMITS, labels=LABELS, features=FEATURES)


@app.route("/predict", methods=["GET", "POST"])
@login_required("student")
def predict():
    uid = session["user_id"]
    prof = get_profile(uid)
    if not prof:
        flash("Please fill in your details first.", "warning")
        return redirect(url_for("profile"))
    result = analyse(prof)
    whatif = None
    form_vals = dict(prof)
    if request.method == "POST":                      # Day 45: what-if (not saved)
        vals, errors = validate(request.form)
        if errors:
            for e in errors:
                flash(e, "danger")
        else:
            form_vals = vals
            whatif = analyse(vals)
    else:                                             # normal visit: save to history
        con = get_con()
        con.execute("INSERT INTO predictions (user_id, probability, band, gaps) VALUES (?,?,?,?)",
                    (uid, result["probability"], result["band"], ",".join(result["gaps"])))
        con.commit(); con.close()
    return render_template("result.html", r=result, whatif=whatif, p=form_vals, limits=LIMITS,
                           labels=LABELS, features=FEATURES)


@app.route("/history")
@login_required("student")
def history():
    con = get_con()
    rows = con.execute("SELECT * FROM predictions WHERE user_id=? ORDER BY id DESC", (session["user_id"],)).fetchall()
    con.close()
    return render_template("history.html", rows=rows, labels=LABELS)


# ---------- coordinator pages ----------
@app.route("/dashboard")
@login_required("coordinator")
def dashboard():
    band = request.args.get("band", "")
    con = get_con()
    rows = con.execute("""
        SELECT u.name, u.email, p.probability, p.band, p.gaps, p.created_at FROM users u
        JOIN predictions p ON p.id = (SELECT MAX(id) FROM predictions WHERE user_id = u.id)
        WHERE u.role='student' ORDER BY p.probability ASC""").fetchall()
    con.close()
    if band in ("Ready", "Needs Improvement", "At-Risk"):
        rows = [r for r in rows if r["band"] == band]
    return render_template("dashboard.html", rows=rows, band=band, labels=LABELS)


def _batch_frame(file_storage):
    df = pd.read_csv(file_storage)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError("Missing column(s): " + ", ".join(missing))
    df = df[FEATURES].copy()
    if df["extracurricular"].dtype == object:
        df["extracurricular"] = df["extracurricular"].map({"Yes": 1, "No": 0})
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="raise")
    if df.isna().any().any():
        raise ValueError("The file has empty or non-numeric values.")
    return df


@app.route("/batch", methods=["GET", "POST"])
@login_required("coordinator")
def batch():
    if request.method == "POST":
        f = request.files.get("file")
        if not f or not f.filename.lower().endswith(".csv"):
            flash("Please choose a .csv file.", "danger")
            return redirect(url_for("batch"))
        try:
            df = _batch_frame(f)
        except Exception as e:
            flash(f"Could not read file: {e}", "danger")
            return redirect(url_for("batch"))
        out = []
        for i, row in df.iterrows():
            r = analyse(row.to_dict())
            out.append({"row": i + 1, "probability": r["probability"], "band": r["band"],
                        "top_gap": LABELS[r["gaps"][0]] if r["gaps"] else "-"})
        session["batch_csv"] = pd.DataFrame(out).to_csv(index=False)
        bands = pd.Series([o["band"] for o in out]).value_counts().reindex(
            ["Ready", "Needs Improvement", "At-Risk"], fill_value=0)
        gap_counts = pd.Series([o["top_gap"] for o in out if o["top_gap"] != "-"]).value_counts().head(6)
        return render_template("batch.html", results=out, bands=bands.to_dict(), gaps=gap_counts.to_dict())
    return render_template("batch.html", results=None)


@app.route("/batch/download")
@login_required("coordinator")
def batch_download():
    data = session.get("batch_csv", "row,probability,band,top_gap\n")
    return Response(data, mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=batch_results.csv"})


if __name__ == "__main__":
    app.run(debug=True)
