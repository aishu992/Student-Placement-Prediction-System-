
import json

from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash,
    jsonify
)

from db import get_con

from exam_content import (
    APTITUDE_QUESTIONS,
    TECHNICAL_QUESTIONS,
    CODING_QUESTIONS,
    COMMUNICATION_QUESTIONS
)


exam_bp = Blueprint("exam", __name__)

MAX_WARNINGS = 3


# -------------------------------------------------
# STUDENT AUTHENTICATION
# -------------------------------------------------

def student_required():
    return (
        "user_id" in session
        and session.get("role") == "student"
    )


# -------------------------------------------------
# CALCULATE SECTION SCORE
# -------------------------------------------------

def calculate_section(questions, form, field_name):

    answers = []
    correct = 0

    for index, question in enumerate(questions):

        selected = form.get(f"{field_name}_{index}")

        if selected is not None and str(selected).isdigit():

            selected_index = int(selected)

            if 0 <= selected_index < len(question["options"]):

                answers.append(selected_index)

                if selected_index == question["answer"]:
                    correct += 1

            else:
                answers.append(None)

        else:
            answers.append(None)

    total = len(questions)

    percentage = (
        round((correct / total) * 100, 2)
        if total else 0
    )

    return answers, correct, total, percentage


# -------------------------------------------------
# SAVE EXAMINATION RESULT
# -------------------------------------------------

def save_exam_result(
    con,
    attempt_id,
    uid,
    form,
    terminated_reason=None
):

    aptitude = calculate_section(
        APTITUDE_QUESTIONS,
        form,
        "aptitude"
    )

    technical = calculate_section(
        TECHNICAL_QUESTIONS,
        form,
        "technical"
    )

    coding = calculate_section(
        CODING_QUESTIONS,
        form,
        "coding"
    )

    communication = calculate_section(
        COMMUNICATION_QUESTIONS,
        form,
        "communication"
    )

    (
        aptitude_answers,
        aptitude_correct,
        aptitude_total,
        aptitude_percentage
    ) = aptitude

    (
        technical_answers,
        technical_correct,
        technical_total,
        technical_percentage
    ) = technical

    (
        coding_answers,
        coding_correct,
        coding_total,
        coding_percentage
    ) = coding

    (
        communication_answers,
        communication_correct,
        communication_total,
        communication_percentage
    ) = communication

    # Overall assessment score

    section_percentages = [
        aptitude_percentage,
        technical_percentage,
        coding_percentage,
        communication_percentage
    ]

    final_score = round(
        sum(section_percentages) / len(section_percentages),
        2
    )

    # Save examination results.

    con.execute(
        """
        UPDATE exam_attempts
        SET
            aptitude_answers = ?,
            aptitude_correct = ?,
            aptitude_total = ?,
            aptitude_percentage = ?,

            technical_answers = ?,
            technical_correct = ?,
            technical_total = ?,
            technical_percentage = ?,

            coding_answers = ?,
            coding_correct = ?,
            coding_total = ?,
            coding_percentage = ?,

            communication_answers = ?,
            communication_correct = ?,
            communication_total = ?,
            communication_percentage = ?,

            final_score = ?,
            status = 'submitted',
            is_paused = 1,
            terminated_reason = ?,
            submitted_at = CURRENT_TIMESTAMP

        WHERE id = ? AND user_id = ?
        """,
        (
            json.dumps(aptitude_answers),
            aptitude_correct,
            aptitude_total,
            aptitude_percentage,

            json.dumps(technical_answers),
            technical_correct,
            technical_total,
            technical_percentage,

            json.dumps(coding_answers),
            coding_correct,
            coding_total,
            coding_percentage,

            json.dumps(communication_answers),
            communication_correct,
            communication_total,
            communication_percentage,

            final_score,
            terminated_reason,
            attempt_id,
            uid
        )
    )

    # Keep a copy of what the student entered, for the comparison.
    # The profile itself is not overwritten with exam scores.

    profile = con.execute(
        "SELECT * FROM student_profiles WHERE user_id = ?",
        (uid,)
    ).fetchone()

    if profile:
        con.execute(
            "UPDATE exam_attempts SET entered_details = ? "
            "WHERE id = ? AND user_id = ?",
            (json.dumps(dict(profile)), attempt_id, uid)
        )

    return final_score


# -------------------------------------------------
# GET STUDENT'S OWN EXAM ATTEMPT
# -------------------------------------------------

def get_owned_attempt(con, attempt_id, uid):

    return con.execute(
        """
        SELECT *
        FROM exam_attempts
        WHERE id = ? AND user_id = ?
        """,
        (attempt_id, uid)
    ).fetchone()


# -------------------------------------------------
# START / RESUME EXAMINATION
# -------------------------------------------------

@exam_bp.route("/exam", methods=["GET", "POST"])
def take_exam():

    if not student_required():

        flash(
            "Please log in as a student to take the assessment.",
            "warning"
        )

        return redirect(url_for("login"))

    uid = session["user_id"]

    # ---------------------------------------------
    # GET: DISPLAY EXAMINATION QUESTIONS
    # ---------------------------------------------

    if request.method == "GET":

        con = get_con()

        try:

            # Find an existing active attempt.

            attempt = con.execute(
                """
                SELECT *
                FROM exam_attempts
                WHERE user_id = ?
                AND status = 'in_progress'
                ORDER BY id DESC
                LIMIT 1
                """,
                (uid,)
            ).fetchone()

            # Create a new attempt if necessary.

            if attempt is None:

                cursor = con.execute(
                    """
                    INSERT INTO exam_attempts (user_id)
                    VALUES (?)
                    """,
                    (uid,)
                )

                attempt_id = cursor.lastrowid

                con.commit()

                attempt = get_owned_attempt(
                    con,
                    attempt_id,
                    uid
                )

            if attempt is None:

                flash(
                    "Unable to create examination attempt.",
                    "danger"
                )

                return redirect(url_for("exam.take_exam"))

            # Check maximum warnings.

            if attempt["warning_count"] >= MAX_WARNINGS:

                return redirect(
                    url_for(
                        "exam.exam_result",
                        attempt_id=attempt["id"]
                    )
                )

            # IMPORTANT:
            # These variable names must match exam.html.

            return render_template(
                "exam.html",

                aptitude_questions=APTITUDE_QUESTIONS,
                technical_questions=TECHNICAL_QUESTIONS,
                coding_questions=CODING_QUESTIONS,
                communication_questions=COMMUNICATION_QUESTIONS,

                attempt_id=attempt["id"],
                warning_count=attempt["warning_count"],
                is_paused=attempt["is_paused"],
                max_warnings=MAX_WARNINGS
            )

        finally:

            con.close()

    # ---------------------------------------------
    # POST: SUBMIT EXAMINATION
    # ---------------------------------------------

    try:

        attempt_id = int(
            request.form.get("attempt_id", "")
        )

    except (ValueError, TypeError):

        flash("Invalid examination attempt.", "danger")

        return redirect(url_for("exam.take_exam"))

    con = get_con()

    try:

        con.execute("BEGIN IMMEDIATE")

        attempt = get_owned_attempt(
            con,
            attempt_id,
            uid
        )

        if (
            not attempt
            or attempt["status"] != "in_progress"
            or attempt["is_paused"]
            or attempt["warning_count"] >= MAX_WARNINGS
        ):

            con.rollback()

            flash(
                "This examination is paused, terminated or already submitted.",
                "danger"
            )

            return redirect(url_for("exam.take_exam"))

        # Calculate and save all section results.

        save_exam_result(
            con,
            attempt_id,
            uid,
            request.form
        )

        con.commit()

    except Exception:

        con.rollback()

        raise

    finally:

        con.close()

    return redirect(
        url_for(
            "exam.exam_result",
            attempt_id=attempt_id
        )
    )


# -------------------------------------------------
# RECORD EXAMINATION VIOLATION
# -------------------------------------------------

@exam_bp.route("/exam/violation", methods=["POST"])
def record_violation():

    if not student_required():

        return jsonify({
            "success": False,
            "message": "Please log in again."
        }), 401

    data = request.get_json(silent=True) or {}

    try:

        attempt_id = int(data.get("attempt_id"))

    except (ValueError, TypeError):

        return jsonify({
            "success": False,
            "message": "Invalid attempt."
        }), 400

    reason = str(
        data.get("reason", "Monitoring violation")
    ).strip()

    reason = reason[:150] or "Monitoring violation"

    answers = data.get("answers", {})

    if not isinstance(answers, dict):
        answers = {}

    uid = session["user_id"]

    con = get_con()

    try:

        con.execute("BEGIN IMMEDIATE")

        attempt = get_owned_attempt(
            con,
            attempt_id,
            uid
        )

        if not attempt or attempt["status"] != "in_progress":

            con.rollback()

            return jsonify({
                "success": False,
                "message": "Exam is not active."
            }), 409

        if attempt["warning_count"] >= MAX_WARNINGS:

            con.rollback()

            return jsonify({
                "success": False,
                "terminated": True,
                "warning_count": MAX_WARNINGS
            }), 409

        new_count = attempt["warning_count"] + 1

        # Save violation record.

        con.execute(
            """
            INSERT INTO exam_violations
            (
                attempt_id,
                user_id,
                warning_number,
                violation_reason
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                attempt_id,
                uid,
                new_count,
                reason
            )
        )

        # Pause examination.

        con.execute(
            """
            UPDATE exam_attempts
            SET
                warning_count = ?,
                is_paused = 1,
                last_warning_reason = ?
            WHERE id = ? AND user_id = ?
            """,
            (
                new_count,
                reason,
                attempt_id,
                uid
            )
        )

        # Terminate after maximum warnings.

        if new_count == MAX_WARNINGS:

            save_exam_result(
                con,
                attempt_id,
                uid,
                answers,
                terminated_reason=reason
            )

            con.commit()

            return jsonify({
                "success": True,
                "terminated": True,
                "warning_count": new_count,
                "message": (
                    "Maximum warnings reached. "
                    "Examination terminated."
                )
            })

        con.commit()

        return jsonify({
            "success": True,
            "terminated": False,
            "paused": True,
            "warning_count": new_count,
            "max_warnings": MAX_WARNINGS,
            "reason": reason,
            "message": f"Warning {new_count}: Examination paused."
        })

    except Exception:

        con.rollback()

        raise

    finally:

        con.close()


# -------------------------------------------------
# RESUME EXAMINATION
# -------------------------------------------------

@exam_bp.route("/exam/resume", methods=["POST"])
def resume_exam():

    if not student_required():

        return jsonify({
            "success": False,
            "message": "Please log in again."
        }), 401

    data = request.get_json(silent=True) or {}

    try:

        attempt_id = int(data.get("attempt_id"))

    except (ValueError, TypeError):

        return jsonify({
            "success": False,
            "message": "Invalid attempt."
        }), 400

    uid = session["user_id"]

    con = get_con()

    try:

        con.execute("BEGIN IMMEDIATE")

        attempt = get_owned_attempt(
            con,
            attempt_id,
            uid
        )

        if not attempt or attempt["status"] != "in_progress":

            con.rollback()

            return jsonify({
                "success": False,
                "message": "Exam is no longer active."
            }), 409

        if attempt["warning_count"] >= MAX_WARNINGS:

            con.rollback()

            return jsonify({
                "success": False,
                "terminated": True
            }), 409

        if not attempt["is_paused"]:

            con.rollback()

            return jsonify({
                "success": False,
                "message": "Exam is not paused."
            }), 409

        con.execute(
            """
            UPDATE exam_attempts
            SET is_paused = 0
            WHERE id = ? AND user_id = ?
            """,
            (
                attempt_id,
                uid
            )
        )

        con.commit()

        return jsonify({
            "success": True,
            "message": "Examination resumed."
        })

    except Exception:

        con.rollback()

        raise

    finally:

        con.close()


# -------------------------------------------------
# EXAMINATION RESULT
# -------------------------------------------------

@exam_bp.route("/exam/result/<int:attempt_id>")
def exam_result(attempt_id):

    if not student_required():

        flash(
            "Please log in first.",
            "warning"
        )

        return redirect(url_for("login"))

    con = get_con()

    try:

        result = get_owned_attempt(
            con,
            attempt_id,
            session["user_id"]
        )

    finally:

        con.close()

    if not result:

        flash(
            "Exam result not found.",
            "danger"
        )

        return redirect(url_for("exam.take_exam"))

    if result["status"] == "in_progress":

        return redirect(url_for("exam.take_exam"))

    return render_template(
        "exam_result.html",
        result=result
    )
