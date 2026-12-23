"""Comparative analysis: entered details vs assessment exam results."""
import json

from flask import Blueprint, abort, flash, redirect, render_template, session, url_for

from db import get_con
from recommender import ADVICE, FEATURES, LABELS, analyse

compare_bp = Blueprint("compare", __name__)

PASS_MARK = 60      # exam % needed to count as a strength
BIG_GAP = 15        # entered minus exam (points) that needs caution


@compare_bp.route("/compare")
@compare_bp.route("/compare/<int:attempt_id>")
def report(attempt_id=None):
    if "user_id" not in session:
        flash("Please log in first.", "warning")
        return redirect(url_for("login"))
    if session.get("role") != "student":
        abort(403)
    uid = session["user_id"]

    con = get_con()
    sql = "SELECT * FROM exam_attempts WHERE user_id=? AND status IN ('submitted','evaluated')"
    args = [uid]
    if attempt_id:
        sql += " AND id=?"
        args.append(attempt_id)
    exam = con.execute(sql + " ORDER BY id DESC LIMIT 1", args).fetchone()
    con.close()

    if not exam:
        flash("Complete the assessment exam to see your comparison.", "warning")
        return redirect(url_for("predict"))
    if not exam["entered_details"]:
        flash("This attempt has no saved copy of your details. Save your details again, "
              "then retake the exam.", "warning")
        return redirect(url_for("profile"))

    details = json.loads(exam["entered_details"])
    entered = {f: details[f] for f in FEATURES}
    technical = ((exam["technical_percentage"] or 0) + (exam["coding_percentage"] or 0)) / 2
    # (model feature, exam %, multiplier that turns the entered value into %)
    tested = [
        ("aptitude_score", exam["aptitude_percentage"] or 0, 1),
        ("technical_score", technical, 1),
        ("communication_score", exam["communication_percentage"] or 0, 10),
    ]

    verified = dict(entered)
    skills = []
    for feature, score, scale in tested:
        verified[feature] = max(score / scale, 1) if scale == 10 else score
        claimed = entered[feature] * scale
        gap = claimed - score
        if gap > BIG_GAP:
            status, tone = "Be careful", "risk"
        elif score >= PASS_MARK:
            status, tone = "Strength", "ready"
        else:
            status, tone = "Needs improvement", "improve"
        skills.append({"label": LABELS[feature], "entered": round(claimed), "exam": round(score),
                       "gap": round(gap), "status": status, "tone": tone,
                       "advice": ADVICE[feature]})

    before, after = analyse(entered), analyse(verified)
    return render_template(
        "compare.html", before=before, after=after, exam=exam, skills=skills,
        change=round(after["probability"] - before["probability"], 1),
        strengths=[s for s in skills if s["status"] == "Strength"],
        improve=sorted([s for s in skills if s["exam"] < PASS_MARK], key=lambda s: s["exam"]),
        careful=sorted([s for s in skills if s["gap"] > BIG_GAP], key=lambda s: -s["gap"]),
        pass_mark=PASS_MARK)
