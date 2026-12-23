"""Placement prediction and personalized learning recommendations."""
import json
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
model = joblib.load(ROOT / "model" / "model.pkl")
with open(ROOT / "model" / "benchmarks.json", encoding="utf-8") as f:
    bench = json.load(f)
with open(ROOT / "model" / "model_info.json", encoding="utf-8") as f:
    info = json.load(f)

ORDER = info.get("importance_order", list(bench))
FEATURES = list(bench)
LOWER_IS_BETTER = ["backlogs"]
LABELS = {
    "cgpa": "CGPA", "ssc_percent": "10th percentage", "hsc_percent": "12th percentage",
    "ug_percent": "Degree percentage", "aptitude_score": "Aptitude", "technical_score": "Technical skills",
    "communication_score": "Communication", "mock_interview_score": "Mock interview",
    "internships": "Internships", "certifications": "Certifications", "projects": "Projects",
    "backlogs": "Active backlogs", "extracurricular": "Extracurricular activities",
}
ADVICE = {
    "cgpa": "Strengthen core subjects with a weekly revision plan and solve previous semester questions.",
    "ssc_percent": "These marks are fixed. Focus on areas you can improve now: aptitude, technical skills and projects.",
    "hsc_percent": "These marks are fixed. Build evidence of current ability through projects, internships and interview practice.",
    "ug_percent": "These marks are fixed. Strengthen your profile with practical projects, technical preparation and internships.",
    "aptitude_score": "Practise quantitative aptitude, logical reasoning and verbal ability for 25 minutes each day.",
    "technical_score": "Revise programming fundamentals, OOP, DBMS, SQL and solve coding problems consistently.",
    "communication_score": "Practise a two-minute self-introduction, explain one project aloud and join group discussions.",
    "mock_interview_score": "Complete a mock interview every two weeks and write down the feedback and actions.",
    "internships": "Look for relevant virtual or short internships and document the work you complete.",
    "certifications": "Choose a focused course in Python, SQL, analytics or a relevant technical skill and finish its projects.",
    "projects": "Build a practical project, publish the code and prepare to explain the problem, approach and results.",
    "backlogs": "Prioritize clearing active backlogs and check eligibility criteria for each company you apply to.",
    "extracurricular": "Participate in a technical club, hackathon, volunteering activity or team project if it fits your schedule.",
}

# Learning destinations are grouped by access type. Course fees and audit terms can change;
# the destination pages show the current options before a learner enrols.
LEARNING_RESOURCES = {
    "communication_score": {
        "intro": "Build confidence in speaking, presentations, group discussions and interview answers.",
        "free": [
            {"name": "British Council – LearnEnglish", "provider": "British Council", "url": "https://learnenglish.britishcouncil.org/", "type": "Lessons and practice"},
            {"name": "Toastmasters – Find a club", "provider": "Toastmasters", "url": "https://www.toastmasters.org/find-a-club", "type": "Speaking practice"},
            {"name": "TED – Talks and ideas", "provider": "TED", "url": "https://www.ted.com/talks", "type": "Listening and speaking inspiration"},
        ],
        "paid": [{"name": "Coursera – Improving Communication Skills", "provider": "University of Pennsylvania", "url": "https://www.coursera.org/learn/wharton-communication-skills", "type": "Online course"}, {"name": "Udemy – Communication courses", "provider": "Udemy", "url": "https://www.udemy.com/topic/communication-skills/", "type": "Course catalogue"}],
    },
    "aptitude_score": {
        "intro": "Practise quantitative aptitude, logical reasoning, verbal ability and timed tests.",
        "free": [{"name": "IndiaBIX – Aptitude", "provider": "IndiaBIX", "url": "https://www.indiabix.com/aptitude/questions-and-answers/", "type": "Question practice"}, {"name": "IndiaBIX – Logical reasoning", "provider": "IndiaBIX", "url": "https://www.indiabix.com/logical-reasoning/questions-and-answers/", "type": "Question practice"}, {"name": "Khan Academy – Math", "provider": "Khan Academy", "url": "https://www.khanacademy.org/math", "type": "Lessons and exercises"}],
        "paid": [{"name": "Udemy – Quantitative aptitude", "provider": "Udemy", "url": "https://www.udemy.com/topic/quantitative-aptitude/", "type": "Course catalogue"}, {"name": "Testbook – Practice and test series", "provider": "Testbook", "url": "https://testbook.com/", "type": "Test preparation"}],
    },
    "technical_score": {
        "intro": "Strengthen programming, data structures, SQL, databases and technical interview fundamentals.",
        "free": [{"name": "freeCodeCamp", "provider": "freeCodeCamp", "url": "https://www.freecodecamp.org/learn/", "type": "Interactive learning"}, {"name": "GeeksforGeeks – Practice", "provider": "GeeksforGeeks", "url": "https://www.geeksforgeeks.org/practice/", "type": "Coding practice"}, {"name": "SQLBolt", "provider": "SQLBolt", "url": "https://sqlbolt.com/", "type": "Interactive SQL lessons"}],
        "paid": [{"name": "Coursera – Algorithms", "provider": "Coursera", "url": "https://www.coursera.org/specializations/algorithms", "type": "Specialization"}, {"name": "Udemy – Programming courses", "provider": "Udemy", "url": "https://www.udemy.com/courses/development/", "type": "Course catalogue"}],
    },
    "cgpa": {
        "intro": "Improve understanding of core subjects and build a steady revision routine.",
        "free": [{"name": "NPTEL – Online courses", "provider": "NPTEL", "url": "https://nptel.ac.in/courses", "type": "Academic courses"}, {"name": "MIT OpenCourseWare", "provider": "MIT", "url": "https://ocw.mit.edu/", "type": "Lecture materials"}],
        "paid": [{"name": "Coursera – University courses", "provider": "Coursera", "url": "https://www.coursera.org/courses", "type": "Course catalogue"}],
    },
    "mock_interview_score": {
        "intro": "Practise answering behavioural and technical questions and improve from structured feedback.",
        "free": [{"name": "Pramp – Peer mock interviews", "provider": "Pramp", "url": "https://www.pramp.com/", "type": "Peer practice"}, {"name": "InterviewBit – Interview preparation", "provider": "InterviewBit", "url": "https://www.interviewbit.com/", "type": "Interview practice"}],
        "paid": [{"name": "Interviewing.io", "provider": "Interviewing.io", "url": "https://interviewing.io/", "type": "Mock interview sessions"}, {"name": "Udemy – Interview preparation", "provider": "Udemy", "url": "https://www.udemy.com/topic/job-interview/", "type": "Course catalogue"}],
    },
    "internships": {
        "intro": "Find relevant opportunities and gain experience through guided projects or internships.",
        "free": [{"name": "AICTE Internship Portal", "provider": "AICTE", "url": "https://internship.aicte-india.org/", "type": "Internship opportunities"}, {"name": "Forage – Virtual job simulations", "provider": "Forage", "url": "https://www.theforage.com/", "type": "Virtual experience"}],
        "paid": [{"name": "Internshala – Trainings", "provider": "Internshala", "url": "https://trainings.internshala.com/", "type": "Training catalogue"}],
    },
    "certifications": {
        "intro": "Choose a relevant course and complete its practical exercises instead of collecting certificates only.",
        "free": [{"name": "Kaggle Learn", "provider": "Kaggle", "url": "https://www.kaggle.com/learn", "type": "Short courses"}, {"name": "Microsoft Learn", "provider": "Microsoft", "url": "https://learn.microsoft.com/training/", "type": "Learning paths"}, {"name": "Cisco Networking Academy", "provider": "Cisco", "url": "https://www.netacad.com/", "type": "Courses"}],
        "paid": [{"name": "Coursera – Professional Certificates", "provider": "Coursera", "url": "https://www.coursera.org/professional-certificates", "type": "Certificate catalogue"}, {"name": "Udemy – Certification courses", "provider": "Udemy", "url": "https://www.udemy.com/", "type": "Course catalogue"}],
    },
    "projects": {
        "intro": "Build a complete project, document it clearly and learn to explain your technical decisions.",
        "free": [{"name": "GitHub Skills", "provider": "GitHub", "url": "https://skills.github.com/", "type": "Guided projects"}, {"name": "freeCodeCamp – Projects", "provider": "freeCodeCamp", "url": "https://www.freecodecamp.org/learn/", "type": "Project-based learning"}],
        "paid": [{"name": "Udemy – Project-based courses", "provider": "Udemy", "url": "https://www.udemy.com/", "type": "Course catalogue"}],
    },
    "backlogs": {
        "intro": "Plan a realistic study schedule, clear pending subjects and confirm company backlog rules.",
        "free": [{"name": "NPTEL – Course materials", "provider": "NPTEL", "url": "https://nptel.ac.in/courses", "type": "Subject learning"}, {"name": "Khan Academy", "provider": "Khan Academy", "url": "https://www.khanacademy.org/", "type": "Concept revision"}],
        "paid": [{"name": "Udemy – Subject courses", "provider": "Udemy", "url": "https://www.udemy.com/", "type": "Course catalogue"}],
    },
    "ssc_percent": {
        "intro": "Past school marks cannot be changed. Focus on strengthening current skills and interview performance.",
        "free": [{"name": "IndiaBIX – Aptitude practice", "provider": "IndiaBIX", "url": "https://www.indiabix.com/", "type": "Practice"}, {"name": "Microsoft Learn", "provider": "Microsoft", "url": "https://learn.microsoft.com/training/", "type": "Technical learning"}],
        "paid": [{"name": "Coursera – Career skills", "provider": "Coursera", "url": "https://www.coursera.org/", "type": "Course catalogue"}],
    },
    "hsc_percent": {
        "intro": "Past school marks cannot be changed. Strengthen current technical skills, projects and communication.",
        "free": [{"name": "Kaggle Learn", "provider": "Kaggle", "url": "https://www.kaggle.com/learn", "type": "Practical courses"}, {"name": "freeCodeCamp", "provider": "freeCodeCamp", "url": "https://www.freecodecamp.org/learn/", "type": "Technical learning"}],
        "paid": [{"name": "Coursera – Career skills", "provider": "Coursera", "url": "https://www.coursera.org/", "type": "Course catalogue"}],
    },
    "ug_percent": {
        "intro": "Past degree marks cannot be changed. Use projects, internships and technical preparation to demonstrate current ability.",
        "free": [{"name": "NPTEL", "provider": "NPTEL", "url": "https://nptel.ac.in/courses", "type": "Academic learning"}, {"name": "GeeksforGeeks – Practice", "provider": "GeeksforGeeks", "url": "https://www.geeksforgeeks.org/practice/", "type": "Technical practice"}],
        "paid": [{"name": "Coursera – Professional Certificates", "provider": "Coursera", "url": "https://www.coursera.org/professional-certificates", "type": "Certificate catalogue"}],
    },
    "extracurricular": {
        "intro": "Develop teamwork and initiative through clubs, volunteering, hackathons and student activities.",
        "free": [{"name": "Devpost – Hackathons", "provider": "Devpost", "url": "https://devpost.com/hackathons", "type": "Hackathon opportunities"}, {"name": "Toastmasters – Find a club", "provider": "Toastmasters", "url": "https://www.toastmasters.org/find-a-club", "type": "Communication and teamwork"}],
        "paid": [{"name": "Coursera – Teamwork skills", "provider": "Coursera", "url": "https://www.coursera.org/", "type": "Course catalogue"}],
    },
}


def band_for(p):
    return "Ready" if p >= 70 else "Needs Improvement" if p >= 40 else "At-Risk"


def analyse(student):
    X = pd.DataFrame([student])[FEATURES].astype(float)
    p = round(float(model.predict_proba(X)[0][1]) * 100, 1)
    gaps = []
    for feature in ORDER:
        worse = student[feature] > bench[feature] if feature in LOWER_IS_BETTER else student[feature] < bench[feature]
        if worse:
            gaps.append(feature)
    gaps = gaps[:3]
    detail = [{"feature": f, "label": LABELS[f], "value": student[f], "benchmark": bench[f],
               "advice": ADVICE[f]} for f in gaps]
    if not detail:
        detail = [{"feature": "communication_score", "label": LABELS["communication_score"],
                   "value": student["communication_score"], "benchmark": bench["communication_score"],
                   "advice": "Keep practising interviews and maintain your current preparation."}]
    return {"probability": p, "band": band_for(p), "gaps": gaps,
            "advice": [d["advice"] for d in detail], "detail": detail}
