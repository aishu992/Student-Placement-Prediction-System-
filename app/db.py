import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "database.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    email TEXT UNIQUE,
    password_hash TEXT,
    role TEXT CHECK(role IN ('student','coordinator'))
);

CREATE TABLE IF NOT EXISTS student_profiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER UNIQUE,
    cgpa REAL,
    ssc_percent REAL,
    hsc_percent REAL,
    ug_percent REAL,
    aptitude_score REAL,
    technical_score REAL,
    communication_score REAL,
    mock_interview_score REAL,
    internships INTEGER,
    certifications INTEGER,
    projects INTEGER,
    backlogs INTEGER,
    extracurricular INTEGER,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    probability REAL,
    band TEXT,
    gaps TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS exam_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,

    aptitude_answers TEXT,
    aptitude_correct INTEGER DEFAULT 0,
    aptitude_total INTEGER DEFAULT 8,
    aptitude_percentage REAL DEFAULT 0,

    technical_answers TEXT,
    technical_correct INTEGER DEFAULT 0,
    technical_total INTEGER DEFAULT 8,
    technical_percentage REAL DEFAULT 0,

    coding_answers TEXT,
    coding_correct INTEGER DEFAULT 0,
    coding_total INTEGER DEFAULT 8,
    coding_percentage REAL DEFAULT 0,

    communication_answers TEXT,
    communication_correct INTEGER DEFAULT 0,
    communication_total INTEGER DEFAULT 6,
    communication_percentage REAL DEFAULT 0,

    speaking_responses TEXT,
    speaking_score REAL,
    speaking_feedback TEXT,

    final_score REAL,

    status TEXT DEFAULT 'in_progress'
        CHECK(status IN ('in_progress', 'submitted', 'evaluated')),

    duration_seconds INTEGER DEFAULT 3000,
    started_at TEXT DEFAULT CURRENT_TIMESTAMP,
    submitted_at TEXT,

    warning_count INTEGER NOT NULL DEFAULT 0,
    is_paused INTEGER NOT NULL DEFAULT 0,
    last_warning_reason TEXT,
    terminated_reason TEXT,
    entered_details TEXT,

    FOREIGN KEY(user_id) REFERENCES users(id)
);

CREATE INDEX IF NOT EXISTS idx_exam_user
ON exam_attempts(user_id);

CREATE TABLE IF NOT EXISTS exam_violations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    attempt_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    warning_number INTEGER NOT NULL,
    violation_reason TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY(attempt_id) REFERENCES exam_attempts(id),
    FOREIGN KEY(user_id) REFERENCES users(id)
);

CREATE INDEX IF NOT EXISTS idx_violation_attempt
ON exam_violations(attempt_id);
"""


def add_missing_columns(con):
    """Safely add missing columns without deleting existing records."""

    existing = {
        row["name"]
        for row in con.execute(
            "PRAGMA table_info(exam_attempts)"
        ).fetchall()
    }

    new_columns = {
        "aptitude_answers": "TEXT",
        "aptitude_correct": "INTEGER DEFAULT 0",
        "aptitude_total": "INTEGER DEFAULT 8",
        "aptitude_percentage": "REAL DEFAULT 0",

        "coding_answers": "TEXT",
        "coding_correct": "INTEGER DEFAULT 0",
        "coding_total": "INTEGER DEFAULT 8",
        "coding_percentage": "REAL DEFAULT 0",

        "warning_count": "INTEGER NOT NULL DEFAULT 0",
        "is_paused": "INTEGER NOT NULL DEFAULT 0",
        "last_warning_reason": "TEXT",
        "terminated_reason": "TEXT",
        "entered_details": "TEXT"
    }

    for column, definition in new_columns.items():
        if column not in existing:
            con.execute(
                f"ALTER TABLE exam_attempts ADD COLUMN "
                f"{column} {definition}"
            )


def init_db(path=DB_PATH):
    """Initialize database and apply safe schema updates."""

    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row

    try:
        con.execute("PRAGMA foreign_keys = ON")

        con.executescript(SCHEMA)

        add_missing_columns(con)

        con.commit()

    except Exception:
        con.rollback()
        raise

    finally:
        con.close()


def get_con(path=DB_PATH):
    """Return a database connection."""

    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")

    return con


if __name__ == "__main__":
    init_db()

    print("Database initialized successfully!")
    print("Database location:", DB_PATH)
    print("Examination monitoring columns ready!")