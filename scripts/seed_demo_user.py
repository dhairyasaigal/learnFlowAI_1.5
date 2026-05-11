import sys
import os
import json
from datetime import datetime, timedelta

# Add the parent directory to sys.path so we can import from the main app
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import database as db

def seed_demo_user():
    email = "judge@example.com"
    password = "password123"
    
    # 1. Create the user
    existing = db.get_user_by_email(email)
    if existing:
        print(f"User {email} already exists. Proceeding to add more dummy data or overwriting...")
        user_id = existing["id"]
    else:
        user_id = db.create_user(
            name="Demo Judge",
            email=email,
            password=password,
            stream="PCM"
        )
        print(f"Created user: {email} / {password}")

    # Set some impressive XP and Streak
    db.update_user_streak(user_id, 14) # 14 day streak
    db.update_streak_xp(user_id, 0, 450) # Give 450 XP (streak update adds to existing, we just pass 0 for streak to avoid adding)
    
    today_str = datetime.now().date().isoformat()
    db.update_last_login(user_id, today_str)

    # 2. Add Subjects
    subject_physics = db.create_subject(user_id, "Physics", "PCM", "JEE Advanced 2026", "2026-05-20", 12)
    subject_math = db.create_subject(user_id, "Mathematics", "PCM", "JEE Advanced 2026", "2026-05-21", 15)
    
    # 3. Add Topics
    topic_kinematics = db.create_topic(subject_physics, user_id, "Kinematics", 3.5)
    topic_thermo = db.create_topic(subject_physics, user_id, "Thermodynamics", 4.2)
    topic_calculus = db.create_topic(subject_math, user_id, "Integral Calculus", 4.8)
    topic_algebra = db.create_topic(subject_math, user_id, "Complex Numbers", 4.0)

    # 4. Add Quiz Attempts
    # Simulating a history of quiz attempts
    db.save_quiz_attempt(user_id, topic_kinematics, 80.0, 12.5, 4, 3)
    db.save_quiz_attempt(user_id, topic_kinematics, 95.0, 10.0, 5, 3)
    
    db.save_quiz_attempt(user_id, topic_thermo, 40.0, 15.0, 2, 4)
    db.save_quiz_attempt(user_id, topic_thermo, 65.0, 14.0, 3, 4)
    
    db.save_quiz_attempt(user_id, topic_calculus, 55.0, 20.0, 3, 5)

    # 5. Add Study Logs (to populate the Analytics/Logs)
    for i in range(10, 0, -1):
        log_date = (datetime.now() - timedelta(days=i)).date().isoformat()
        with db.get_db() as conn:
            conn.execute("""
                INSERT INTO study_logs (user_id, subject_id, topics_covered, study_time, quiz_score, days_skipped, self_rating, notes, date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (user_id, subject_physics, 2, 120.0, 75.0, 0, 4, "Revised basic formulas", log_date))

    # 6. Add Review Schedule (Forgetting Curve data)
    # Some due today (urgent), some due later
    today_date = datetime.now().date().isoformat()
    tomorrow_date = (datetime.now() + timedelta(days=1)).date().isoformat()
    
    db.upsert_review_schedule(user_id, topic_thermo, today_date, 0.45, 0, "critical", "Recall probability dropping rapidly.")
    db.upsert_review_schedule(user_id, topic_calculus, today_date, 0.55, 0, "warning", "Time for a spaced repetition review.")
    db.upsert_review_schedule(user_id, topic_kinematics, tomorrow_date, 0.85, 1, "safe", "Strong retention. Review later.")

    # 7. Add Backlog Alerts
    plan_physics = ["Revise Thermodynamics", "Practice 20 MCQs"]
    db.upsert_backlog_alert(user_id, subject_physics, 7.5, "High", "critical", "You are falling behind on Thermodynamics.", json.dumps(plan_physics))
    
    plan_math = ["Start Integral Calculus"]
    db.upsert_backlog_alert(user_id, subject_math, 3.0, "Low", "safe", "You are on track for Mathematics.", json.dumps(plan_math))

    # 8. Add Saved Study Plans
    dummy_plan = {
        "exam_name": "JEE Advanced 2026",
        "study_days": 45,
        "total_topics": 12,
        "daily_schedule": [
            {
                "day_number": 1,
                "date_label": "Mon, 10 May",
                "topics": [{"name": "Thermodynamics", "minutes": 50}],
                "estimated_minutes": 50
            }
        ],
        "backlog_severity": 4,
        "alert_level": "warning"
    }
    db.save_study_plan(user_id, subject_physics, json.dumps(dummy_plan))

    print("Successfully seeded all dummy data for demo user!")
    print("Email: judge@example.com")
    print("Password: password123")

if __name__ == "__main__":
    seed_demo_user()
