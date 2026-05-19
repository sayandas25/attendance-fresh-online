
import sqlite3
import pickle
import hashlib
from datetime import datetime, date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import plotly.express as px


APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
FACE_DIR = DATA_DIR / "student_faces"
DB_PATH = DATA_DIR / "attendance.db"

DATA_DIR.mkdir(exist_ok=True)
FACE_DIR.mkdir(exist_ok=True)


def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def hash_password(password):
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def ensure_column(conn, table, column, definition):
    existing = [row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()]
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_db():
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL,
        full_name TEXT,
        created_at TEXT NOT NULL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS classes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        class_name TEXT NOT NULL,
        section TEXT,
        UNIQUE(class_name, section)
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS subjects (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        subject_name TEXT UNIQUE NOT NULL,
        active INTEGER DEFAULT 1,
        created_at TEXT NOT NULL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_code TEXT UNIQUE NOT NULL,
        full_name TEXT NOT NULL,
        class_id INTEGER NOT NULL,
        guardian_contact TEXT,
        email TEXT,
        face_image_path TEXT,
        face_encoding BLOB,
        active INTEGER DEFAULT 1,
        created_at TEXT NOT NULL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id INTEGER NOT NULL,
        class_id INTEGER NOT NULL,
        subject_id INTEGER,
        attendance_date TEXT NOT NULL,
        attendance_time TEXT NOT NULL,
        status TEXT NOT NULL,
        confidence REAL,
        source TEXT,
        created_at TEXT NOT NULL,
        notification_status TEXT DEFAULT 'Not generated',
        notification_time TEXT,
        UNIQUE(student_id, class_id, attendance_date, subject_id)
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS notifications (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id INTEGER NOT NULL,
        class_id INTEGER NOT NULL,
        subject_id INTEGER,
        attendance_date TEXT NOT NULL,
        recipient_name TEXT,
        recipient_phone TEXT,
        recipient_email TEXT,
        message TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """)

    for col, definition in [
        ("gender", "TEXT"),
        ("date_of_birth", "TEXT"),
        ("parent_name", "TEXT"),
        ("parent_phone", "TEXT"),
        ("parent_email", "TEXT"),
        ("address", "TEXT"),
        ("emergency_contact", "TEXT"),
        ("admission_year", "TEXT"),
        ("remarks", "TEXT")
    ]:
        ensure_column(conn, "students", col, definition)

    for col, definition in [
        ("subject_id", "INTEGER"),
        ("notification_status", "TEXT DEFAULT 'Not generated'"),
        ("notification_time", "TEXT")
    ]:
        ensure_column(conn, "attendance", col, definition)

    cur.execute("SELECT COUNT(*) FROM users")
    if cur.fetchone()[0] == 0:
        cur.execute("""
        INSERT INTO users(username, password_hash, role, full_name, created_at)
        VALUES (?, ?, ?, ?, ?)
        """, ("admin", hash_password("admin123"), "admin", "System Administrator", datetime.now().isoformat(timespec="seconds")))

    cur.execute("SELECT COUNT(*) FROM subjects")
    if cur.fetchone()[0] == 0:
        cur.execute("""
        INSERT INTO subjects(subject_name, active, created_at)
        VALUES (?, 1, ?)
        """, ("General Attendance", datetime.now().isoformat(timespec="seconds")))

    conn.commit()
    conn.close()


def authenticate(username, password):
    conn = get_conn()
    row = conn.execute(
        "SELECT id, username, role, full_name FROM users WHERE username=? AND password_hash=?",
        (username, hash_password(password))
    ).fetchone()
    conn.close()
    if row:
        return {"id": row[0], "username": row[1], "role": row[2], "full_name": row[3]}
    return None


def make_face_descriptor(image: Image.Image):
    img = image.convert("L")
    w, h = img.size
    crop = img.crop((int(w * 0.22), int(h * 0.12), int(w * 0.78), int(h * 0.88)))
    crop = crop.resize((96, 96))
    arr = np.array(crop).astype("float32")
    arr = (arr - arr.mean()) / (arr.std() + 1e-6)
    vec = np.concatenate([arr.flatten(), arr.mean(axis=1), arr.mean(axis=0)]).astype("float32")
    return vec / (np.linalg.norm(vec) + 1e-6)


def cosine_similarity(a, b):
    a = np.asarray(a, dtype="float32")
    b = np.asarray(b, dtype="float32")
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6))


def save_face_image(student_code, image):
    safe_code = "".join(c for c in student_code if c.isalnum() or c in ["_", "-"])
    path = FACE_DIR / f"{safe_code}_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
    image.convert("RGB").save(path)
    return str(path)


def add_class(class_name, section):
    conn = get_conn()
    conn.execute("INSERT OR IGNORE INTO classes(class_name, section) VALUES (?, ?)", (class_name.strip(), section.strip()))
    conn.commit()
    conn.close()


def add_subject(subject_name):
    conn = get_conn()
    conn.execute(
        "INSERT OR IGNORE INTO subjects(subject_name, active, created_at) VALUES (?, 1, ?)",
        (subject_name.strip(), datetime.now().isoformat(timespec="seconds"))
    )
    conn.commit()
    conn.close()


def get_classes():
    conn = get_conn()
    df = pd.read_sql_query("SELECT id, class_name, COALESCE(section, '') AS section FROM classes ORDER BY class_name, section", conn)
    conn.close()
    return df


def get_subjects():
    conn = get_conn()
    df = pd.read_sql_query("SELECT id, subject_name FROM subjects WHERE active=1 ORDER BY subject_name", conn)
    conn.close()
    return df


def enroll_student(data, image):
    try:
        descriptor = make_face_descriptor(image)
        image_path = save_face_image(data["student_code"], image)
    except Exception as e:
        return False, f"Could not process face image: {e}"

    conn = get_conn()
    try:
        conn.execute("""
        INSERT INTO students(
            student_code, full_name, class_id, gender, date_of_birth,
            parent_name, parent_phone, parent_email, guardian_contact, email,
            address, emergency_contact, admission_year, remarks,
            face_image_path, face_encoding, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data["student_code"], data["full_name"], data["class_id"], data.get("gender"),
            data.get("date_of_birth"), data.get("parent_name"), data.get("parent_phone"),
            data.get("parent_email"), data.get("guardian_contact"), data.get("email"),
            data.get("address"), data.get("emergency_contact"), data.get("admission_year"),
            data.get("remarks"), image_path, pickle.dumps(descriptor),
            datetime.now().isoformat(timespec="seconds")
        ))
        conn.commit()
        return True, "Student registered successfully."
    except sqlite3.IntegrityError:
        return False, "Student ID already exists."
    finally:
        conn.close()


def get_students(class_id=None):
    conn = get_conn()
    query = """
    SELECT s.id, s.student_code, s.full_name, c.class_name, c.section,
           s.gender, s.date_of_birth, s.parent_name, s.parent_phone, s.parent_email,
           s.guardian_contact, s.email, s.address, s.emergency_contact,
           s.admission_year, s.remarks, s.active
    FROM students s
    JOIN classes c ON s.class_id=c.id
    """
    params = []
    if class_id:
        query += " WHERE s.class_id=?"
        params.append(class_id)
    query += " ORDER BY c.class_name, c.section, s.full_name"
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df


def identify_student(class_id, image, threshold=0.56):
    captured = make_face_descriptor(image)
    conn = get_conn()
    rows = conn.execute("""
    SELECT id, student_code, full_name, face_encoding
    FROM students
    WHERE class_id=? AND active=1 AND face_encoding IS NOT NULL
    """, (class_id,)).fetchall()
    conn.close()

    if not rows:
        return None, 0.0, "No enrolled students found in this class."

    best, best_score = None, -1.0
    for student_id, student_code, full_name, enc_blob in rows:
        stored = pickle.loads(enc_blob)
        score = cosine_similarity(captured, stored)
        if score > best_score:
            best_score = score
            best = {"student_id": student_id, "student_code": student_code, "full_name": full_name}

    if best_score >= threshold:
        return best, best_score, f"Matched with confidence score {best_score:.3f}."
    return None, best_score, f"No confident match. Best score was {best_score:.3f}."


def mark_present(student_id, class_id, subject_id, confidence):
    now = datetime.now()
    conn = get_conn()
    conn.execute("""
    INSERT OR REPLACE INTO attendance(
        student_id, class_id, subject_id, attendance_date, attendance_time,
        status, confidence, source, created_at, notification_status
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        student_id, class_id, subject_id, now.date().isoformat(), now.strftime("%H:%M:%S"),
        "Present", float(confidence), "Webcam AI matching", now.isoformat(timespec="seconds"), "Not required"
    ))
    conn.commit()
    conn.close()


def mark_absentees(class_id, subject_id, attendance_date):
    conn = get_conn()
    students = conn.execute("SELECT id FROM students WHERE class_id=? AND active=1", (class_id,)).fetchall()

    for (student_id,) in students:
        exists = conn.execute("""
        SELECT id FROM attendance
        WHERE student_id=? AND class_id=? AND attendance_date=? AND COALESCE(subject_id, 0)=COALESCE(?, 0)
        """, (student_id, class_id, attendance_date, subject_id)).fetchone()

        if not exists:
            conn.execute("""
            INSERT INTO attendance(
                student_id, class_id, subject_id, attendance_date, attendance_time,
                status, confidence, source, created_at, notification_status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                student_id, class_id, subject_id, attendance_date,
                datetime.now().strftime("%H:%M:%S"), "Absent", None,
                "Finalized absentee", datetime.now().isoformat(timespec="seconds"), "Pending"
            ))

    conn.commit()
    conn.close()


def generate_absent_notifications(class_id, subject_id, attendance_date):
    conn = get_conn()
    rows = conn.execute("""
    SELECT a.id, s.id, s.student_code, s.full_name, s.parent_name, s.parent_phone, s.parent_email,
           c.class_name, c.section, COALESCE(sub.subject_name, 'General Attendance') AS subject_name,
           a.attendance_date
    FROM attendance a
    JOIN students s ON a.student_id=s.id
    JOIN classes c ON a.class_id=c.id
    LEFT JOIN subjects sub ON a.subject_id=sub.id
    WHERE a.status='Absent'
      AND a.class_id=?
      AND a.attendance_date=?
      AND COALESCE(a.subject_id, 0)=COALESCE(?, 0)
      AND COALESCE(a.notification_status, 'Pending') IN ('Pending', 'Not generated')
    """, (class_id, attendance_date, subject_id)).fetchall()

    count = 0
    now = datetime.now().isoformat(timespec="seconds")

    for row in rows:
        attendance_id, student_id, student_code, full_name, parent_name, parent_phone, parent_email, class_name, section, subject_name, att_date = row
        class_label = f"{class_name} - {section}" if section else class_name
        recipient = parent_name or "Parent/Guardian"
        message = (
            f"Dear {recipient}, your child {full_name} ({student_code}) was marked absent "
            f"for {subject_name} in {class_label} on {att_date}. "
            "Please contact the school if this information needs correction."
        )

        conn.execute("""
        INSERT INTO notifications(
            student_id, class_id, subject_id, attendance_date,
            recipient_name, recipient_phone, recipient_email, message, status, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (student_id, class_id, subject_id, attendance_date, recipient, parent_phone, parent_email, message, "Generated", now))

        conn.execute("UPDATE attendance SET notification_status='Generated', notification_time=? WHERE id=?", (now, attendance_id))
        count += 1

    conn.commit()
    conn.close()
    return count


def attendance_report(start_date, end_date, class_id=None, subject_id=None, status=None):
    conn = get_conn()
    query = """
    SELECT a.attendance_date, a.attendance_time, s.student_code, s.full_name,
           c.class_name, c.section, COALESCE(sub.subject_name, 'General Attendance') AS subject_name,
           a.status, ROUND(a.confidence, 3) AS confidence, a.notification_status,
           a.notification_time, a.source,
           s.parent_name, s.parent_phone, s.parent_email
    FROM attendance a
    JOIN students s ON a.student_id=s.id
    JOIN classes c ON a.class_id=c.id
    LEFT JOIN subjects sub ON a.subject_id=sub.id
    WHERE a.attendance_date BETWEEN ? AND ?
    """
    params = [start_date, end_date]
    if class_id:
        query += " AND a.class_id=?"
        params.append(class_id)
    if subject_id:
        query += " AND a.subject_id=?"
        params.append(subject_id)
    if status and status != "All":
        query += " AND a.status=?"
        params.append(status)
    query += " ORDER BY a.attendance_date DESC, c.class_name, sub.subject_name, s.full_name"
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df


def notification_report(start_date, end_date, class_id=None, subject_id=None):
    conn = get_conn()
    query = """
    SELECT n.created_at, n.attendance_date, s.student_code, s.full_name,
           c.class_name, c.section, COALESCE(sub.subject_name, 'General Attendance') AS subject_name,
           n.recipient_name, n.recipient_phone, n.recipient_email,
           n.message, n.status
    FROM notifications n
    JOIN students s ON n.student_id=s.id
    JOIN classes c ON n.class_id=c.id
    LEFT JOIN subjects sub ON n.subject_id=sub.id
    WHERE n.attendance_date BETWEEN ? AND ?
    """
    params = [start_date, end_date]
    if class_id:
        query += " AND n.class_id=?"
        params.append(class_id)
    if subject_id:
        query += " AND n.subject_id=?"
        params.append(subject_id)
    query += " ORDER BY n.created_at DESC"
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df


def class_selector(label="Select class", include_all=False):
    classes = get_classes()
    if classes.empty:
        st.warning("No class found. Please create a class first.")
        return None, None
    classes["display"] = classes["class_name"] + classes["section"].apply(lambda x: f" - {x}" if x else "")
    options = classes["display"].tolist()
    if include_all:
        options = ["All classes"] + options
    selected = st.selectbox(label, options)
    if selected == "All classes":
        return None, selected
    return int(classes.loc[classes["display"] == selected, "id"].iloc[0]), selected


def subject_selector(label="Select subject", include_all=False):
    subjects = get_subjects()
    if subjects.empty:
        st.warning("No subject found. Please create a subject first.")
        return None, None
    options = subjects["subject_name"].tolist()
    if include_all:
        options = ["All subjects"] + options
    selected = st.selectbox(label, options)
    if selected == "All subjects":
        return None, selected
    return int(subjects.loc[subjects["subject_name"] == selected, "id"].iloc[0]), selected


def get_period_dates(period):
    today = date.today()
    if period == "Today":
        return today, today
    if period == "Last 7 days":
        return today - timedelta(days=6), today
    if period == "Last 30 days":
        return today - timedelta(days=29), today
    if period == "Current month":
        return today.replace(day=1), today
    if period == "Current academic year":
        start_year = today.year if today.month >= 4 else today.year - 1
        return date(start_year, 4, 1), today
    return today, today


def login_screen():
    st.title("AI Attendance System")
    st.caption("Webcam enrollment, subject-wise attendance, reports, and absentee notifications")
    with st.form("login"):
        username = st.text_input("Username", value="admin")
        password = st.text_input("Password", value="admin123", type="password")
        submit = st.form_submit_button("Login")
    if submit:
        user = authenticate(username, password)
        if user:
            st.session_state.user = user
            st.rerun()
        else:
            st.error("Invalid username or password.")
    st.info("Default login: admin / admin123")


def dashboard_page():
    st.header("Dashboard")
    today = date.today().isoformat()
    df = attendance_report(today, today)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Records today", len(df))
    col2.metric("Present today", int((df["status"] == "Present").sum()) if not df.empty else 0)
    col3.metric("Absent today", int((df["status"] == "Absent").sum()) if not df.empty else 0)
    col4.metric("Notifications pending", int((df["notification_status"] == "Pending").sum()) if not df.empty else 0)
    if not df.empty:
        fig = px.histogram(df, x="status", color="status", title="Today's Attendance")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No attendance marked today yet.")


def admin_page():
    st.header("Admin Panel")
    tab1, tab2, tab3, tab4 = st.tabs(["Create class", "Create subject", "Register student", "View students"])

    with tab1:
        with st.form("class_form"):
            class_name = st.text_input("Class name", placeholder="Example: Grade 10")
            section = st.text_input("Section", placeholder="Example: A")
            submit = st.form_submit_button("Save class")
        if submit:
            if class_name.strip():
                add_class(class_name, section)
                st.success("Class saved.")
            else:
                st.error("Class name is required.")

    with tab2:
        with st.form("subject_form"):
            subject_name = st.text_input("Subject name", placeholder="Example: Mathematics")
            submit_subject = st.form_submit_button("Save subject")
        if submit_subject:
            if subject_name.strip():
                add_subject(subject_name)
                st.success("Subject saved.")
            else:
                st.error("Subject name is required.")
        st.dataframe(get_subjects(), use_container_width=True)

    with tab3:
        class_id, class_label = class_selector()
        st.info("Recommended: use laptop webcam for database entry and attendance to keep camera resolution and lighting consistent.")

        with st.form("student_details_form"):
            col1, col2 = st.columns(2)
            with col1:
                student_code = st.text_input("Student ID / Roll number")
                full_name = st.text_input("Student full name")
                gender = st.selectbox("Gender", ["", "Female", "Male", "Other"])
                dob = st.date_input("Date of birth", value=None)
                admission_year = st.text_input("Admission year", placeholder="Example: 2026")
            with col2:
                parent_name = st.text_input("Parent/guardian name")
                parent_phone = st.text_input("Parent phone number")
                parent_email = st.text_input("Parent email")
                guardian_contact = st.text_input("Alternative guardian contact")
                email = st.text_input("Student email, if available")
            address = st.text_area("Address")
            emergency_contact = st.text_input("Emergency contact")
            remarks = st.text_area("Remarks / administrative notes")
            save_details = st.form_submit_button("Save student details")

        if save_details:
            if not class_id or not student_code.strip() or not full_name.strip():
                st.error("Class, student ID, and student name are required.")
            else:
                st.session_state.pending_student = {
                    "student_code": student_code.strip(),
                    "full_name": full_name.strip(),
                    "class_id": class_id,
                    "gender": gender,
                    "date_of_birth": dob.isoformat() if dob else "",
                    "parent_name": parent_name.strip(),
                    "parent_phone": parent_phone.strip(),
                    "parent_email": parent_email.strip(),
                    "guardian_contact": guardian_contact.strip(),
                    "email": email.strip(),
                    "address": address.strip(),
                    "emergency_contact": emergency_contact.strip(),
                    "admission_year": admission_year.strip(),
                    "remarks": remarks.strip(),
                }
                st.success("Student details saved. Now capture or upload the enrollment photo below.")

        pending = st.session_state.get("pending_student")
        if pending:
            st.subheader("Enrollment photo")
            st.write(f"Student: **{pending['student_code']} - {pending['full_name']}**")
            source = st.radio("Choose image source", ["Use laptop webcam", "Upload image"], horizontal=True)
            img = None
            if source == "Use laptop webcam":
                cam = st.camera_input("Take one clear front-facing student photo")
                if cam:
                    img = Image.open(cam)
            else:
                up = st.file_uploader("Upload one clear front-facing student photo", type=["jpg", "jpeg", "png"])
                if up:
                    img = Image.open(up)
            if img:
                st.image(img, caption="Enrollment image", use_container_width=True)
                if st.button("Register student with this image"):
                    ok, msg = enroll_student(pending, img)
                    if ok:
                        st.success(msg)
                        del st.session_state.pending_student
                        st.rerun()
                    else:
                        st.error(msg)
            if st.button("Clear temporary student details"):
                del st.session_state.pending_student
                st.rerun()

    with tab4:
        class_filter, _ = class_selector("Filter students by class", include_all=True)
        df = get_students(class_filter)
        st.dataframe(df, use_container_width=True)
        if not df.empty:
            st.download_button("Download student database CSV", df.to_csv(index=False).encode("utf-8"), "student_database.csv", "text/csv")


def attendance_page():
    st.header("Mark Attendance")
    class_id, class_label = class_selector("Select class")
    if not class_id:
        return
    subject_id, subject_label = subject_selector("Select subject / session")
    if not subject_id:
        return

    st.subheader("Capture or upload one student face photo")
    mode = st.radio("Image source", ["Camera", "Upload image"], horizontal=True)
    image = None
    if mode == "Camera":
        cam = st.camera_input("Take one clear student face photo")
        if cam:
            image = Image.open(cam)
    else:
        up = st.file_uploader("Upload one clear student face photo", type=["jpg", "jpeg", "png"])
        if up:
            image = Image.open(up)

    threshold = st.slider("Matching strictness", 0.40, 0.80, 0.56, 0.01, help="Higher is stricter. Reduce if correct student is not matching.")

    if image:
        st.image(image, caption="Captured image", use_container_width=True)
        if st.button("Run AI Matching and Mark Present"):
            student, score, msg = identify_student(class_id, image, threshold=threshold)
            st.info(msg)
            if student:
                mark_present(student["student_id"], class_id, subject_id, score)
                st.success(f"Marked present: {student['student_code']} - {student['full_name']} | Subject: {subject_label}")
            else:
                st.warning("No student was marked present.")

    st.divider()
    st.subheader("Finalize absentees and generate parent notifications")
    selected_date = st.date_input("Attendance date", value=date.today())
    col1, col2 = st.columns(2)
    with col1:
        if st.button("1. Mark remaining enrolled students as absent"):
            mark_absentees(class_id, subject_id, selected_date.isoformat())
            st.success("Absentees finalized. Their notification status is now Pending.")
    with col2:
        if st.button("2. Generate absent notification list for parents"):
            count = generate_absent_notifications(class_id, subject_id, selected_date.isoformat())
            st.success(f"Generated {count} parent notification message(s).")

    st.info("Notifications are generated after absentees are finalized. Actual SMS/WhatsApp/email sending needs Twilio, WhatsApp Business API, or SMTP setup.")


def reports_page():
    st.header("Reports")
    col1, col2, col3 = st.columns(3)
    with col1:
        period = st.selectbox("Report period", ["Today", "Last 7 days", "Last 30 days", "Current month", "Current academic year", "Custom date range"])

    if period == "Custom date range":
        with col2:
            start = st.date_input("Start date", value=date.today().replace(day=1))
        with col3:
            end = st.date_input("End date", value=date.today())
    else:
        start, end = get_period_dates(period)
        with col2:
            st.date_input("Start date", value=start, disabled=True)
        with col3:
            st.date_input("End date", value=end, disabled=True)

    col4, col5, col6 = st.columns(3)
    with col4:
        class_id, _ = class_selector("Class", include_all=True)
    with col5:
        subject_id, _ = subject_selector("Subject", include_all=True)
    with col6:
        status = st.selectbox("Attendance status", ["All", "Present", "Absent", "Late"])

    df = attendance_report(start.isoformat(), end.isoformat(), class_id, subject_id, status)

    st.subheader("Attendance report")
    st.dataframe(df, use_container_width=True)

    if not df.empty:
        total_records = len(df)
        present_count = int((df["status"] == "Present").sum())
        absent_count = int((df["status"] == "Absent").sum())
        attendance_rate = round((present_count / total_records) * 100, 1) if total_records else 0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total records", total_records)
        m2.metric("Present", present_count)
        m3.metric("Absent", absent_count)
        m4.metric("Attendance rate", f"{attendance_rate}%")

        st.download_button("Download attendance CSV", df.to_csv(index=False).encode("utf-8"), "attendance_report.csv", "text/csv")

        summary = df.groupby(["class_name", "subject_name", "status"]).size().reset_index(name="count")
        fig = px.bar(summary, x="class_name", y="count", color="status", barmode="group", facet_col="subject_name")
        st.plotly_chart(fig, use_container_width=True)

        student_summary = df.groupby(["student_code", "full_name", "class_name", "section", "subject_name", "status"]).size().reset_index(name="count")
        st.subheader("Student-wise summary")
        st.dataframe(student_summary, use_container_width=True)

    st.divider()
    st.subheader("Parent notification report")
    notif_df = notification_report(start.isoformat(), end.isoformat(), class_id, subject_id)
    st.dataframe(notif_df, use_container_width=True)
    if not notif_df.empty:
        st.download_button("Download parent notification CSV", notif_df.to_csv(index=False).encode("utf-8"), "parent_notifications.csv", "text/csv")


def system_page():
    st.header("System Status")
    st.write("App mode: Streamlit Cloud-compatible school attendance prototype")
    st.write("Face matching engine: PIL + NumPy descriptor")
    st.write("Database:", str(DB_PATH))
    st.info("""
    Included:
    - detailed student registration
    - parent contact fields
    - subject/session-wise attendance
    - report filters by period, custom dates, class, subject and status
    - absentee notification message generation

    Actual automated SMS/WhatsApp/email sending requires Twilio, WhatsApp Business API, or SMTP email credentials.
    """)


def main():
    st.set_page_config(page_title="AI Attendance System", page_icon="🧑‍🎓", layout="wide")
    init_db()

    if "user" not in st.session_state:
        st.session_state.user = None

    if st.session_state.user is None:
        login_screen()
        return

    with st.sidebar:
        st.success(f"Logged in: {st.session_state.user['username']}")
        page = st.radio("Menu", ["Dashboard", "Admin Panel", "Mark Attendance", "Reports", "System Status"])
        if st.button("Logout"):
            st.session_state.user = None
            st.rerun()

    if page == "Dashboard":
        dashboard_page()
    elif page == "Admin Panel":
        admin_page()
    elif page == "Mark Attendance":
        attendance_page()
    elif page == "Reports":
        reports_page()
    elif page == "System Status":
        system_page()


if __name__ == "__main__":
    main()
