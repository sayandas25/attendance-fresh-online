
import sqlite3
import pickle
import hashlib
from datetime import datetime, date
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
        attendance_date TEXT NOT NULL,
        attendance_time TEXT NOT NULL,
        status TEXT NOT NULL,
        confidence REAL,
        source TEXT,
        created_at TEXT NOT NULL,
        UNIQUE(student_id, class_id, attendance_date)
    )
    """)

    cur.execute("SELECT COUNT(*) FROM users")
    if cur.fetchone()[0] == 0:
        cur.execute("""
        INSERT INTO users(username, password_hash, role, full_name, created_at)
        VALUES (?, ?, ?, ?, ?)
        """, (
            "admin",
            hash_password("admin123"),
            "admin",
            "System Administrator",
            datetime.now().isoformat(timespec="seconds")
        ))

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
        return {
            "id": row[0],
            "username": row[1],
            "role": row[2],
            "full_name": row[3],
        }
    return None


def make_face_descriptor(image: Image.Image):
    """
    Lightweight Streamlit Cloud-compatible descriptor.
    Best for one clear centered face at a time.
    """
    img = image.convert("L")
    w, h = img.size

    left = int(w * 0.22)
    right = int(w * 0.78)
    top = int(h * 0.12)
    bottom = int(h * 0.88)

    crop = img.crop((left, top, right, bottom))
    crop = crop.resize((96, 96))

    arr = np.array(crop).astype("float32")
    arr = (arr - arr.mean()) / (arr.std() + 1e-6)

    row_profile = arr.mean(axis=1)
    col_profile = arr.mean(axis=0)
    vec = np.concatenate([arr.flatten(), row_profile, col_profile]).astype("float32")
    vec = vec / (np.linalg.norm(vec) + 1e-6)
    return vec


def cosine_similarity(a, b):
    a = np.asarray(a, dtype="float32")
    b = np.asarray(b, dtype="float32")
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6))


def save_face_image(student_code, image):
    safe_code = "".join(c for c in student_code if c.isalnum() or c in ["_", "-"])
    path = FACE_DIR / f"{safe_code}_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
    image.convert("RGB").save(path)
    return str(path)


def enroll_student(student_code, full_name, class_id, guardian_contact, email, image):
    try:
        descriptor = make_face_descriptor(image)
        image_path = save_face_image(student_code, image)
    except Exception as e:
        return False, f"Could not process face image: {e}"

    conn = get_conn()
    try:
        conn.execute("""
        INSERT INTO students(student_code, full_name, class_id, guardian_contact, email,
                             face_image_path, face_encoding, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            student_code,
            full_name,
            class_id,
            guardian_contact,
            email,
            image_path,
            pickle.dumps(descriptor),
            datetime.now().isoformat(timespec="seconds")
        ))
        conn.commit()
        return True, "Student registered successfully."
    except sqlite3.IntegrityError:
        return False, "Student ID already exists."
    finally:
        conn.close()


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

    best = None
    best_score = -1.0

    for row in rows:
        student_id, student_code, full_name, enc_blob = row
        stored = pickle.loads(enc_blob)
        score = cosine_similarity(captured, stored)

        if score > best_score:
            best_score = score
            best = {
                "student_id": student_id,
                "student_code": student_code,
                "full_name": full_name
            }

    if best_score >= threshold:
        return best, best_score, f"Matched with confidence score {best_score:.3f}."
    return None, best_score, f"No confident match. Best score was {best_score:.3f}."


def add_class(class_name, section):
    conn = get_conn()
    conn.execute(
        "INSERT OR IGNORE INTO classes(class_name, section) VALUES (?, ?)",
        (class_name.strip(), section.strip())
    )
    conn.commit()
    conn.close()


def get_classes():
    conn = get_conn()
    df = pd.read_sql_query("""
    SELECT id, class_name, COALESCE(section, '') AS section
    FROM classes
    ORDER BY class_name, section
    """, conn)
    conn.close()
    return df


def get_students(class_id=None):
    conn = get_conn()
    query = """
    SELECT s.id, s.student_code, s.full_name, c.class_name, c.section,
           s.guardian_contact, s.email, s.active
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


def mark_present(student_id, class_id, confidence, source="Webcam AI matching"):
    now = datetime.now()
    conn = get_conn()
    conn.execute("""
    INSERT OR REPLACE INTO attendance(student_id, class_id, attendance_date, attendance_time,
                                      status, confidence, source, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        student_id,
        class_id,
        now.date().isoformat(),
        now.strftime("%H:%M:%S"),
        "Present",
        float(confidence),
        source,
        now.isoformat(timespec="seconds")
    ))
    conn.commit()
    conn.close()


def mark_absentees(class_id, attendance_date):
    conn = get_conn()
    students = conn.execute(
        "SELECT id FROM students WHERE class_id=? AND active=1",
        (class_id,)
    ).fetchall()

    for (student_id,) in students:
        exists = conn.execute("""
        SELECT id FROM attendance
        WHERE student_id=? AND class_id=? AND attendance_date=?
        """, (student_id, class_id, attendance_date)).fetchone()

        if not exists:
            conn.execute("""
            INSERT INTO attendance(student_id, class_id, attendance_date, attendance_time,
                                   status, confidence, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                student_id,
                class_id,
                attendance_date,
                datetime.now().strftime("%H:%M:%S"),
                "Absent",
                None,
                "Finalized absentee",
                datetime.now().isoformat(timespec="seconds")
            ))

    conn.commit()
    conn.close()


def attendance_report(start_date, end_date):
    conn = get_conn()
    df = pd.read_sql_query("""
    SELECT a.attendance_date, a.attendance_time, s.student_code, s.full_name,
           c.class_name, c.section, a.status, ROUND(a.confidence, 3) AS confidence, a.source
    FROM attendance a
    JOIN students s ON a.student_id=s.id
    JOIN classes c ON a.class_id=c.id
    WHERE a.attendance_date BETWEEN ? AND ?
    ORDER BY a.attendance_date DESC, c.class_name, s.full_name
    """, conn, params=(start_date, end_date))
    conn.close()
    return df


def login_screen():
    st.title("AI Attendance System")
    st.caption("Streamlit Cloud version using laptop webcam/photo capture")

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


def class_selector():
    classes = get_classes()
    if classes.empty:
        st.warning("No class found. Please create a class first.")
        return None, None

    classes["display"] = classes["class_name"] + classes["section"].apply(lambda x: f" - {x}" if x else "")
    selected = st.selectbox("Select class", classes["display"].tolist())
    class_id = int(classes.loc[classes["display"] == selected, "id"].iloc[0])
    return class_id, selected


def dashboard_page():
    st.header("Dashboard")

    today = date.today().isoformat()
    df = attendance_report(today, today)

    col1, col2, col3 = st.columns(3)
    col1.metric("Records today", len(df))
    col2.metric("Present today", int((df["status"] == "Present").sum()) if not df.empty else 0)
    col3.metric("Absent today", int((df["status"] == "Absent").sum()) if not df.empty else 0)

    if not df.empty:
        fig = px.histogram(df, x="status", color="status", title="Today's Attendance")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No attendance marked today yet.")


def admin_page():
    st.header("Admin Panel")

    tab1, tab2, tab3 = st.tabs(["Create class", "Register student", "View students"])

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
        class_id, class_label = class_selector()

        st.info(
            "Recommended: use the laptop webcam for database entry if attendance will also use the same webcam. "
            "This keeps camera quality, resolution, angle, and lighting more consistent."
        )

        with st.form("student_details_form"):
            student_code = st.text_input("Student ID / Roll number")
            full_name = st.text_input("Student full name")
            guardian_contact = st.text_input("Guardian contact")
            email = st.text_input("Email")
            save_details = st.form_submit_button("Save student details")

        if save_details:
            if not class_id or not student_code.strip() or not full_name.strip():
                st.error("Class, student ID, and student name are required.")
            else:
                st.session_state.pending_student = {
                    "student_code": student_code.strip(),
                    "full_name": full_name.strip(),
                    "guardian_contact": guardian_contact.strip(),
                    "email": email.strip(),
                    "class_id": class_id,
                }
                st.success("Student details saved. Now capture or upload the enrollment photo below.")

        pending = st.session_state.get("pending_student", None)

        if pending:
            st.subheader("Enrollment photo")
            st.write(f"Student: **{pending['student_code']} - {pending['full_name']}**")

            image_source = st.radio(
                "Choose image source for database entry",
                ["Use laptop webcam", "Upload image"],
                horizontal=True,
                key="enrollment_image_source"
            )

            enrollment_image = None

            if image_source == "Use laptop webcam":
                cam_photo = st.camera_input(
                    "Take one clear front-facing student photo",
                    key="student_enrollment_camera"
                )
                if cam_photo:
                    enrollment_image = Image.open(cam_photo)
            else:
                uploaded_photo = st.file_uploader(
                    "Upload one clear front-facing student photo",
                    type=["jpg", "jpeg", "png"],
                    key="student_enrollment_upload"
                )
                if uploaded_photo:
                    enrollment_image = Image.open(uploaded_photo)

            if enrollment_image:
                st.image(enrollment_image, caption="Enrollment image", use_container_width=True)

                if st.button("Register student with this image"):
                    ok, msg = enroll_student(
                        pending["student_code"],
                        pending["full_name"],
                        pending["class_id"],
                        pending["guardian_contact"],
                        pending["email"],
                        enrollment_image
                    )
                    if ok:
                        st.success(msg)
                        del st.session_state.pending_student
                        st.rerun()
                    else:
                        st.error(msg)

            if st.button("Clear temporary student details"):
                del st.session_state.pending_student
                st.rerun()

        st.caption("For best matching, enroll and test one clear centered face at a time.")

    with tab3:
        df = get_students()
        st.dataframe(df, use_container_width=True)


def attendance_page():
    st.header("Mark Attendance")
    class_id, class_label = class_selector()
    if not class_id:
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

    threshold = st.slider(
        "Matching strictness",
        min_value=0.40,
        max_value=0.80,
        value=0.56,
        step=0.01,
        help="Higher is stricter. If correct student is not matching, reduce slightly."
    )

    if image:
        st.image(image, caption="Captured image", use_container_width=True)

        if st.button("Run AI Matching and Mark Present"):
            student, score, msg = identify_student(class_id, image, threshold=threshold)
            st.info(msg)

            if student:
                mark_present(student["student_id"], class_id, score)
                st.success(f"Marked present: {student['student_code']} - {student['full_name']}")
            else:
                st.warning("No student was marked present.")

    st.divider()
    st.subheader("Finalize absentees")
    selected_date = st.date_input("Attendance date", value=date.today())

    if st.button("Mark remaining enrolled students as absent"):
        mark_absentees(class_id, selected_date.isoformat())
        st.success("Absentees finalized.")


def reports_page():
    st.header("Reports")

    col1, col2 = st.columns(2)
    start = col1.date_input("Start date", value=date.today().replace(day=1))
    end = col2.date_input("End date", value=date.today())

    df = attendance_report(start.isoformat(), end.isoformat())
    st.dataframe(df, use_container_width=True)

    if not df.empty:
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download CSV report",
            data=csv,
            file_name="attendance_report.csv",
            mime="text/csv"
        )

        summary = df.groupby(["class_name", "status"]).size().reset_index(name="count")
        fig = px.bar(summary, x="class_name", y="count", color="status", barmode="group")
        st.plotly_chart(fig, use_container_width=True)


def system_page():
    st.header("System Status")
    st.write("App mode: Streamlit Cloud-compatible prototype")
    st.write("Face matching engine: PIL + NumPy descriptor")
    st.write("Database:", str(DB_PATH))
    st.info("""
    This version allows student enrollment from the laptop webcam or image upload.

    Recommended workflow:
    1. Register student using the laptop webcam.
    2. Mark attendance using the same laptop webcam.
    3. Keep face centered and lighting similar.
    """)


def main():
    st.set_page_config(page_title="AI Attendance System", page_icon="🧑‍🎓", layout="wide")
    init_db()

    if "user" not in st.session_state:
        st.session_state.user = None

    if st.session_state.user is None:
        login_screen()
        return

    user = st.session_state.user

    with st.sidebar:
        st.success(f"Logged in: {user['username']}")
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
