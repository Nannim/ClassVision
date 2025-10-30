"""
Streamlit Attendance System - Local Webcam Prototype
====================================================

Run:
    streamlit run attendance_app.py

Dependencies:
    pip install streamlit opencv-python face_recognition numpy pandas sqlalchemy
"""

import streamlit as st
import cv2
import face_recognition
import numpy as np
import pandas as pd
from datetime import datetime
from sqlalchemy import create_engine, Table, Column, String, Integer, MetaData, DateTime, Boolean
import base64
import os

# -------------------------------------
# DATABASE SETUP
# -------------------------------------
engine = create_engine('sqlite:///attendance.db', connect_args={'check_same_thread': False})
metadata = MetaData()

students = Table('students', metadata,
    Column('id', Integer, primary_key=True, autoincrement=True),
    Column('reg_no', String(25), unique=True),
    Column('name', String(100)),
    Column('embedding', String),  # base64 string of numpy array
)

attendance = Table('attendance', metadata,
    Column('id', Integer, primary_key=True, autoincrement=True),
    Column('reg_no', String(25)),
    Column('timestamp', DateTime),
    Column('recognized', Boolean),
)

metadata.create_all(engine)

# -------------------------------------
# HELPERS
# -------------------------------------
def encode_face(face_image):
    """Return a single 128-d face encoding"""
    enc = face_recognition.face_encodings(face_image)
    return enc[0] if len(enc) else None


def np_to_base64(arr: np.ndarray) -> str:
    return base64.b64encode(arr.tobytes()).decode('utf-8')


def base64_to_np(b64_str: str) -> np.ndarray:
    data = base64.b64decode(b64_str.encode('utf-8'))
    return np.frombuffer(data, dtype=np.float64)


def get_known_faces():
    """Fetch all enrolled faces"""
    with engine.begin() as conn:
        rows = conn.execute(students.select()).fetchall()
    encodings, regnos, names = [], [], []
    for row in rows:
        encodings.append(base64_to_np(row['embedding']))
        regnos.append(row['reg_no'])
        names.append(row['name'])
    return encodings, regnos, names


# -------------------------------------
# STREAMLIT UI
# -------------------------------------
st.set_page_config(page_title="FCE Pankshin - Attendance", layout="wide")
st.title("🎓 FCE Pankshin | Camera-Based Attendance System")

menu = st.sidebar.radio("Menu", ["📋 Dashboard", "🧍 Enroll Student", "📷 Run Attendance", "📑 View Logs"])

# -------------------------------------
# ENROLLMENT
# -------------------------------------
if menu == "🧍 Enroll Student":
    st.subheader("Register New Student")
    reg_no = st.text_input("Registration Number (FCEP/2025/SC/CSC/BIO/1234)")
    name = st.text_input("Full Name")

    capture_btn = st.button("Start Camera & Capture Face")

    if capture_btn:
        cap = cv2.VideoCapture(0)
        stframe = st.empty()
        st.info("Press 'Q' in camera window to capture.")
        captured_face = None

        while True:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to read from webcam.")
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb)

            for (top, right, bottom, left) in face_locations:
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

            stframe.image(frame, channels="BGR")

            # Keyboard interrupt (press Q in OpenCV window)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                if len(face_locations) == 1:
                    top, right, bottom, left = face_locations[0]
                    captured_face = rgb[top:bottom, left:right]
                break

        cap.release()
        cv2.destroyAllWindows()

        if captured_face is not None:
            enc = encode_face(captured_face)
            if enc is not None:
                with engine.begin() as conn:
                    conn.execute(students.insert().values(
                        reg_no=reg_no, name=name, embedding=np_to_base64(enc)
                    ))
                st.success(f"✅ {name} enrolled successfully.")
            else:
                st.warning("Could not extract face encoding. Try again.")
        else:
            st.warning("No face captured.")

# -------------------------------------
# RUN ATTENDANCE
# -------------------------------------
elif menu == "📷 Run Attendance":
    st.subheader("Live Attendance Mode")

    known_encodings, known_regnos, known_names = get_known_faces()
    if len(known_encodings) == 0:
        st.warning("No registered students yet.")
    else:
        run_btn = st.button("Start Camera")
        if run_btn:
            cap = cv2.VideoCapture(0)
            stframe = st.empty()

            st.info("Press 'Q' in the camera window to stop.")
            while True:
                ret, frame = cap.read()
                if not ret:
                    st.error("Webcam not available.")
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                faces = face_recognition.face_locations(rgb)
                encs = face_recognition.face_encodings(rgb, faces)

                for (loc, enc) in zip(faces, encs):
                    matches = face_recognition.compare_faces(known_encodings, enc, tolerance=0.45)
                    name, reg = "Unknown", None
                    if True in matches:
                        idx = matches.index(True)
                        name = known_names[idx]
                        reg = known_regnos[idx]
                        # Log attendance
                        with engine.begin() as conn:
                            conn.execute(attendance.insert().values(
                                reg_no=reg, timestamp=datetime.now(), recognized=True
                            ))

                    top, right, bottom, left = loc
                    cv2.rectangle(frame, (left, top), (right, bottom),
                                  (0, 255, 0) if name != "Unknown" else (0, 0, 255), 2)
                    cv2.putText(frame, name, (left, top - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                stframe.image(frame, channels="BGR")
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            cap.release()
            cv2.destroyAllWindows()

# -------------------------------------
# DASHBOARD
# -------------------------------------
elif menu == "📋 Dashboard":
    st.subheader("System Overview")
    with engine.begin() as conn:
        total_students = conn.execute(students.count()).scalar()
        total_attendance = conn.execute(attendance.count()).scalar()
    st.metric("Total Registered Students", total_students or 0)
    st.metric("Total Attendance Records", total_attendance or 0)
    st.info("Use the sidebar to enroll students or run live attendance.")

# -------------------------------------
# LOGS
# -------------------------------------
elif menu == "📑 View Logs":
    st.subheader("Attendance Logs")
    with engine.begin() as conn:
        rows = conn.execute(attendance.select()).fetchall()
    if rows:
        df = pd.DataFrame(rows, columns=rows[0].keys())
        st.dataframe(df)
    else:
        st.info("No attendance records yet.")
