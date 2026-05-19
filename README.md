# AI Attendance System - Webcam Enrollment Version

This Streamlit Cloud-compatible app supports:

- Admin login
- Class creation
- Student registration
- Student enrollment photo using laptop webcam
- Optional image upload for enrollment
- Attendance marking using laptop webcam
- Reports and CSV export

## Default login

Username: admin  
Password: admin123

## Files to upload

Upload these files to GitHub:

- app.py
- requirements.txt
- README.md
- .gitignore

## Important

This version avoids dlib, face-recognition, and OpenCV so it can deploy easily on Streamlit Cloud.

For best matching, use the laptop webcam for both:
1. Student database entry
2. Attendance marking

This keeps image resolution, distance, and lighting more consistent.
