# AI Attendance System - Fresh Streamlit Online Version

This is a clean Streamlit Cloud-compatible prototype.

It avoids heavy packages such as:
- dlib
- face-recognition
- OpenCV

So it is designed to deploy easily on Streamlit Community Cloud.

## Default login

Username: admin  
Password: admin123

## Files required

Upload these files to a fresh GitHub repository:

- app.py
- requirements.txt
- README.md

## Streamlit deployment

1. Go to Streamlit Cloud.
2. Deploy public app from GitHub.
3. Select your repository.
4. Main file path: app.py.
5. Deploy.

## Testing sequence

1. Login using admin / admin123.
2. Create a class.
3. Register one student with a clear front-facing face photo.
4. Go to Mark Attendance.
5. Use laptop webcam or upload a clear single-face photo.
6. Click "Run AI Matching and Mark Present".
7. Check dashboard and reports.

## Important limitation

This is a prototype using lightweight image matching. It works best with:
- one student at a time
- centered face
- good lighting
- similar enrollment and attendance photo conditions

For production-grade multi-face classroom recognition, use a dedicated server with InsightFace/DeepFace or a Docker deployment.
