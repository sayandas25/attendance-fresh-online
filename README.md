# AI Attendance System - School Fields, Reports and Notifications

This Streamlit Cloud-compatible app supports:

- Admin login
- Class creation
- Subject/session creation
- Detailed student registration
- Parent/guardian phone and email fields
- Student enrollment photo using laptop webcam
- Optional image upload for enrollment
- Attendance marking by class and subject/session
- Absentee finalization
- Parent absentee notification message generation
- Reports by period, custom date range, class, subject and status
- Attendance CSV export
- Parent notification CSV export

## Default login

Username: admin  
Password: admin123

## Notification logic

Absent notifications are generated after:
1. Marking present students.
2. Clicking "Mark remaining enrolled students as absent".
3. Clicking "Generate absent notification list for parents".

This prototype generates exportable notification messages. Actual SMS/WhatsApp/email sending requires Twilio, WhatsApp Business API, or SMTP email setup.

## Recommended image workflow

Use the laptop webcam for both:
1. Student database entry.
2. Attendance marking.

This keeps image quality, distance, and lighting more consistent.
