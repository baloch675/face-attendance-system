# Face Attendance System 👨‍🎓

Automatic attendance using Face Recognition with Python + OpenCV.

## How it works
1. Register face with `face_attendance.py`
2. Run `scan_face.py` - camera will detect face
3. First time = IN, second time = OUT
4. Attendance saved in `face_attendance.json`

## Tech Used
- Python
- OpenCV (LBPH Face Recognizer)
- Haar Cascade

## Run
```bash
pip install opencv-contrib-python numpy
python face_attendance.py
python scan_face.py