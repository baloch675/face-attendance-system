import os
import cv2
import json
import datetime
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACES_DIR = os.path.join(BASE_DIR, "faces")
JSON_FILE = os.path.join(BASE_DIR, "face_attendance.json")

# 1. Load faces and train
faces = []
labels = []
names = {}
label_id = 0

for folder in os.listdir(FACES_DIR):
    names[label_id] = folder
    folder_path = os.path.join(FACES_DIR, folder)
    for img_name in os.listdir(folder_path):
        img = cv2.imread(os.path.join(folder_path, img_name), cv2.IMREAD_GRAYSCALE)
        faces.append(img)
        labels.append(label_id)
    label_id += 1

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))
print("Training Done! Camera ON...")

# 2. Attendance file
data = json.load(open(JSON_FILE)) if os.path.exists(JSON_FILE) else {}
today = str(datetime.date.today())
if today not in data:
    data[today] = {}

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)

last_scanned = ""
last_time = 0

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in detected:
        face_img = cv2.resize(gray[y:y+h, x:x+w], (200,200))
        label, confidence = recognizer.predict(face_img)

        if confidence < 70:
            student = names[label]
            now = datetime.datetime.now()
            now_str = now.strftime("%H:%M")

            if student != last_scanned or (now.timestamp() - last_time) > 10:
                if student not in data[today]:
                    data[today][student] = {"in": now_str, "out": ""}
                    print(f"{student} IN at {now_str}")
                elif data[today][student]["out"] == "":
                    data[today][student]["out"] = now_str
                    print(f"{student} OUT at {now_str}")
                else:
                    print(f"{student} already IN and OUT today")

                with open(JSON_FILE, "w") as f:
                    json.dump(data, f, indent=2)
                last_scanned = student
                last_time = now.timestamp()

            cv2.putText(frame, f"{student} {int(confidence)}", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
        else:
            cv2.putText(frame, "Unknown", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,0,255), 2)

    cv2.imshow("Face Attendance - Press Q", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()