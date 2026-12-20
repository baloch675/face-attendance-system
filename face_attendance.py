import cv2
import os

name = input("Enter student name (e.g. Ali): ")
roll = input("Enter roll (e.g. 1): ")
folder = f"faces/{name}_{roll}"
os.makedirs(folder, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0
print("Look at camera. Move head left, right, up, down. Press Q to stop.")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

while count < 50:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (200,200))
        cv2.imwrite(f"{folder}/{count}.jpg", face_img)
        count += 1
        print(f"Saved {count}/50")

    cv2.imshow("Collect Face - Press Q", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Done for {name}!")