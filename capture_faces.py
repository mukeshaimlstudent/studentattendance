import cv2
import os

name = input("Enter student name: ").strip()
if not name:
    print("Name cannot be empty")
    exit()

DATASET_PATH = "dataset"

PERSON_PATH = os.path.join(DATASET_PATH, name)

os.makedirs(PERSON_PATH, exist_ok=True)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("Camera not opened")
    exit()

count = 0

while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (100, 100))
        cv2.imwrite(f"{PERSON_PATH}/{count}.jpg", face)
        count += 1
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

    cv2.imshow("Face Capture", frame)

    if cv2.waitKey(1) & 0xFF == ord('q') or count >= 30:
        break

cam.release()
cv2.destroyAllWindows()

print(f"Captured {count} images for {name}")
