import winsound
import cv2
import pickle
import os
import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_FILE = os.path.join(BASE_DIR, "face_model.yml")
LABEL_FILE = os.path.join(BASE_DIR, "face_labels.pkl")

UNKNOWN_DIR = os.path.join(BASE_DIR, "unknown")

if not os.path.exists(UNKNOWN_DIR):
    os.makedirs(UNKNOWN_DIR)
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

def send_telegram_photo(image_path, caption):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(image_path, "rb") as photo:
        files = {"photo": photo}
        payload = {"chat_id": CHAT_ID, "caption": caption}
        try:
            response = requests.post(url, data=payload, files=files, timeout=10)
            print("Telegram response:", response.json())
        except Exception as e:
            print("Telegram bhejne mein error:", e)

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_FILE)

with open(LABEL_FILE, "rb") as file:
    label_names = pickle.load(file)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

unknown_saved = False

camera = cv2.VideoCapture(0)

while True:

    ret, frame = camera.read()

    if not ret:
        print("Camera open nahi hua.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        label, confidence = recognizer.predict(face)

        if confidence < 70:
            name = label_names.get(label, "Unknown")
        else:
            name = "Unknown"

        if name == "Unknown":

            if not unknown_saved:

                filename = os.path.join(
                    UNKNOWN_DIR,
                    "unknown_" + str(cv2.getTickCount()) + ".jpg"
                )

                cv2.imwrite(filename, frame)

                print("Unknown person detected:", filename)

                winsound.Beep(1000, 1000)

                send_telegram_photo(filename, "⚠️ SentryEye Alert: Unknown person detected!")

                unknown_saved = True

        else:
            unknown_saved = False

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            name,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("SentryEye - Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()