import cv2
import os
import pickle


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(BASE_DIR, "face")
MODEL_FILE = os.path.join(BASE_DIR, "face_model.yml")
LABEL_FILE = os.path.join(BASE_DIR, "face_labels.pkl")


face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []
label_names = {}

current_label = 0

for person_name in os.listdir(DATASET_DIR):

    person_folder = os.path.join(DATASET_DIR, person_name)

    if not os.path.isdir(person_folder):
        continue

    label_names[current_label] = person_name

    print("Training:", person_name)

    for filename in os.listdir(person_folder):

        image_path = os.path.join(person_folder, filename)

        image = cv2.imread(image_path)

        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        detected_faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        for (x, y, w, h) in detected_faces:

            face = gray[y:y+h, x:x+w]

            faces.append(face)
            labels.append(current_label)

    current_label += 1


if len(faces) == 0:
    print("ERROR: Koi face detect nahi hua.")
    print("Photos check karo: face\\mandeep")
    exit()


recognizer.train(faces, __import__("numpy").array(labels))


recognizer.write(MODEL_FILE)

with open(LABEL_FILE, "wb") as file:
    pickle.dump(label_names, file)

print()
print("================================")
print("Training successful!")
print("Faces trained:", len(faces))
print("People:", label_names)
print("Model saved:", MODEL_FILE)
print("Labels saved:", LABEL_FILE)
print("================================")