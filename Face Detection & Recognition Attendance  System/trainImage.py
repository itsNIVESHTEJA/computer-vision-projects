import os
import cv2
import numpy as np
from PIL import Image

def TrainImage(haarcasecade_path, trainimage_path, trainimagelabel_path, message, text_to_speech):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    detector = cv2.CascadeClassifier(haarcasecade_path)

    def getImagesAndLabels(path):
        imagePaths = []
        for student_dir in os.listdir(path):
            full_dir = os.path.join(path, student_dir)
            for filename in os.listdir(full_dir):
                imagePaths.append(os.path.join(full_dir, filename))

        faceSamples = []
        ids = []

        for imagePath in imagePaths:
            try:
                PIL_img = Image.open(imagePath).convert("L")  # convert to grayscale
                img_numpy = np.array(PIL_img, "uint8")
                id = int(os.path.split(imagePath)[-1].split("_")[1])
                faces = detector.detectMultiScale(img_numpy)

                for (x, y, w, h) in faces:
                    faceSamples.append(img_numpy[y:y + h, x:x + w])
                    ids.append(id)

            except Exception as e:
                print(f"Skipping image {imagePath} due to error: {e}")
                continue

        return faceSamples, ids

    try:
        faces, ids = getImagesAndLabels(trainimage_path)

        if len(faces) == 0 or len(ids) == 0:
            msg = "No faces found for training. Please register a student first."
            message.configure(text=msg)
            text_to_speech(msg)
            return

        recognizer.train(faces, np.array(ids))
        os.makedirs(os.path.dirname(trainimagelabel_path), exist_ok=True)
        recognizer.save(trainimagelabel_path)

        result_msg = "Images trained successfully. Model saved."
        message.configure(text=result_msg)
        text_to_speech(result_msg)

    except Exception as e:
        error_msg = f"Error during training: {e}"
        print(error_msg)
        message.configure(text=error_msg)
        text_to_speech(error_msg)
