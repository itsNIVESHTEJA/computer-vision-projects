# takeImage.py (Final Fix - Camera opens, Face detected, Images saved)

import os
import cv2
import csv
import pandas as pd
import threading


def text_to_speech(user_text):
    def speak():
        import pyttsx3
        engine = pyttsx3.init()
        engine.say(user_text)
        engine.runAndWait()
    threading.Thread(target=speak, daemon=True).start()


def TakeImage(enrollment, name, haarcasecade_path, trainimage_path, message, err_screen, text_to_speech):
    if enrollment == "" and name == "":
        text_to_speech("Please enter your Enrollment Number and Name.")
        err_screen()
        return
    elif enrollment == "":
        text_to_speech("Please enter your Enrollment Number.")
        err_screen()
        return
    elif name == "":
        text_to_speech("Please enter your Name.")
        err_screen()
        return

    try:
        # Try multiple camera indexes if needed
        cam = None
        for i in range(3):
            test_cam = cv2.VideoCapture(i)
            if test_cam.isOpened():
                cam = test_cam
                print(f"Camera opened at index {i}")
                break
        if not cam or not cam.isOpened():
            text_to_speech("Cannot access webcam. Check device.")
            return

        detector = cv2.CascadeClassifier(haarcasecade_path)
        if detector.empty():
            text_to_speech("Error loading Haar cascade file.")
            return

        sampleNum = 0
        folder_name = f"{enrollment}_{name}"
        save_path = os.path.join(trainimage_path, folder_name)

        if os.path.exists(save_path):
            text_to_speech("Student already registered.")
            message.configure(text="Student already exists.")
            cam.release()
            cv2.destroyAllWindows()
            return

        os.makedirs(save_path)

        no_face_count = 0
        while True:
            ret, img = cam.read()
            if not ret:
                print("Failed to grab frame")
                break

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
            print(f"Faces detected: {len(faces)}")

            if len(faces) == 0:
                no_face_count += 1
                if no_face_count > 100:
                    text_to_speech("No face detected. Please try again.")
                    break
            else:
                for (x, y, w, h) in faces:
                    sampleNum += 1
                    face_img = gray[y:y + h, x:x + w]
                    img_filename = f"{name}_{enrollment}_{sampleNum}.jpg"
                    cv2.imwrite(os.path.join(save_path, img_filename), face_img)

                    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
                    cv2.putText(img, f"{enrollment} - {name}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    cv2.imshow("Registering Face - Press Q to stop", img)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            elif sampleNum >= 50:
                break

        cam.release()
        cv2.destroyAllWindows()

        if sampleNum == 0:
            message.configure(text="No face captured.")
            text_to_speech("No face captured. Please try again.")
            return

        csv_file = "StudentDetails/studentdetails.csv"
        os.makedirs("StudentDetails", exist_ok=True)

        # Save enrollment
        if os.path.exists(csv_file):
            df = pd.read_csv(csv_file)
            if int(enrollment) not in df["Enrollment"].values:
                df.loc[len(df)] = [enrollment, name]
                df.to_csv(csv_file, index=False)
        else:
            with open(csv_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Enrollment", "Name"])
                writer.writerow([enrollment, name])

        result_msg = f"Images saved for ER No: {enrollment}, Name: {name}"
        message.configure(text=result_msg)
        text_to_speech(result_msg)

    except Exception as e:
        text_to_speech("Error occurred during registration.")
        print(f"Error: {e}")
