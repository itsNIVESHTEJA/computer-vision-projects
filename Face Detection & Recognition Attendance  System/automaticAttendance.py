# automaticAttendance.py (Live Feed + Save to CSV with Data Type Fix)

import tkinter as tk
from tkinter import *
import os, cv2, csv
import numpy as np
import pandas as pd
import datetime
import time

haarcasecade_path = "haarcascade_frontalface_default.xml"
trainimagelabel_path = "TrainingImageLabel/Trainner.yml"
trainimage_path = "TrainingImage"
studentdetail_path = "StudentDetails/studentdetails.csv"
attendance_file = "Attendance/overall.csv"

os.makedirs("Attendance", exist_ok=True)

def subjectChoose(text_to_speech):
    def FillAttendance():
        try:
            recognizer = cv2.face.LBPHFaceRecognizer_create()
            recognizer.read(trainimagelabel_path)
        except:
            text_to_speech("Model not found. Please train first.")
            return

        face_cascade = cv2.CascadeClassifier(haarcasecade_path)
        df = pd.read_csv(studentdetail_path)
        cam = cv2.VideoCapture(0)
        font_cv = cv2.FONT_HERSHEY_SIMPLEX
        col_names = ["Enrollment", "Name"]
        attendance = pd.DataFrame(columns=col_names)

        start_time = time.time()
        end_time = start_time + 20

        while True:
            ret, img = cam.read()
            if not ret:
                break
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.2, 5)

            for (x, y, w, h) in faces:
                id_, conf = recognizer.predict(gray[y:y + h, x:x + w])
                if conf < 70:
                    name = df.loc[df["Enrollment"] == id_]["Name"].values[0]
                    if not ((attendance["Enrollment"] == id_) & (attendance["Name"] == name)).any():
                        attendance.loc[len(attendance)] = [id_, name]
                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(img, f"{id_} - {name}", (x, y - 10), font_cv, 0.8, (0, 255, 255), 2)
                else:
                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.putText(img, "Unknown", (x, y - 10), font_cv, 0.8, (0, 0, 255), 2)

            cv2.imshow("Taking Attendance - Press ESC to Exit", img)
            if cv2.waitKey(1) == 27 or time.time() > end_time:
                break

        cam.release()
        cv2.destroyAllWindows()

        if attendance.empty:
            text_to_speech("No known faces found.")
            return

        # === Final Format Fix ===
        today = datetime.datetime.now().strftime("%d-%m-%y")

        if os.path.exists(attendance_file):
            df_all = pd.read_csv(attendance_file)
        else:
            df_all = pd.read_csv(studentdetail_path)
            df_all[today] = "-"

        if today not in df_all.columns:
            df_all[today] = "-"

        for _, row in attendance.iterrows():
            try:
                row_enroll = int(row["Enrollment"])
                idx = df_all[df_all["Enrollment"] == row_enroll].index
                if not idx.empty:
                    df_all.at[idx[0], today] = "present"
                else:
                    print(f"Enrollment {row_enroll} not found in master list.")
            except Exception as e:
                print(f"Error writing attendance row: {e}")

        df_all.to_csv(attendance_file, index=False)
        text_to_speech("Attendance updated successfully.")

        # Show attendance
        win = tk.Tk()
        win.title("Today's Attendance")
        win.configure(background="black")

        for i, col in enumerate(df_all.columns):
            label = tk.Label(win, text=col, font=("times", 12, "bold"), bg="black", fg="yellow", relief=RIDGE)
            label.grid(row=0, column=i)

        for r, row in enumerate(df_all.values, start=1):
            for c, val in enumerate(row):
                label = tk.Label(win, text=val, font=("times", 12), bg="black", fg="white", relief=RIDGE)
                label.grid(row=r, column=c)

        win.mainloop()

    FillAttendance()
