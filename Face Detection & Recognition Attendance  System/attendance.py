import tkinter as tk
from tkinter import *
import os
import pandas as pd
import pyttsx3
from PIL import ImageTk, Image

# project modules
import show_attendance
import takeImage
import trainImage
import automaticAttendance
import cv2  # for haarcascade path

# ---------------- Paths ----------------
base_path = r"C:\Users\suppa\Desktop\coding\data_scince\Computer_Vision\Face Detection & Recognition Attendance  System"

haarcasecade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"  # built-in
trainimagelabel_path = os.path.join(base_path, "TrainingImageLabel", "Trainner.yml")
trainimage_path = os.path.join(base_path, "TrainingImage")
studentdetail_path = os.path.join(base_path, "StudentDetails", "studentdetails.csv")
attendance_file = os.path.join(base_path, "Attendance", "overall.csv")

# ---------------- Create required folders ----------------
os.makedirs(trainimage_path, exist_ok=True)
os.makedirs(os.path.join(base_path, "TrainingImageLabel"), exist_ok=True)
os.makedirs(os.path.join(base_path, "StudentDetails"), exist_ok=True)
os.makedirs(os.path.join(base_path, "Attendance"), exist_ok=True)

# ---------------- Text-to-speech ----------------
def text_to_speech(user_text):
    engine = pyttsx3.init()
    engine.say(user_text)
    engine.runAndWait()

# ---------------- GUI setup ----------------
window = Tk()
window.title("Face Recognition Attendance System")
window.geometry("1280x720")
window.configure(background="black")

# ---------------- Error screen ----------------
def err_screen():
    err = tk.Toplevel(window)
    err.title("Warning")
    err.geometry("400x110")
    err.configure(background="black")
    tk.Label(err, text="Enrollment & Name required!", fg="yellow", bg="black", font=("times", 20, "bold")).pack()
    tk.Button(err, text="OK", command=err.destroy, fg="yellow", bg="black", width=9, font=("times", 20, "bold")).pack()

# ---------------- Input validation ----------------
def testVal(inStr, acttyp):
    if acttyp == "1" and not inStr.isdigit():
        return False
    return True

# ---------------- Take Image UI ----------------
def TakeImageUI():
    ImageUI = Toplevel(window)
    ImageUI.title("Register Student")
    ImageUI.geometry("780x480")
    ImageUI.configure(background="black")

    Label(ImageUI, text="Register Your Face", bg="black", fg="green", font=("arial", 30)).place(x=250, y=12)
    Label(ImageUI, text="Enrollment No", bg="black", fg="yellow", font=("times new roman", 12)).place(x=120, y=130)
    txt1 = Entry(ImageUI, validate="key", bg="black", fg="yellow", font=("times", 25, "bold"))
    txt1.place(x=250, y=130)
    txt1["validatecommand"] = (txt1.register(testVal), "%P", "%d")

    Label(ImageUI, text="Name", bg="black", fg="yellow", font=("times new roman", 12)).place(x=120, y=200)
    txt2 = Entry(ImageUI, bg="black", fg="yellow", font=("times", 25, "bold"))
    txt2.place(x=250, y=200)

    Label(ImageUI, text="Notification", bg="black", fg="yellow", font=("times new roman", 12)).place(x=120, y=270)
    message = Label(ImageUI, text="", width=32, height=2, bg="black", fg="yellow", font=("times", 12, "bold"))
    message.place(x=250, y=270)

    def take_image():
        enrollment = txt1.get()
        name = txt2.get()
        if not enrollment or not name:
            err_screen()
            return
        takeImage.TakeImage(enrollment, name, haarcasecade_path, trainimage_path, message, err_screen, text_to_speech)
        trainImage.TrainImage(haarcasecade_path, trainimage_path, trainimagelabel_path, message, text_to_speech)
        txt1.delete(0, "end")
        txt2.delete(0, "end")

    Button(ImageUI, text="Take Image", command=take_image, font=("times new roman", 18),
           bg="black", fg="yellow", height=2, width=12).place(x=130, y=350)

# ---------------- View Attendance ----------------
def view_attendance():
    if not os.path.exists(attendance_file):
        if os.path.exists(studentdetail_path):
            pd.read_csv(studentdetail_path).to_csv(attendance_file, index=False)
        else:
            open(attendance_file, "w").close()
    os.system(f'start "" "{attendance_file}"')

# ---------------- Main Buttons ----------------
Button(window, text="Register a New Student", command=TakeImageUI, font=("times new roman", 16),
       bg="black", fg="yellow", height=2, width=20).place(x=100, y=520)

Button(window, text="Take Attendance", command=lambda: automaticAttendance.subjectChoose(text_to_speech),
       font=("times new roman", 16), bg="black", fg="yellow", height=2, width=20).place(x=500, y=520)

Button(window, text="View Attendance", command=view_attendance, font=("times new roman", 16),
       bg="black", fg="yellow", height=2, width=20).place(x=900, y=520)

Button(window, text="EXIT", command=window.quit, font=("times new roman", 16),
       bg="black", fg="yellow", height=2, width=20).place(x=600, y=660)

window.mainloop()
