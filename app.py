import cv2
import tkinter as tk
from PIL import Image, ImageTk
import numpy as np
import winsound
import time
import csv
import os
from datetime import datetime


class DrowsinessDetector:

    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml")

        self.eye_closed_frames = 0
        self.blink_count = 0
        self.drowsy_count = 0
        self.frame_count = 0
        self.start_time = time.time()

        self.log_file = "drowsiness_report.csv"
        self.create_log_file()

    def create_log_file(self):
        if not os.path.exists(self.log_file):
            with open(self.log_file, "w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Timestamp", "Event Type"])

    def log_event(self, event_type):
        with open(self.log_file, "a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), event_type])

    def process_frame(self, frame):

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

        eyes_detected = 0

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]

            eyes = self.eye_cascade.detectMultiScale(roi_gray)
            eyes_detected = len(eyes)

            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey),
                              (ex+ew, ey+eh), (0, 255, 0), 2)

        status = "Active"

        if eyes_detected == 0:
            self.eye_closed_frames += 1

            if self.eye_closed_frames == 3:
                self.blink_count += 1
                self.log_event("Blink")

            if self.eye_closed_frames > 20:
                status = "Drowsy"
                self.drowsy_count += 1
                self.log_event("Drowsy Alert")
                winsound.Beep(1000, 800)
        else:
            self.eye_closed_frames = 0

        self.frame_count += 1
        fps = int(self.frame_count / (time.time() - self.start_time))

        return frame, status, fps


class DrowsinessApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Placement-Level AI Driver Drowsiness Detection")
        self.root.geometry("1100x800")
        self.root.configure(bg="#0F0F0F")

        self.detector = DrowsinessDetector()
        self.cap = None
        self.running = False

        self.build_ui()

    def build_ui(self):

        title = tk.Label(self.root,
                         text="AI Driver Drowsiness Monitoring System",
                         font=("Arial", 26, "bold"),
                         bg="#0F0F0F", fg="white")
        title.pack(pady=15)

        self.video_label = tk.Label(self.root)
        self.video_label.pack()

        self.status_label = tk.Label(self.root,
                                     text="Status: Stopped",
                                     font=("Arial", 20),
                                     bg="#0F0F0F", fg="orange")
        self.status_label.pack(pady=10)

        stats_frame = tk.Frame(self.root, bg="#0F0F0F")
        stats_frame.pack(pady=10)

        self.blink_label = tk.Label(stats_frame,
                                    text="Blinks: 0",
                                    font=("Arial", 16),
                                    bg="#0F0F0F", fg="cyan")
        self.blink_label.grid(row=0, column=0, padx=30)

        self.drowsy_label = tk.Label(stats_frame,
                                     text="Drowsy Alerts: 0",
                                     font=("Arial", 16),
                                     bg="#0F0F0F", fg="red")
        self.drowsy_label.grid(row=0, column=1, padx=30)

        self.fps_label = tk.Label(stats_frame,
                                  text="FPS: 0",
                                  font=("Arial", 16),
                                  bg="#0F0F0F", fg="yellow")
        self.fps_label.grid(row=0, column=2, padx=30)

        button_frame = tk.Frame(self.root, bg="#0F0F0F")
        button_frame.pack(pady=20)

        tk.Button(button_frame, text="Start",
                  command=self.start,
                  font=("Arial", 14),
                  bg="green", fg="white", width=12).grid(row=0, column=0, padx=15)

        tk.Button(button_frame, text="Stop",
                  command=self.stop,
                  font=("Arial", 14),
                  bg="red", fg="white", width=12).grid(row=0, column=1, padx=15)

        tk.Button(button_frame, text="Exit",
                  command=self.exit_app,
                  font=("Arial", 14),
                  bg="gray", fg="white", width=12).grid(row=0, column=2, padx=15)

    def start(self):
        if not self.running:
            self.cap = cv2.VideoCapture(0)
            self.running = True
            self.update_frame()

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.status_label.config(text="Status: Stopped", fg="orange")

    def update_frame(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.flip(frame, 1)

        frame, status, fps = self.detector.process_frame(frame)

        self.status_label.config(
            text=f"Status: {status}",
            fg="red" if status == "Drowsy" else "green"
        )

        self.blink_label.config(
            text=f"Blinks: {self.detector.blink_count}")
        self.drowsy_label.config(
            text=f"Drowsy Alerts: {self.detector.drowsy_count}")
        self.fps_label.config(text=f"FPS: {fps}")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.video_label.after(10, self.update_frame)

    def exit_app(self):
        self.stop()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = DrowsinessApp(root)
    root.mainloop()