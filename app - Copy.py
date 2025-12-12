import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from datetime import datetime
import threading
from PIL import Image, ImageTk
import pygame
import time

class PatientMonitoringApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Patient Monitoring System")
        self.root.geometry("800x600")

        self.video_path = ""
        self.is_recording = False
        self.is_running = False
        self.log_file = "patient_log.txt"
        self.alarm_playing = False
        self.cap = None

        self.create_widgets()
        self.pose = mp.solutions.pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.mp_drawing = mp.solutions.drawing_utils

        pygame.mixer.init()
        self.alarm_sound = pygame.mixer.Sound('alarm.mp3')

    def create_widgets(self):
        self.video_label = tk.Label(self.root, text="Video Feed", font=("Helvetica", 24))
        self.video_label.pack(pady=10)

        self.canvas = tk.Canvas(self.root, width=640, height=480)
        self.canvas.pack(pady=10)

        self.controls_frame = tk.Frame(self.root)
        self.controls_frame.pack(pady=10)

        self.open_button = tk.Button(self.controls_frame, text="Open Video", command=self.open_video)
        self.open_button.pack(side=tk.LEFT, padx=5)

        self.play_button = tk.Button(self.controls_frame, text="Play", command=self.play_video, state=tk.DISABLED)
        self.play_button.pack(side=tk.LEFT, padx=5)

        self.pause_button = tk.Button(self.controls_frame, text="Pause", command=self.pause_video, state=tk.DISABLED)
        self.pause_button.pack(side=tk.LEFT, padx=5)

        self.stop_button = tk.Button(self.controls_frame, text="Stop", command=self.stop_video, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=5)

        self.record_button = tk.Button(self.controls_frame, text="Record", command=self.toggle_recording)
        self.record_button.pack(side=tk.LEFT, padx=5)

        self.live_button = tk.Button(self.controls_frame, text="Live", command=self.live_video)
        self.live_button.pack(side=tk.LEFT, padx=5)

        self.fullscreen_var = tk.BooleanVar()
        self.fullscreen_check = tk.Checkbutton(self.controls_frame, text="Fullscreen", variable=self.fullscreen_var, command=self.toggle_fullscreen)
        self.fullscreen_check.pack(side=tk.LEFT, padx=5)

        self.status_label = tk.Label(self.root, text="Status: Idle", font=("Helvetica", 14))
        self.status_label.pack(pady=10)

    def open_video(self):
        self.video_path = filedialog.askopenfilename(
            title="Select video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov")]
        )
        if self.video_path:
            self.status_label.config(text="Status: Video Loaded")
            self.play_button.config(state=tk.NORMAL)
            self.pause_button.config(state=tk.DISABLED)
            self.stop_button.config(state=tk.DISABLED)

    def play_video(self):
        if self.video_path:
            self.status_label.config(text="Status: Playing")
            self.play_button.config(state=tk.DISABLED)
            self.pause_button.config(state=tk.NORMAL)
            self.stop_button.config(state=tk.NORMAL)
            self.is_running = True
            threading.Thread(target=self.process_video, daemon=True).start()

    def live_video(self):
        self.status_label.config(text="Status: Live Monitoring")
        self.play_button.config(state=tk.DISABLED)
        self.pause_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.NORMAL)
        self.is_running = True
        threading.Thread(target=self.process_live, daemon=True).start()

    def pause_video(self):
        self.is_running = False
        self.status_label.config(text="Status: Paused")
        self.play_button.config(state=tk.NORMAL)
        self.pause_button.config(state=tk.DISABLED)

    def stop_video(self):
        self.is_running = False
        self.status_label.config(text="Status: Stopped")
        self.play_button.config(state=tk.NORMAL)
        self.pause_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.DISABLED)
        self.is_recording = False
        if self.cap:
            self.cap.release()
        self.cap = None

    def toggle_recording(self):
        self.is_recording = not self.is_recording
        self.record_button.config(text="Stop Recording" if self.is_recording else "Record")
        if self.video_path and self.is_running:
            self.status_label.config(text="Status: Recording" if self.is_recording else "Status: Playing")

    def toggle_fullscreen(self):
        self.root.attributes("-fullscreen", self.fullscreen_var.get())

    def classify_position(self, landmarks, prev_landmarks):
        head_y = landmarks[mp.solutions.pose.PoseLandmark.NOSE.value].y
        left_hip_y = landmarks[mp.solutions.pose.PoseLandmark.LEFT_HIP.value].y
        right_hip_y = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_HIP.value].y
        left_ankle_y = landmarks[mp.solutions.pose.PoseLandmark.LEFT_ANKLE.value].y
        right_ankle_y = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_ANKLE.value].y

        hip_y = (left_hip_y + right_hip_y) / 2
        ankle_y = (left_ankle_y + right_ankle_y) / 2

        # Adjusted calculations for better detection
        standing_conf = max(0, min(100, (hip_y - head_y) * 200))  # Head above hips
        sitting_conf = max(0, min(100, ((hip_y - ankle_y) * 150) if head_y < ankle_y else 0))  # Hips between head and ankles
        lying_conf = max(0, min(100, (1 - abs(head_y - hip_y) - abs(hip_y - ankle_y)) * 100))  # All points aligned

        if prev_landmarks:
            displacements = [
                ((l.x - p.x) ** 2 + (l.y - p.y) ** 2) ** 0.5
                for l, p in zip(landmarks, prev_landmarks)
            ]
            avg_displacement = np.mean(displacements)

            fall_prob = min(100, max(0, (avg_displacement - 0.05) * 200))
            pain_prob = min(100, max(0, (avg_displacement - 0.15) * 200))
            vomiting = (landmarks[mp.solutions.pose.PoseLandmark.NOSE.value].y -
                       prev_landmarks[mp.solutions.pose.PoseLandmark.NOSE.value].y) > 0.1
            vomiting_prob = 100 if vomiting else 0

            return fall_prob, pain_prob, vomiting_prob, standing_conf, sitting_conf, lying_conf
        return 0, 0, 0, standing_conf, sitting_conf, lying_conf

    def process_video(self):
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            messagebox.showerror("Error", f"Could not open video file {self.video_path}")
            return

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        frame_time = 1/fps if fps > 0 else 0.033
        
        prev_landmarks = None
        out = None

        while self.is_running and self.cap.isOpened():
            start_time = time.time()
            ret, frame = self.cap.read()
            if not ret:
                break

            frame, prev_landmarks, out = self.process_frame(frame, prev_landmarks, out)
            
            elapsed = time.time() - start_time
            sleep_time = max(0, frame_time - elapsed)
            time.sleep(sleep_time)

        if out:
            out.release()
        self.stop_video()

    def process_live(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open webcam.")
            return

        frame_time = 0.033
        prev_landmarks = None
        out = None

        while self.is_running and self.cap.isOpened():
            start_time = time.time()
            ret, frame = self.cap.read()
            if not ret:
                break

            frame, prev_landmarks, out = self.process_frame(frame, prev_landmarks, out)
            
            elapsed = time.time() - start_time
            sleep_time = max(0, frame_time - elapsed)
            time.sleep(sleep_time)

        if out:
            out.release()
        self.stop_video()

    def process_frame(self, frame, prev_landmarks, out):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(frame_rgb)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            fall_prob, pain_prob, vomiting_prob, standing_conf, sitting_conf, lying_conf = self.classify_position(landmarks, prev_landmarks)
            self.mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)

            frame = cv2.resize(frame, (640, 480))

            y_pos = 20
            text_size = 0.6
            cv2.putText(frame, f"Standing: {standing_conf:.1f}%", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, text_size, (255, 255, 0), 2)
            y_pos += 25
            cv2.putText(frame, f"Sitting: {sitting_conf:.1f}%", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, text_size, (255, 255, 0), 2)
            y_pos += 25
            cv2.putText(frame, f"Lying: {lying_conf:.1f}%", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, text_size, (255, 255, 0), 2)
            y_pos += 25
            cv2.putText(frame, f"Fall Risk: {fall_prob:.1f}%", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, text_size, (0, 0, 255), 2)
            y_pos += 25
            cv2.putText(frame, f"Pain Risk: {pain_prob:.1f}%", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, text_size, (0, 0, 255), 2)
            y_pos += 25
            cv2.putText(frame, f"Vomiting Risk: {vomiting_prob:.1f}%", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, text_size, (0, 0, 255), 2)

            if fall_prob > 50 and pain_prob > 50 and not self.alarm_playing:
                self.alarm_playing = True
                threading.Thread(target=self.play_alarm, daemon=True).start()

            if self.is_recording:
                if out is None:
                    fourcc = cv2.VideoWriter_fourcc(*'XVID')
                    out = cv2.VideoWriter('output.avi', fourcc, 20.0, (640, 480))
                out.write(frame)

            self.log_position(fall_prob, pain_prob, vomiting_prob, standing_conf, sitting_conf, lying_conf)
            prev_landmarks = landmarks

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame)
        img_tk = ImageTk.PhotoImage(image=img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
        self.canvas.image = img_tk
        self.root.update_idletasks()

        return frame, prev_landmarks, out

    def log_position(self, fall_prob, pain_prob, vomiting_prob, standing_conf, sitting_conf, lying_conf):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_file, "a") as f:
            f.write(f"{timestamp} - Standing: {standing_conf:.1f}%, Sitting: {sitting_conf:.1f}%, "
                   f"Lying: {lying_conf:.1f}%, Fall Risk: {fall_prob:.1f}%, Pain Risk: {pain_prob:.1f}%, "
                   f"Vomiting Risk: {vomiting_prob:.1f}%\n")

    def play_alarm(self):
        self.alarm_sound.play()
        time.sleep(10)
        self.alarm_sound.stop()
        self.alarm_playing = False

if __name__ == "__main__":
    root = tk.Tk()
    app = PatientMonitoringApp(root)
    root.mainloop()