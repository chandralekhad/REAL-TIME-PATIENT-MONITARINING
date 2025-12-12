import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk, scrolledtext
from datetime import datetime
import threading
from PIL import Image, ImageTk
import pygame
import time
import os
import json
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class PatientMonitoringApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Advanced Patient Monitoring System")
        self.root.geometry("1200x900")
        
        # Theme colors
        self.bg_color = "#f0f0f0"
        self.accent_color = "#4a7abc"
        self.text_color = "#333333"
        self.alert_color = "#e74c3c"
        self.root.configure(bg=self.bg_color)
        
        # State variables
        self.video_path = ""
        self.is_recording = False
        self.is_running = False
        self.patients = self.load_patients()
        self.current_patient = None
        self.cap = None
        self.alarm_playing = False
        self.monitoring_history = []
        
        # Settings
        self.fall_threshold_var = tk.IntVar(value=50)
        self.pain_threshold_var = tk.IntVar(value=50)
        self.vomiting_threshold_var = tk.IntVar(value=50)
        self.auto_record_var = tk.BooleanVar(value=False)
        self.record_duration_var = tk.IntVar(value=30)
        self.monitoring_interval = 1.0  # seconds
        
        # MediaPipe
        self.pose = mp.solutions.pose.Pose(
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
            model_complexity=2
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles
        
        # Create folders
        self.create_directories()
        
        # Audio
        pygame.mixer.init()
        try:
            self.alarm_sound = pygame.mixer.Sound('alarm.mp3')
        except Exception:
            print("Warning: Could not load alarm sound. Using system beep instead.")
            self.alarm_sound = None
        
        # Build UI
        self.create_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def create_directories(self):
        for d in ["patients", "recordings", "logs", "reports"]:
            os.makedirs(d, exist_ok=True)

    def load_patients(self):
        try:
            path = "patients/patient_data.json"
            if os.path.exists(path):
                with open(path, 'r') as f:
                    return json.load(f)
        except Exception as e:
            print(f"Error loading patient data: {e}")
        return []

    def save_patients(self):
        try:
            with open("patients/patient_data.json", 'w') as f:
                json.dump(self.patients, f, indent=4)
        except Exception as e:
            print(f"Error saving patient data: {e}")

    def create_ui(self):
        main = ttk.Frame(self.root)
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.notebook = ttk.Notebook(main)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        self.monitor_tab = ttk.Frame(self.notebook)
        self.patients_tab = ttk.Frame(self.notebook)
        self.analytics_tab = ttk.Frame(self.notebook)
        self.settings_tab = ttk.Frame(self.notebook)
        
        self.notebook.add(self.monitor_tab, text="Monitoring")
        self.notebook.add(self.patients_tab, text="Patients")
        self.notebook.add(self.analytics_tab, text="Analytics")
        self.notebook.add(self.settings_tab, text="Settings")
        
        self.setup_monitoring_tab()
        self.setup_patients_tab()
        self.setup_analytics_tab()
        self.setup_settings_tab()

        status = ttk.Frame(self.root, relief=tk.SUNKEN)
        status.pack(side=tk.BOTTOM, fill=tk.X)
        self.status_label = ttk.Label(status, text="Status: Ready", padding=(5,2))
        self.status_label.pack(side=tk.LEFT)
        self.version_label = ttk.Label(status, text="v2.0", padding=(5,2))
        self.version_label.pack(side=tk.RIGHT)

    def setup_monitoring_tab(self):
        left = ttk.Frame(self.monitor_tab)
        right = ttk.Frame(self.monitor_tab)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False, padx=5, pady=5)

        # Video feed
        vf = ttk.LabelFrame(left, text="Video Feed")
        vf.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.video_label = ttk.Label(vf, text="No source selected")
        self.video_label.pack(pady=10)
        self.canvas = tk.Canvas(vf, width=640, height=480, bg="black")
        self.canvas.pack(padx=10, pady=10)

        # Controls
        cf = ttk.LabelFrame(left, text="Controls")
        cf.pack(fill=tk.X, padx=5, pady=5)
        sf = ttk.Frame(cf)
        sf.pack(fill=tk.X, padx=5, pady=5)
        ttk.Label(sf, text="Source:").pack(side=tk.LEFT, padx=5)
        self.source_var = tk.StringVar(value="webcam")
        ttk.Radiobutton(sf, text="Webcam", variable=self.source_var, value="webcam").pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(sf, text="Video File", variable=self.source_var, value="file").pack(side=tk.LEFT, padx=5)
        self.open_button = ttk.Button(sf, text="Select Source", command=self.select_source)
        self.open_button.pack(side=tk.LEFT, padx=10)

        pf = ttk.Frame(cf)
        pf.pack(fill=tk.X, padx=5, pady=5)
        self.play_button = ttk.Button(pf, text="▶ Start", command=self.start_monitoring, state=tk.DISABLED)
        self.play_button.pack(side=tk.LEFT, padx=5)
        self.pause_button = ttk.Button(pf, text="⏸️ Pause", command=self.pause_video, state=tk.DISABLED)
        self.pause_button.pack(side=tk.LEFT, padx=5)
        self.stop_button = ttk.Button(pf, text="⏹️ Stop", command=self.stop_video, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=5)
        self.record_button = ttk.Button(pf, text="🔴 Record", command=self.toggle_recording)
        self.record_button.pack(side=tk.LEFT, padx=5)
        self.fullscreen_var = tk.BooleanVar()
        ttk.Checkbutton(pf, text="Fullscreen", variable=self.fullscreen_var, command=self.toggle_fullscreen).pack(side=tk.LEFT, padx=5)

        # Patient info
        inf = ttk.LabelFrame(right, text="Patient Information")
        inf.pack(fill=tk.X, padx=5, pady=5)
        ttk.Label(inf, text="Active Patient:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
        self.patient_var = tk.StringVar(value="None")
        self.patient_dropdown = ttk.Combobox(inf, textvariable=self.patient_var, state="readonly")
        self.patient_dropdown.grid(row=0, column=1, sticky=tk.W, padx=5, pady=5)
        self.patient_dropdown.bind("<<ComboboxSelected>>", self.select_patient)
        self.update_patient_dropdown()
        self.patient_details = ttk.Label(inf, text="No patient selected")
        self.patient_details.grid(row=1, column=0, columnspan=2, sticky=tk.W, padx=5, pady=5)

        # Real-time panel
        mf = ttk.LabelFrame(right, text="Real-time Monitoring")
        mf.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        pfm = ttk.Frame(mf)
        pfm.pack(fill=tk.X, padx=5, pady=5)
        for i, label in enumerate(["Standing", "Sitting", "Lying"]):
            ttk.Label(pfm, text=f"{label}:").grid(row=i, column=0, sticky=tk.W, padx=5, pady=2)
        self.standing_var = tk.DoubleVar()
        self.standing_bar = ttk.Progressbar(pfm, variable=self.standing_var, length=150)
        self.standing_bar.grid(row=0, column=1)
        self.standing_label = ttk.Label(pfm, text="0%")
        self.standing_label.grid(row=0, column=2)
        self.sitting_var = tk.DoubleVar()
        self.sitting_bar = ttk.Progressbar(pfm, variable=self.sitting_var, length=150)
        self.sitting_bar.grid(row=1, column=1)
        self.sitting_label = ttk.Label(pfm, text="0%")
        self.sitting_label.grid(row=1, column=2)
        self.lying_var = tk.DoubleVar()
        self.lying_bar = ttk.Progressbar(pfm, variable=self.lying_var, length=150)
        self.lying_bar.grid(row=2, column=1)
        self.lying_label = ttk.Label(pfm, text="0%")
        self.lying_label.grid(row=2, column=2)

        rfm = ttk.Frame(mf)
        rfm.pack(fill=tk.X, padx=5, pady=5)
        for i, label in enumerate(["Fall", "Pain", "Vomiting"]):
            ttk.Label(rfm, text=f"{label}:").grid(row=i, column=0, sticky=tk.W, padx=5, pady=2)
        self.fall_var = tk.DoubleVar()
        self.fall_bar = ttk.Progressbar(rfm, variable=self.fall_var, length=150)
        self.fall_bar.grid(row=0, column=1)
        self.fall_label = ttk.Label(rfm, text="0%")
        self.fall_label.grid(row=0, column=2)
        self.pain_var = tk.DoubleVar()
        self.pain_bar = ttk.Progressbar(rfm, variable=self.pain_var, length=150)
        self.pain_bar.grid(row=1, column=1)
        self.pain_label = ttk.Label(rfm, text="0%")
        self.pain_label.grid(row=1, column=2)
        self.vomiting_var = tk.DoubleVar()
        self.vomiting_bar = ttk.Progressbar(rfm, variable=self.vomiting_var, length=150)
        self.vomiting_bar.grid(row=2, column=1)
        self.vomiting_label = ttk.Label(rfm, text="0%")
        self.vomiting_label.grid(row=2, column=2)

        nf = ttk.LabelFrame(right, text="Notifications")
        nf.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.notification_text = scrolledtext.ScrolledText(nf, width=30, height=10, wrap=tk.WORD, state=tk.DISABLED)
        self.notification_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        btnf = ttk.Frame(right)
        btnf.pack(fill=tk.X, padx=5, pady=10)
        ttk.Button(btnf, text="Generate Report", command=self.generate_report).pack(side=tk.LEFT, padx=5)
        ttk.Button(btnf, text="Clear Alerts", command=self.clear_alerts).pack(side=tk.LEFT, padx=5)
        ttk.Button(btnf, text="Help", command=self.show_help).pack(side=tk.RIGHT, padx=5)

    def setup_patients_tab(self):
        left = ttk.Frame(self.patients_tab)
        right = ttk.Frame(self.patients_tab)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        lf = ttk.LabelFrame(left, text="Patient List")
        lf.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        cols = ("id", "name", "age", "gender", "room")
        self.patient_tree = ttk.Treeview(lf, columns=cols, show="headings")
        for c, w in zip(cols, [50, 150, 50, 80, 80]):
            self.patient_tree.heading(c, text=c.capitalize())
            self.patient_tree.column(c, width=w)
        sb = ttk.Scrollbar(lf, orient=tk.VERTICAL, command=self.patient_tree.yview)
        self.patient_tree.configure(yscroll=sb.set)
        self.patient_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.patient_tree.bind("<<TreeviewSelect>>", self.on_patient_select)

        ff = ttk.LabelFrame(right, text="Patient Information")
        ff.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        labels = ["Patient ID:", "Name:", "Age:", "Gender:", "Room:"]
        vars = []
        for i, lab in enumerate(labels):
            ttk.Label(ff, text=lab).grid(row=i, column=0, sticky=tk.W, padx=5, pady=5)
            v = tk.StringVar()
            ent = ttk.Entry(ff, textvariable=v)
            ent.grid(row=i, column=1, sticky=tk.W+tk.E, padx=5, pady=5)
            vars.append(v)
        (self.patient_id_var, self.patient_name_var,
         self.patient_age_var, self.patient_gender_var,
         self.patient_room_var) = vars
        gender_combo = ttk.Combobox(ff, textvariable=self.patient_gender_var, values=["Male", "Female", "Other"])
        gender_combo.grid(row=3, column=1, sticky=tk.W+tk.E, padx=5, pady=5)
        ttk.Label(ff, text="Medical Notes:").grid(row=5, column=0, sticky=tk.W, padx=5, pady=5)
        self.patient_notes_text = scrolledtext.ScrolledText(ff, width=30, height=10, wrap=tk.WORD)
        self.patient_notes_text.grid(row=6, column=0, columnspan=2, sticky=tk.W+tk.E, padx=5, pady=5)
        bf = ttk.Frame(ff)
        bf.grid(row=7, column=0, columnspan=2, pady=10)
        ttk.Button(bf, text="Add New", command=self.add_patient).pack(side=tk.LEFT, padx=5)
        ttk.Button(bf, text="Update", command=self.update_patient).pack(side=tk.LEFT, padx=5)
        ttk.Button(bf, text="Delete", command=self.delete_patient).pack(side=tk.LEFT, padx=5)
        ttk.Button(bf, text="Clear Form", command=self.clear_patient_form).pack(side=tk.LEFT, padx=5)
        self.load_patient_tree()

    def setup_analytics_tab(self):
        cf = ttk.Frame(self.analytics_tab)
        cf.pack(fill=tk.X, padx=10, pady=10)
        ttk.Label(cf, text="Patient:").pack(side=tk.LEFT, padx=5)
        self.analytics_patient_var = tk.StringVar()
        self.analytics_patient_combo = ttk.Combobox(cf, textvariable=self.analytics_patient_var, state="readonly")
        self.analytics_patient_combo.pack(side=tk.LEFT, padx=5)
        self.update_patient_dropdown()
        ttk.Button(cf, text="Generate Chart", command=self.generate_chart).pack(side=tk.LEFT, padx=15)
        ttk.Button(cf, text="Export Data", command=self.export_analytics).pack(side=tk.LEFT, padx=5)
        cf2 = ttk.Frame(self.analytics_tab)
        cf2.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.fig = plt.figure(figsize=(10,6))
        self.ax = self.fig.add_subplot(111)
        self.chart_canvas = FigureCanvasTkAgg(self.fig, master=cf2)
        self.chart_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.create_default_chart()

    def setup_settings_tab(self):
        mf = ttk.LabelFrame(self.settings_tab, text="Monitoring Settings")
        mf.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        ttk.Label(mf, text="Fall Alert Threshold (%):").grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
        ttk.Spinbox(mf, from_=0, to=100, textvariable=self.fall_threshold_var, width=5).grid(row=0, column=1)
        ttk.Label(mf, text="Pain Alert Threshold (%):").grid(row=1, column=0, sticky=tk.W, padx=5, pady=5)
        ttk.Spinbox(mf, from_=0, to=100, textvariable=self.pain_threshold_var, width=5).grid(row=1, column=1)
        ttk.Label(mf, text="Vomiting Alert Threshold (%):").grid(row=2, column=0, sticky=tk.W, padx=5, pady=5)
        ttk.Spinbox(mf, from_=0, to=100, textvariable=self.vomiting_threshold_var, width=5).grid(row=2, column=1)
        ttk.Checkbutton(mf, text="Enable Auto Recording on Alert", variable=self.auto_record_var).grid(row=3, column=0, columnspan=2, sticky=tk.W, padx=5, pady=5)
        ttk.Label(mf, text="Recording Duration (s):").grid(row=4, column=0, sticky=tk.W, padx=5, pady=5)
        ttk.Spinbox(mf, from_=5, to=300, textvariable=self.record_duration_var, width=5).grid(row=4, column=1)

    def select_source(self):
        if self.source_var.get() == 'file':
            path = filedialog.askopenfilename(title="Select video file", filetypes=[("Video files","*.mp4 *.avi *.mov")])
            if path:
                self.video_path = path
                self.video_label.config(text=os.path.basename(path))
                self.play_button.config(state=tk.NORMAL)
        else:
            self.video_label.config(text="Webcam")
            self.play_button.config(state=tk.NORMAL)

    def start_monitoring(self):
        self.is_running = True
        self.play_button.config(state=tk.DISABLED)
        self.pause_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.NORMAL)
        self.status_label.config(text="Status: Monitoring")
        if self.source_var.get() == 'file':
            threading.Thread(target=self.process_video, daemon=True).start()
        else:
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
        self.status_label.config(text="Status: Recording" if self.is_recording else "Status: Monitoring")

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
        standing_conf = max(0, min(100, (hip_y - head_y) * 200))
        sitting_conf = max(0, min(100, ((hip_y - ankle_y) * 150) if head_y < ankle_y else 0))
        lying_conf = max(0, min(100, (1 - abs(head_y - hip_y) - abs(hip_y - ankle_y)) * 100))
        if prev_landmarks:
            disps = [((l.x - p.x)**2 + (l.y - p.y)**2)**0.5 for l, p in zip(landmarks, prev_landmarks)]
            avg_disp = np.mean(disps)
            fall_prob = min(100, max(0, (avg_disp - 0.05)*200))
            pain_prob = min(100, max(0, (avg_disp - 0.15)*200))
            vomiting = (landmarks[mp.solutions.pose.PoseLandmark.NOSE.value].y - prev_landmarks[mp.solutions.pose.PoseLandmark.NOSE.value].y) > 0.1
            vomiting_prob = 100 if vomiting else 0
            return fall_prob, pain_prob, vomiting_prob, standing_conf, sitting_conf, lying_conf
        return 0, 0, 0, standing_conf, sitting_conf, lying_conf

    def log_position(self, fall_prob, pain_prob, vomiting_prob, standing_conf, sitting_conf, lying_conf):
        if not self.current_patient:
            return
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lf = f"logs/patient_{self.current_patient['id']}_log.txt"
        line = f"{ts},{standing_conf:.1f},{sitting_conf:.1f},{lying_conf:.1f},{fall_prob:.1f},{pain_prob:.1f},{vomiting_prob:.1f}\n"
        with open(lf, 'a') as f:
            f.write(line)
        self.monitoring_history.append({
            'timestamp': ts,
            'standing': standing_conf,
            'sitting': sitting_conf,
            'lying': lying_conf,
            'fall': fall_prob,
            'pain': pain_prob,
            'vomiting': vomiting_prob
        })
        # Notifications and auto-record
        if fall_prob > self.fall_threshold_var.get():
            self.add_notification(f"Fall risk high: {fall_prob:.1f}%")
        if pain_prob > self.pain_threshold_var.get():
            self.add_notification(f"Pain risk high: {pain_prob:.1f}%")
        if vomiting_prob > self.vomiting_threshold_var.get():
            self.add_notification("Vomiting risk detected")
        if self.auto_record_var.get() and not self.is_recording and (
           fall_prob > self.fall_threshold_var.get() or
           pain_prob > self.pain_threshold_var.get() or
           vomiting_prob > self.vomiting_threshold_var.get()):
            self.toggle_recording()
            threading.Timer(self.record_duration_var.get(), self.toggle_recording).start()

    def add_notification(self, text):
        ts = datetime.now().strftime("%H:%M:%S")
        self.notification_text.config(state=tk.NORMAL)
        self.notification_text.insert(tk.END, f"{ts} - {text}\n")
        self.notification_text.config(state=tk.DISABLED)
        if self.alarm_sound and not self.alarm_playing:
            threading.Thread(target=self.play_alarm, daemon=True).start()

    def play_alarm(self):
        self.alarm_playing = True
        if self.alarm_sound:
            self.alarm_sound.play()
            time.sleep(10)
            self.alarm_sound.stop()
        else:
            for _ in range(3):
                print('\a')
                time.sleep(1)
        self.alarm_playing = False

    def process_video(self):
        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        ft = 1 / fps
        prev_l = None
        out = None
        while self.is_running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            prev_l, out = self._handle_frame(frame, prev_l, out)
            time.sleep(ft)
        if out:
            out.release()
        cap.release()
        self.stop_video()

    def process_live(self):
        cap = cv2.VideoCapture(0)
        prev_l = None
        out = None
        while self.is_running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            prev_l, out = self._handle_frame(frame, prev_l, out)
            time.sleep(self.monitoring_interval)
        if out:
            out.release()
        cap.release()
        self.stop_video()

    def _handle_frame(self, frame, prev_landmarks, out):
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.pose.process(img)
        if res.pose_landmarks:
            lms = res.pose_landmarks.landmark
            fall, pain, vom, stand, sit, lie = self.classify_position(lms, prev_landmarks)
            self.mp_drawing.draw_landmarks(
                frame, res.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS,
                self.mp_styles.DrawingSpec(color=(0,255,0)),
                self.mp_styles.DrawingSpec(color=(0,0,255))
            )
            # Update UI bars
            for var, val, label in [
                (self.standing_var, stand, self.standing_label),
                (self.sitting_var, sit, self.sitting_label),
                (self.lying_var, lie, self.lying_label),
                (self.fall_var, fall, self.fall_label),
                (self.pain_var, pain, self.pain_label),
                (self.vomiting_var, vom, self.vomiting_label)
            ]:
                var.set(val)
                label.config(text=f"{val:.1f}%")
            # Recording
            if self.is_recording:
                if out is None:
                    fourcc = cv2.VideoWriter_fourcc(*'XVID')
                    fname = f"recordings/patient_{self.current_patient['id']}_{int(time.time())}.avi"
                    out = cv2.VideoWriter(fname, fourcc, 20.0, (frame.shape[1], frame.shape[0]))
                out.write(frame)
            self.log_position(fall, pain, vom, stand, sit, lie)
            prev_landmarks = lms
        # Display frame
        disp = cv2.resize(frame, (640, 480))
        imgtk = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)))
        self.canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
        self.canvas.image = imgtk
        self.root.update_idletasks()
        return prev_landmarks, out

    def update_patient_dropdown(self):
        """Refresh the patient and analytics dropdowns."""
        names = [p['name'] for p in self.patients]
        self.patient_dropdown['values'] = names
        if hasattr(self, 'analytics_patient_combo'):
            self.analytics_patient_combo['values'] = names

    def select_patient(self, event=None):
        name = self.patient_var.get()
        self.current_patient = next((p for p in self.patients if p['name'] == name), None)
        if self.current_patient:
            det = self.current_patient
            txt = f"ID: {det['id']}\nAge: {det['age']}\nGender: {det['gender']}\nRoom: {det['room']}"
            self.patient_details.config(text=txt)

    def load_patient_tree(self):
        for i in self.patient_tree.get_children():
            self.patient_tree.delete(i)
        for p in self.patients:
            self.patient_tree.insert('', tk.END, values=(p['id'], p['name'], p['age'], p['gender'], p['room']))

    def on_patient_select(self, event):
        sel = self.patient_tree.focus()
        if not sel:
            return
        vals = self.patient_tree.item(sel, 'values')
        pid = vals[0]
        p = next((x for x in self.patients if str(x['id']) == str(pid)), None)
        if p:
            self.patient_id_var.set(p['id'])
            self.patient_name_var.set(p['name'])
            self.patient_age_var.set(p['age'])
            self.patient_gender_var.set(p['gender'])
            self.patient_room_var.set(p['room'])
            self.patient_notes_text.delete('1.0', tk.END)
            self.patient_notes_text.insert(tk.END, p.get('notes', ''))

    def clear_patient_form(self):
        for var in [self.patient_id_var, self.patient_name_var, self.patient_age_var,
                    self.patient_gender_var, self.patient_room_var]:
            var.set('')
        self.patient_notes_text.delete('1.0', tk.END)

    def add_patient(self):
        pid = self.patient_id_var.get().strip()
        if not pid:
            messagebox.showwarning("Input Error", "Patient ID required")
            return
        if any(str(x['id']) == pid for x in self.patients):
            messagebox.showwarning("Input Error", "Patient ID exists")
            return
        new = {
            'id': pid,
            'name': self.patient_name_var.get().strip(),
            'age': self.patient_age_var.get().strip(),
            'gender': self.patient_gender_var.get().strip(),
            'room': self.patient_room_var.get().strip(),
            'notes': self.patient_notes_text.get('1.0', tk.END).strip()
        }
        self.patients.append(new)
        self.save_patients()
        self.load_patient_tree()
        self.update_patient_dropdown()
        self.clear_patient_form()

    def update_patient(self):
        pid = self.patient_id_var.get().strip()
        for i, p in enumerate(self.patients):
            if str(p['id']) == pid:
                self.patients[i] = {
                    'id': pid,
                    'name': self.patient_name_var.get().strip(),
                    'age': self.patient_age_var.get().strip(),
                    'gender': self.patient_gender_var.get().strip(),
                    'room': self.patient_room_var.get().strip(),
                    'notes': self.patient_notes_text.get('1.0', tk.END).strip()
                }
                self.save_patients()
                self.load_patient_tree()
                self.update_patient_dropdown()
                return
        messagebox.showwarning("Update Error", "Select a valid patient")

    def delete_patient(self):
        pid = self.patient_id_var.get().strip()
        self.patients = [p for p in self.patients if str(p['id']) != pid]
        self.save_patients()
        self.load_patient_tree()
        self.update_patient_dropdown()
        self.clear_patient_form()

    def create_default_chart(self):
        self.ax.clear()
        self.ax.text(0.5, 0.5, "No Data", ha='center', va='center')
        self.chart_canvas.draw()

    def generate_chart(self):
        name = self.analytics_patient_var.get()
        if not name:
            messagebox.showwarning("Input Error", "Select a patient")
            return
        p = next((x for x in self.patients if x['name'] == name), None)
        lf = f"logs/patient_{p['id']}_log.txt"
        if not os.path.exists(lf):
            messagebox.showinfo("No Data", "No logs for this patient")
            return
        data = np.genfromtxt(lf, delimiter=',', skip_header=0)
        if data.ndim == 1:
            data = data[np.newaxis, :]
        vals = data[:, 1:].astype(float)
        labels = ["Standing", "Sitting", "Lying", "Fall", "Pain", "Vomiting"]
        avgs = np.mean(vals, axis=0)
        self.ax.clear()
        colors = [self.accent_color]*3 + [self.alert_color]*3
        self.ax.bar(labels, avgs, color=colors)
        self.ax.set_title(f"Average Metrics for {name}")
        self.chart_canvas.draw()

    def export_analytics(self):
        name = self.analytics_patient_var.get()
        if not name:
            messagebox.showwarning("Input Error", "Select a patient")
            return
        p = next((x for x in self.patients if x['name'] == name), None)
        lf = f"logs/patient_{p['id']}_log.txt"
        if not os.path.exists(lf):
            messagebox.showinfo("No Data", "No logs to export")
            return
        sp = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if sp:
            import shutil
            shutil.copy(lf, sp)
            messagebox.showinfo("Exported", f"Data exported to {sp}")

    def generate_report(self):
        if not self.current_patient:
            messagebox.showwarning("No Patient", "Select a patient first")
            return
        rid = self.current_patient['id']
        lf = f"logs/patient_{rid}_log.txt"
        if not os.path.exists(lf):
            messagebox.showinfo("No Data", "No logs to report")
            return
        rp = f"reports/report_{rid}_{int(time.time())}.txt"
        with open(lf, 'r') as src, open(rp, 'w') as dst:
            dst.write(f"Report for patient {rid} - {self.current_patient['name']}\n\n")
            dst.write(src.read())
        messagebox.showinfo("Report Generated", f"Report saved to {rp}")

    def clear_alerts(self):
        self.notification_text.config(state=tk.NORMAL)
        self.notification_text.delete('1.0', tk.END)
        self.notification_text.config(state=tk.DISABLED)

    def show_help(self):
        txt = (
            "Monitoring: start/stop live or file feed.\n"
            "Patients: manage patient records.\n"
            "Analytics: generate/export charts.\n"
            "Settings: adjust thresholds and recording."
        )
        messagebox.showinfo("Help", txt)

    def on_closing(self):
        if messagebox.askokcancel("Quit", "Do you want to quit?"):
            self.save_patients()
            self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = PatientMonitoringApp(root)
    root.mainloop()