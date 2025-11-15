import sys
import time
import csv
import matplotlib.pyplot as plt

from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel
from PyQt5.QtCore import Qt

from video_widget import VideoWidget
from jalur_panel import JalurPanel

from ultralytics import YOLO
import cv2

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sistem Deteksi Perlintasan")
        self.setGeometry(100, 100, 1200, 700)

        # Inisialisasi model YOLOv8
        self.model = YOLO("yolov8n.pt")
        self.frame_id = 0

        # Komponen video
        self.video_widget = VideoWidget()

        # latency
        self.video_widget.set_main_window(self)

        # Label status ROI
        self.label_status_roi = QLabel("📍 Status Lintasan : -")
        self.video_widget.label_status_roi = self.label_status_roi

        # Label latensi
        self.label_latency = QLabel("🕒 Latensi: -")
        self.label_latency.setStyleSheet("font-size: 14px; color: green; font-weight: bold;")

        # Tombol mulai stream
        self.start_button = QPushButton("▶ MULAI STREAM")
        self.start_button.setFixedHeight(50)
        self.start_button.setStyleSheet("""
            font-size: 20px;
            font-weight: bold;
            background-color: #007acc;
            color: white;
            border-radius: 8px;
        """)
        self.start_button.clicked.connect(self.video_widget.start_stream)

        # Panel jalur
        self.jalur1_panel = JalurPanel(1, "config_jalur.json", self.video_widget)
        self.jalur2_panel = JalurPanel(2, "config_jalur.json", self.video_widget)

        # Layout kiri
        left_layout = QVBoxLayout()
        left_layout.setSpacing(10)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.addWidget(self.start_button)
        left_layout.addWidget(self.video_widget)

        # Layout kanan
        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(12)
        right_layout.addWidget(self.label_status_roi)
        right_layout.addWidget(self.label_latency)
        right_layout.addWidget(self.video_widget.label_log)

        panel_layout = QHBoxLayout()
        panel_layout.addWidget(self.jalur1_panel)
        panel_layout.addWidget(self.jalur2_panel)
        right_layout.addLayout(panel_layout)

        # Layout utama
        main_layout = QHBoxLayout()
        main_layout.addLayout(left_layout, stretch=2)
        main_layout.addLayout(right_layout, stretch=1)
        self.setLayout(main_layout)

    def process_frame(self, frame):
        start_time = time.time()

        # Deteksi dan pelacakan langsung dengan YOLOv8
        results = self.model.track(source=frame, persist=True, verbose=False)

        end_time = time.time()
        latency_ms = (end_time - start_time) * 1000

        
        if results and results[0].boxes:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                track_id = box.id if hasattr(box, "id") else None
                label = f"ID {int(track_id)}" if track_id else "Objek"

                # Gambar bounding box dan label
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(frame, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Tampilkan latensi di UI
        self.label_latency.setText(f"🕒 Latensi: {latency_ms:.2f} ms")

        # Simpan ke CSV
        with open("latency_log.csv", "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([self.frame_id, round(latency_ms, 2)])


        self.frame_id += 1

        # (Opsional) Tampilkan jumlah objek terdeteksi
        if results and results[0].boxes:
            num_objects = len(results[0].boxes)
            print(f"📦 Detected objects: {num_objects}")

    def plot_latency_graph(self, csv_path="latency_log.csv"):
        frame_ids = []
        latencies = []

        with open(csv_path, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                frame_ids.append(int(row[0]))
                latencies.append(float(row[1]))

        plt.figure(figsize=(10, 5))
        plt.plot(frame_ids, latencies, color='blue', label='Latency per Frame')
        plt.axhline(y=50, color='red', linestyle='--', label='50 ms Threshold')
        plt.xlabel("Frame ID")
        plt.ylabel("Latency (ms)")
        plt.title("ByteTrack Latency per Frame")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())