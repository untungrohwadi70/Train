import cv2
import socket
import struct
import time
import threading
from queue import Queue, Empty
import numpy as np
import supervision as sv
from ultralytics import YOLO
import psutil
import json
import logging
from stats_logger import StatsLogger
stats = StatsLogger()

from logger import log_frame_metrics, log_detection_quality, export_evaluation

import logging

from detector import process_frame
from alert import check_alert, check_roi_adaptiveness
from logger import log_frame_metrics, export_evaluation
from utils import prepare_frame_data_with_metadata, get_gpu_load

from ground_truth_data import ground_truth_data

import csv
from pathlib import Path

# Optional GPU monitoring
try:
    import pynvml
except ImportError:
    pynvml = None

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

# Setup logging
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
formatter = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)


# Inisialisasi file log evaluasi
# 2025-10-31
log_path = Path("logs/frame_evaluation.csv")
if not log_path.exists():
    with open(log_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Frame", "Detections", "GroundTruth", "TP", "FP", "FN"])


#ground_truth_data = {
#    0: [{"class": "train", "bbox": [120, 380, 300, 600]}],
#    1: [{"class": "person", "bbox": [130, 390, 310, 610]}],
#    2: [{"class": "car", "bbox": [140, 400, 280, 620]}],
#    3: [{"class": "truck", "bbox": [150, 410, 290, 630]}],
#    4: [{"class": "train", "bbox": [160, 420, 300, 640]}],
#    5: [{"class": "person", "bbox": [170, 430, 310, 650]}],
#    6: [{"class": "car", "bbox": [180, 440, 320, 660]}],
#    7: [{"class": "truck", "bbox": [190, 450, 300, 670]}],
#    8: [{"class": "train", "bbox": [200, 460, 310, 660]}],
#    9: [{"class": "person", "bbox": [210, 470, 320, 650]}],
#}

# GPU load fallback
def get_gpu_load():
    if pynvml:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            gpu_util = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
            pynvml.nvmlShutdown()
            return gpu_util
        except Exception as e:
            logger.error("⚠️ Gagal mendapatkan GPU load: %s", e)
            return psutil.cpu_percent()
    return psutil.cpu_percent()

# ROI checker
def is_inside_roi(box, roi):
    x1, y1, x2, y2 = box
    rx1, ry1, rx2, ry2 = roi
    return x1 >= rx1 and y1 >= ry1 and x2 <= rx2 and y2 <= ry2

def touches_roi(box, roi):
    x1, y1, x2, y2 = box
    rx1, ry1, rx2, ry2 = roi
    return not (x2 < rx1 or x1 > rx2 or y2 < ry1 or y1 > ry2)

# Deteksi dan filter ROI
def detect_objects(model, detection_queue, processed_queue, stop_event):
    roi_box = [100, 360, 320, 670]  # Sesuaikan dengan resolusi video

    while not stop_event.is_set():
        try:
            frame_idx, frame = detection_queue.get(timeout=1.0)
            start_time = time.time()

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.15,
                classes=[0, 2, 3, 5, 7],
                verbose=False
            )[0]

            detections = sv.Detections.from_ultralytics(results)

            # Filter ROI
            roi_xyxy, roi_conf, roi_cls, roi_trk = [], [], [], []
            for i in range(len(detections)):
                box = detections.xyxy[i].tolist()
                if is_inside_roi(box, roi_box):
                    roi_xyxy.append(box)
                    roi_conf.append(float(detections.confidence[i]))
                    roi_cls.append(int(detections.class_id[i]))
                    tid = detections.tracker_id[i]
                    
                    if isinstance(tid, np.ndarray):
                        roi_trk.append(int(tid[0]) if tid.size > 0 else -1)
                    elif tid is not None:
                        roi_trk.append(int(tid))
                    else:
                        roi_trk.append(-1)

                    #roi_trk.append(int(detections.tracker_id[i]) if detections.tracker_id[i] is not None else -1)

            roi_detections = sv.Detections(
                xyxy=np.array(roi_xyxy).reshape(-1, 4),
                confidence=np.array(roi_conf),
                class_id=np.array(roi_cls),
                tracker_id=np.array(roi_trk)
            )

            logger.info("📦 ROI Deteksi: %d objek", len(roi_xyxy))

            # Gambar ROI box warna merah
            cv2.rectangle(frame, (roi_box[0], roi_box[1]), (roi_box[2], roi_box[3]), (0, 0, 255), 2)

            # Gambar objek dalam frame
            for i in range(len(detections)):
                box = detections.xyxy[i].astype(int)
                x1, y1, x2, y2 = box
                color = (0, 255, 0)  # default hijau

                if touches_roi(box.tolist(), roi_box):
                    color = (0, 255, 255)  # kuning terang
                    logger.info("📦 Object touch the ROI")

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

            # Pastikan tracker_id valid
            #if detections.tracker_id is None or not isinstance(detections.tracker_id, np.ndarray):
            #    detections.tracker_id = np.array([-1] * len(detections))

            if not hasattr(detections, "tracker_id") or detections.tracker_id is None:
                detections.tracker_id = np.array([-1] * len(detections))
            elif not isinstance(detections.tracker_id, np.ndarray):
                try:
                    detections.tracker_id = np.array(detections.tracker_id)
                except Exception:
                    detections.tracker_id = np.array([-1] * len(detections))


            detection_time = (time.time() - start_time) * 1000
            logger.info("🔎 Frame %d | Objek: %d | Waktu: %.2fms", frame_idx, len(detections), detection_time)

            # ⬇️ Tambahan statistik latensi dan jumlah objek
            stats.update(
                [{'class': int(cls)} for cls in detections.class_id],
                detection_time
            )

            processed_queue.put((frame_idx, frame, detections, roi_detections, roi_box, detection_time))
            detection_queue.task_done()

        except Empty:
            continue
        except Exception as e:
            logger.error("❌ Error di detect_objects: %s", str(e))
            empty = sv.Detections(
                xyxy=np.empty((0, 4)),
                confidence=np.array([]),
                class_id=np.array([]),
                tracker_id=np.array([])
            )
            processed_queue.put((frame_idx, frame, empty, empty, roi_box, (time.time() - start_time) * 1000))
            detection_queue.task_done()
            continue

# Streaming video ke queue
def video_stream(model, cap, detection_queue, stop_event, show_preview=False):
    frame_idx = 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_time = 1.0 / fps
    while not stop_event.is_set():
        try:
            start_frame_time = time.time()
            ret, frame = cap.read()
            if not ret:
                logger.error("❌ Gagal membaca frame dari video")
                break
            if detection_queue.qsize() < detection_queue.maxsize:
                detection_queue.put((frame_idx, frame))
            if show_preview and frame_idx % 5 == 0:
                cv2.imshow("Server Preview", frame)
                cv2.waitKey(1)
            frame_idx += 1
            elapsed_time = time.time() - start_frame_time
            if elapsed_time < frame_time:
                time.sleep(frame_time - elapsed_time)
        except Exception as e:
            logger.error("❌ Error di video_stream: %s", str(e))
            break
    cap.release()
    if show_preview:
        cv2.destroyAllWindows()

# Kemasan metadata
def prepare_frame_data_with_metadata(frame, detections, roi_detections, roi_box):
    result = {
        "detections": {
            "xyxy": [],
            "confidence": [],
            "class_id": [],
            "tracker_id": [],
            "touches_roi": []
        },
        "roi_detections": {
            "xyxy": [],
            "confidence": [],
            "class_id": [],
            "tracker_id": []
        },
        "roi_box": roi_box,
        "source_size": [frame.shape[1], frame.shape[0]],  # width, height
        "target_size": [frame.shape[1], frame.shape[0]]   # width, height
    }

    # Semua deteksi
    for i in range(len(detections)):
        box = detections.xyxy[i].tolist()
        result["detections"]["xyxy"].append(box)
        result["detections"]["confidence"].append(float(detections.confidence[i]))
        result["detections"]["class_id"].append(int(detections.class_id[i]))

        #result["detections"]["tracker_id"].append(int(detections.tracker_id[i]) if detections.tracker_id[i] is not None else -1)
        tid = detections.tracker_id[i]
        if isinstance(tid, np.ndarray):
            result["detections"]["tracker_id"].append(int(tid[0]) if tid.size > 0 else -1)
        elif tid is not None:
            result["detections"]["tracker_id"].append(int(tid))
        else:
            result["detections"]["tracker_id"].append(-1)

        result["detections"]["touches_roi"].append(touches_roi(box, roi_box))

    # Deteksi dalam ROI
    for i in range(len(roi_detections)):
        result["roi_detections"]["xyxy"].append(roi_detections.xyxy[i].tolist())
        result["roi_detections"]["confidence"].append(float(roi_detections.confidence[i]))
        result["roi_detections"]["class_id"].append(int(roi_detections.class_id[i]))
        result["roi_detections"]["tracker_id"].append(int(roi_detections.tracker_id[i]))

    return result




# Main server loop
def main(video_source=r"C:\Data\Project\Train\videojpl.mp4", show_preview=False):
    model = YOLO("yolov8x.pt")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info("🔍 YOLOv8 device: %s", device)

    dummy_frame = np.zeros((640, 480, 3), dtype=np.uint8)
    model(dummy_frame, device=device)
    logger.info("✅ GPU warmup selesai")

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        logger.error("❌ Gagal membuka %s", video_source)
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    logger.info("🎥 FPS: %.2f | Resolution: %dx%d", fps, width, height)

    detection_queue = Queue(maxsize=10)
    processed_queue = Queue(maxsize=10)
    stop_event = threading.Event()

    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind(("0.0.0.0", 9999))
    server_socket.listen(1)
    server_socket.settimeout(10.0)
    logger.info("🚀 Server berjalan di 0.0.0.0:9999")

    threading.Thread(target=video_stream, args=(model, cap, detection_queue, stop_event, show_preview), daemon=True).start()
    threading.Thread(target=detect_objects, args=(model, detection_queue, processed_queue, stop_event), daemon=True).start()

    try:
        while True:
            try:
                conn, addr = server_socket.accept()
                conn.settimeout(10.0)
                logger.info("🔗 Client terhubung: %s", addr)
                frame_idx = 0

                while True:
                    try:
                        item = processed_queue.get(timeout=1.0)
                        if not isinstance(item, tuple) or len(item) != 6:
                            logger.error("❌ Item queue tidak valid: %s", item)
                            processed_queue.task_done()
                            continue

                        q_frame_idx, frame, detections, roi_detections, roi_box, detection_time = item
                        
                        # Ambil ground truth untuk frame ini
                        gt = ground_truth_data.get(q_frame_idx, [])

                        save_detections_as_ground_truth(q_frame_idx, detections)


                        if len(gt) == 0:
                            logger.info("🚫 Lewatkan evaluasi untuk frame %d (tidak ada ground truth)", q_frame_idx)

                            # tambah log
                            with open("logs/frame_evaluation.csv", mode='a', newline='') as file:
                                writer = csv.writer(file)
                                writer.writerow([q_frame_idx, len(detections), 0, 0, 0, 0])

                        else:
                            # Format deteksi agar cocok dengan evaluator
                            formatted_detections = [{"bbox": box.tolist()} for box in detections.xyxy]
                            # Evaluasi otomatis
                            tp, fp, fn = evaluate_detection(formatted_detections, gt)
                            # Log hasil evaluasi
                            log_detection_quality(tp, fp, fn, id_switches=0)  # ganti 0 jika kamu pakai tracker
                            logger.info("🧪 Frame %d | Deteksi: %d | Ground Truth: %d", q_frame_idx, len(formatted_detections), len(gt))
                            logger.info("🎯 TP: %d | FP: %d | FN: %d", tp, fp, fn)

                            with open("logs/frame_evaluation.csv", mode='a', newline='') as file:
                                writer = csv.writer(file)
                                writer.writerow([q_frame_idx, len(formatted_detections), len(gt), tp, fp, fn])



                        # detection_time sudah berupa durasi proses (dalam detik), kita ubah ke ms
                        latency = detection_time * 1000

                        alert_status = check_alert(roi_detections)
                        roi_adaptive = check_roi_adaptiveness(roi_detections)

                        log_frame_metrics(latency, roi_detections, alert_status, roi_adaptive)


                        if not isinstance(frame, np.ndarray):
                            logger.error("❌ Frame tidak valid di queue")
                            processed_queue.task_done()
                            continue

                        original = frame.copy()
                        data = prepare_frame_data_with_metadata(frame, detections, roi_detections, roi_box)

                        

                        try:
                            success, jpeg_bytes = cv2.imencode('.jpg', frame)
                            if not success:
                                logger.error("❌ Gagal encode JPEG")
                                continue

                            jpeg_data = jpeg_bytes.tobytes()
                            jpeg_length = struct.pack(">L", len(jpeg_data))

                            data_serialized = json.dumps(data).encode("utf-8")
                            data_length = struct.pack(">L", len(data_serialized))

                        except Exception as e:
                            logger.error("❌ Gagal serialisasi JSON: %s", str(e))
                            continue

                        try:
                            conn.sendall(jpeg_length + jpeg_data + data_length + data_serialized)
                            logger.info("✅ Frame %d dikirim | JPEG: %d bytes | JSON: %d bytes | Objek: %d",
                                        frame_idx, len(jpeg_data), len(data_serialized), len(data["detections"]["xyxy"]))
                        except socket.timeout:
                            logger.error("❌ Timeout mengirim ke %s", addr)
                            break
                        except Exception as e:
                            logger.error("❌ Error kirim data: %s", str(e))
                            break

                        if frame_idx % 30 == 0:
                            logger.info("📊 Frame %d | FPS: %.2f | Deteksi: %.2fms | GPU Load: %d%% | Queue: %d",
                                        frame_idx, fps, detection_time, get_gpu_load(), processed_queue.qsize())

                        frame_idx += 1
                        processed_queue.task_done()

                    except socket.timeout:
                        logger.error("❌ Timeout komunikasi dengan %s", addr)
                        break
                    except Exception as e:
                        logger.error("❌ Error di main loop: %s", str(e))
                        break

                conn.close()
                logger.info("🔌 Client %s terputus", addr)

            except socket.timeout:
                logger.info("⏳ Menunggu koneksi client...")
                continue
            except Exception as e:
                logger.error("❌ Error server: %s", str(e))
                time.sleep(5)

    except KeyboardInterrupt:
        logger.info("🛑 Server dihentikan")
    finally:
        stop_event.set()
        cap.release()
        server_socket.close()
        if show_preview:
            cv2.destroyAllWindows()

    export_evaluation()
    logger.info("📁 Evaluasi sistem disimpan ke logs/evaluation_summary.csv")

    logger.info("🧪 Frame %d | Deteksi: %d | Ground Truth: %d", q_frame_idx, len(formatted_detections), len(gt))
    logger.info("🎯 TP: %d | FP: %d | FN: %d", tp, fp, fn)


def visualize_latency(latency_list):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 5))
    plt.hist(latency_list, bins=30, color='skyblue', edgecolor='black')
    plt.title('Latency Distribution per Frame')
    plt.xlabel('Latency (ms)')
    plt.ylabel('Frame Count')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('latency_histogram.png')
    plt.show()

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea) if (boxAArea + boxBArea - interArea) > 0 else 0
    return iou

def evaluate_detection(detections, ground_truth, iou_threshold=0.5):
    matched_gt = set()
    tp = 0
    fp = 0

    for det in detections:
        det_box = det["bbox"]
        best_iou = 0
        best_gt_idx = -1

        for idx, gt in enumerate(ground_truth):
            if idx in matched_gt:
                continue
            iou = compute_iou(det_box, gt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = idx

        if best_iou >= iou_threshold:
            tp += 1
            matched_gt.add(best_gt_idx)
        else:
            fp += 1

    fn = len(ground_truth) - len(matched_gt)
    return tp, fp, fn

# Simpan hasil deteksi sebagai ground truth awal
def save_detections_as_ground_truth(frame_idx, detections, output_path="generated_ground_truth.py"):
    gt_entry = []
    for i in range(len(detections)):
        box = detections.xyxy[i].tolist()
        class_name = str(detections.names[int(detections.class_id[i])]) if hasattr(detections, "names") else "object"
        gt_entry.append({
            "class": class_name,
            "bbox": box
        })

    with open(output_path, "a") as f:
        f.write(f"{frame_idx}: {gt_entry},\n")
    print(f"✅ Ground truth untuk frame {frame_idx} disimpan.")


def run_system():
    print("System is running...")


if __name__ == "__main__":
    import torch
    main(video_source=r"C:\Data\Project\Train\videojpl.mp4", show_preview=False)

    