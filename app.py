from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
from ultralytics import YOLO
import cvzone
from paddleocr import PaddleOCR
import os
from datetime import datetime
import pandas as pd
import threading
import time

app = Flask(__name__)

# Initialize PaddleOCR
ocr = PaddleOCR()

# Load YOLOv8 model
model = YOLO("models/best.pt")
names = model.names

# Define polygon area (both sides of road - extended)
area = [(1, 120), (62, 500), (1020, 500), (800, 120)]

# Create folders based on date
current_date = datetime.now().strftime('%Y-%m-%d')
numberplate_dir = os.path.join(current_date, "numberplates")
proof_dir = os.path.join(current_date, "nohelmetproofs")
os.makedirs(numberplate_dir, exist_ok=True)
os.makedirs(proof_dir, exist_ok=True)

# Excel path setup
excel_file_path = os.path.join(current_date, f"{current_date}.xlsx")
if not os.path.exists(excel_file_path):
    df = pd.DataFrame(columns=["Number Plate", "Date", "Time"])
    df.to_excel(excel_file_path, index=False)

# Processed track IDs
processed_track_ids = set()

# Video feed
cap = cv2.VideoCapture('final.mp4')

def perform_ocr(image_array):
    results = ocr.ocr(image_array, rec=True)
    detected_text = []
    if results[0] is not None:
        for result in results[0]:
            text = result[1][0]
            detected_text.append(text)
    return ''.join(detected_text)

def save_violation(text, plate_crop, proof_crop, plate_path, proof_path):
    cv2.imwrite(plate_path, plate_crop)
    cv2.imwrite(proof_path, proof_crop)

    df_new = pd.DataFrame([[text, current_date, datetime.now().strftime('%H-%M-%S')]],
                          columns=["Number Plate", "Date", "Time"])
    try:
        df_existing = pd.read_excel(excel_file_path)
    except:
        df_existing = pd.DataFrame(columns=["Number Plate", "Date", "Time"])

    df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    df_combined.to_excel(excel_file_path, index=False)

    # Slight delay to ensure file write completes
    time.sleep(0.1)

def gen_frames():
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (1020, 500))
        results = model.track(frame, persist=True)

        no_helmet_detected = False
        no_helmet_box = None
        numberplate_box = None
        numberplate_track_id = None

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.int().cpu().tolist()
            class_ids = results[0].boxes.cls.int().cpu().tolist()
            track_ids = results[0].boxes.id.int().cpu().tolist()

            for box, class_id, track_id in zip(boxes, class_ids, track_ids):
                c = names[class_id]
                x1, y1, x2, y2 = box
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                if cv2.pointPolygonTest(np.array(area, np.int32), (cx, cy), False) >= 0:
                    if c == 'no-helmet':
                        no_helmet_detected = True
                        no_helmet_box = box
                        no_helmet_track_id = track_id
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cvzone.putTextRect(frame, "No Helmet", (x1, y1 - 10), scale=1, thickness=1, colorR=(0, 0, 255))
                    elif c == 'helmet':
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cvzone.putTextRect(frame, "Helmet", (x1, y1 - 10), scale=1, thickness=1, colorR=(0, 255, 0))
                    elif c == 'numberplate':
                        numberplate_box = box
                        numberplate_track_id = track_id

            if no_helmet_detected and numberplate_box and no_helmet_box and numberplate_track_id not in processed_track_ids:
                x1, y1, x2, y2 = numberplate_box
                plate_crop = frame[y1:y2, x1:x2]
                plate_crop = cv2.resize(plate_crop, (120, 85))

                nx1, ny1, nx2, ny2 = no_helmet_box
                proof_crop = frame[ny1:ny2, nx1:nx2]
                proof_crop = cv2.resize(proof_crop, (200, 200))

                text = perform_ocr(plate_crop)
                current_time = datetime.now().strftime('%H-%M-%S-%f')[:12]
                plate_path = os.path.join(numberplate_dir, f"{text}_{current_time}.jpg")
                proof_path = os.path.join(proof_dir, f"{text}_proof_{current_time}.jpg")

                threading.Thread(target=save_violation, args=(text, plate_crop, proof_crop, plate_path, proof_path)).start()
                processed_track_ids.add(numberplate_track_id)

        cv2.polylines(frame, [np.array(area, np.int32)], True, (255, 0, 255), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_violations', methods=["GET"])
def get_violations():
    try:
        df = pd.read_excel(excel_file_path)
        df.fillna('', inplace=True)  # Prevent NaN issues
        print(f"Returning {len(df)} records")  # Debug info
        return jsonify(df.to_dict(orient='records'))
    except Exception as e:
        print(f"Error reading Excel file: {e}")
        return jsonify([])

if __name__ == '__main__':
    app.run(debug=True)
