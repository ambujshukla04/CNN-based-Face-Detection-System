"""
recognize.py
============
Real-time webcam face recognition system.

Features:
  - Live face detection + recognition
  - FPS counter
  - Unknown face detection
  - CSV attendance marking (bonus feature!)
  - Press 'Q' or ESC to quit

RUN: python recognize.py
"""

import cv2
import pickle
import time
import csv
import os
from datetime import datetime
from keras.models import load_model

from utils import (
    load_detector,
    detect_faces,
    crop_face,
    get_embedding,
    recognize_face,
    draw_result,
    draw_fps
)
from train_embeddings import load_embeddings


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

MODEL_PATH      = "model/facenet_keras.h5"
EMBEDDINGS_FILE = "embeddings/embeddings.pkl"
THRESHOLD       = 0.6          # Distance threshold
ATTENDANCE_FILE = "attendance.csv"
SKIP_FRAMES     = 2            # Har 2nd frame pe detect karo (speed ke liye)


# ─────────────────────────────────────────────
# ATTENDANCE SYSTEM
# ─────────────────────────────────────────────

class AttendanceLogger:
    """
    Ek person ko ek hi baar attendance mark karta hai per session.
    CSV me naam + timestamp store karta hai.
    """
    def __init__(self, filename):
        self.filename = filename
        self.marked = set()  # Already marked persons (avoid duplicates)
        
        # CSV header create karo agar file nahi hai
        if not os.path.exists(filename):
            with open(filename, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Name', 'Date', 'Time'])
    
    def mark(self, name):
        """Mark attendance for a person (only once per session)"""
        if name == "Unknown" or name in self.marked:
            return
        
        now = datetime.now()
        with open(self.filename, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                name,
                now.strftime("%Y-%m-%d"),
                now.strftime("%H:%M:%S")
            ])
        
        self.marked.add(name)
        print(f"[ATTENDANCE] {name} marked at {now.strftime('%H:%M:%S')}")


# ─────────────────────────────────────────────
# FPS CALCULATOR
# ─────────────────────────────────────────────

class FPSCounter:
    def __init__(self, avg_over=30):
        self.times = []
        self.avg_over = avg_over
    
    def tick(self):
        self.times.append(time.time())
        if len(self.times) > self.avg_over:
            self.times.pop(0)
    
    def get_fps(self):
        if len(self.times) < 2:
            return 0.0
        elapsed = self.times[-1] - self.times[0]
        return (len(self.times) - 1) / elapsed if elapsed > 0 else 0.0


# ─────────────────────────────────────────────
# MAIN RECOGNITION LOOP
# ─────────────────────────────────────────────

def run_recognition():
    print("=" * 50)
    print("  Real-Time Face Recognition System")
    print("=" * 50)
    
    # ── Load FaceNet model ──
    print("[*] FaceNet model load ho raha hai...")
    model = load_model(MODEL_PATH)
    print("[+] Model ready!")
    
    # ── Load stored embeddings ──
    print("[*] Embeddings load ho rahi hain...")
    database = load_embeddings()
    print(f"[+] {len(database)} persons loaded: {list(database.keys())}")
    
    # ── Load face detector ──
    detector = load_detector()
    
    # ── Attendance logger ──
    attendance = AttendanceLogger(ATTENDANCE_FILE)
    
    # ── FPS counter ──
    fps_counter = FPSCounter()
    
    # ── Open webcam ──
    print("\n[*] Webcam open ho rahi hai...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("[ERROR] Webcam open nahi hui! Check karo.")
        return
    
    # Resolution set karo
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("[+] Webcam ready! Press Q/ESC to quit.\n")
    
    frame_count = 0
    last_results = []   # Cache last detection results
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] Frame nahi mila, retry...")
            continue
        
        frame_count += 1
        fps_counter.tick()
        
        # ────────────────────────────────────────
        # STEP 1: Face Detection (har SKIP_FRAMES pe)
        # ────────────────────────────────────────
        if frame_count % SKIP_FRAMES == 0:
            faces = detect_faces(frame, detector)
            last_results = []
            
            for (x, y, w, h) in faces:
                # STEP 2: Crop face
                face_crop = crop_face(frame, x, y, w, h)
                
                # STEP 3: Get embedding
                try:
                    embedding = get_embedding(model, face_crop)
                except Exception as e:
                    print(f"[!] Embedding error: {e}")
                    continue
                
                # STEP 4: Recognize
                name, distance = recognize_face(embedding, database, THRESHOLD)
                
                # STEP 5: Mark attendance
                attendance.mark(name)
                
                last_results.append((x, y, w, h, name, distance))
        
        # ────────────────────────────────────────
        # STEP 6: Draw results on frame
        # ────────────────────────────────────────
        for (x, y, w, h, name, distance) in last_results:
            frame = draw_result(frame, x, y, w, h, name, distance)
        
        # FPS display
        fps = fps_counter.get_fps()
        frame = draw_fps(frame, fps)
        
        # People count
        cv2.putText(
            frame,
            f"Faces: {len(last_results)}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (255, 255, 0), 2
        )
        
        # ── Show frame ──
        cv2.imshow("Face Recognition System — Press Q to Quit", frame)
        
        # ── Exit check ──
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:   # Q or ESC
            print("\n[*] Quitting...")
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[DONE] Attendance saved to: {ATTENDANCE_FILE}")
    print(f"[DONE] Marked persons: {list(attendance.marked)}")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    run_recognition()
