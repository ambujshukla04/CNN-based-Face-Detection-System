"""
utils.py — Core utility functions
Face detection, preprocessing, embedding generation
"""

import cv2
import numpy as np
from numpy.linalg import norm


# ─────────────────────────────────────────────
# FACE DETECTION (Haar Cascade)
# ─────────────────────────────────────────────

def load_detector():
    """
    Load OpenCV Haar Cascade face detector.
    Returns the CascadeClassifier object.
    """
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    return detector


def detect_faces(frame, detector, scale_factor=1.1, min_neighbors=5):
    """
    Detect all faces in a frame.
    
    Args:
        frame       : BGR image (numpy array)
        detector    : OpenCV CascadeClassifier
        scale_factor: How much image size is reduced at each scale
        min_neighbors: Higher = less false positives
    
    Returns:
        List of (x, y, w, h) tuples for each detected face
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=(60, 60)        # Ignore very small detections
    )
    return faces if len(faces) > 0 else []


def crop_face(frame, x, y, w, h, padding=10):
    """
    Crop a single face from the frame with some padding.
    Padding thoda extra area leta hai for better accuracy.
    """
    h_img, w_img = frame.shape[:2]
    
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(w_img, x + w + padding)
    y2 = min(h_img, y + h + padding)
    
    return frame[y1:y2, x1:x2]


# ─────────────────────────────────────────────
# PREPROCESSING (FaceNet ke liye)
# ─────────────────────────────────────────────

def preprocess_face(face_img, target_size=(160, 160)):
    """
    FaceNet expects 160x160 RGB images, normalized 0-1.
    
    Pipeline:
      BGR → RGB → Resize → Float32 → /255 → add batch dim
    
    Returns:
        numpy array of shape (1, 160, 160, 3)
    """
    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, target_size)
    face_float = face_resized.astype('float32') / 255.0
    face_expanded = np.expand_dims(face_float, axis=0)   # (1, 160, 160, 3)
    return face_expanded


# ─────────────────────────────────────────────
# EMBEDDING GENERATION
# ─────────────────────────────────────────────

def get_embedding(model, face_img):
    """
    Pass a face through FaceNet → get 128-d embedding vector.
    
    Args:
        model    : Loaded Keras FaceNet model
        face_img : Raw BGR face crop (numpy array)
    
    Returns:
        1D numpy array of shape (128,)
    """
    preprocessed = preprocess_face(face_img)
    embedding = model.predict(preprocessed, verbose=0)[0]
    return embedding


# ─────────────────────────────────────────────
# RECOGNITION LOGIC
# ─────────────────────────────────────────────

def euclidean_distance(vec1, vec2):
    """
    d = sqrt( sum( (x_i - y_i)^2 ) )
    
    Yahi formula hai jo same person ke liye low value
    aur different person ke liye high value deta hai.
    """
    return norm(vec1 - vec2)


def recognize_face(face_embedding, database, threshold=0.6):
    """
    Compare face embedding against all stored embeddings.
    
    Args:
        face_embedding : 128-d vector of unknown face
        database       : dict { name: embedding_array }
        threshold      : Distance threshold (0.6 recommended for FaceNet)
    
    Returns:
        (name, distance) — name = "Unknown" if no match found
    
    HOW IT WORKS:
        - Loop through every stored person
        - Calculate Euclidean distance
        - Pick the minimum distance
        - If min_dist < threshold → that person
        - Else → "Unknown"
    """
    min_dist = float("inf")
    identity = "Unknown"
    
    for name, db_embedding in database.items():
        dist = euclidean_distance(face_embedding, db_embedding)
        if dist < min_dist:
            min_dist = dist
            identity = name
    
    # Threshold check — agar koi bhi match nahi hua
    if min_dist > threshold:
        return "Unknown", min_dist
    
    return identity, min_dist


# ─────────────────────────────────────────────
# DRAWING UTILITIES
# ─────────────────────────────────────────────

def draw_result(frame, x, y, w, h, name, distance):
    """
    Draw bounding box + label on frame.
    
    Colors:
        Green  → Known person
        Red    → Unknown
    """
    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
    
    # Bounding box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    
    # Label background
    label = f"{name} ({distance:.2f})"
    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(
        frame,
        (x, y - label_size[1] - 10),
        (x + label_size[0] + 5, y),
        color, -1
    )
    
    # Text
    cv2.putText(
        frame, label,
        (x + 2, y - 5),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
        (255, 255, 255), 1
    )
    
    return frame


def draw_fps(frame, fps):
    """FPS counter top-left corner pe"""
    cv2.putText(
        frame, f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
        (0, 255, 255), 2
    )
    return frame
