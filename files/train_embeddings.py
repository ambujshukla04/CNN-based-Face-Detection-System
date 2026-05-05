"""
train_embeddings.py
===================
Ye script dataset folder se images padhta hai,
FaceNet se embeddings generate karta hai,
aur embeddings.pkl me save karta hai.

DATASET STRUCTURE expected:
    dataset/
    ├── Ambuj/
    │   ├── img1.jpg
    │   ├── img2.jpg
    │   └── ...  (20-50 images)
    ├── Person2/
    │   └── ...
    └── Person3/
        └── ...

RUN: python train_embeddings.py
"""

import os
import pickle
import numpy as np
import cv2
from keras.models import load_model

from utils import detect_faces, crop_face, get_embedding, load_detector


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

DATASET_DIR   = "dataset"
EMBEDDINGS_DIR = "embeddings"
EMBEDDINGS_FILE = os.path.join(EMBEDDINGS_DIR, "embeddings.pkl")
MODEL_PATH    = "model/facenet_keras.h5"


def load_facenet():
    """
    FaceNet model load karo.
    Download link: https://drive.google.com/uc?id=1PZ_6Zsy1Vb0s0JmjEmVd8FS99zoMCiN1
    File: facenet_keras.h5
    """
    print("[*] FaceNet model load ho raha hai...")
    model = load_model(MODEL_PATH)
    print("[+] FaceNet model ready!")
    return model


def process_dataset(model, detector):
    """
    Saare persons ke liye embeddings generate karo.
    
    Returns:
        database: { person_name: mean_embedding_array }
        
    WHY MEAN EMBEDDING?
        Ek person ki multiple images se multiple embeddings aate hain.
        Unka average lena zyada robust hota hai than single image.
    """
    database = {}
    os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
    
    persons = [d for d in os.listdir(DATASET_DIR) 
               if os.path.isdir(os.path.join(DATASET_DIR, d))]
    
    print(f"\n[*] {len(persons)} persons mila dataset me\n")
    
    for person_name in persons:
        person_dir = os.path.join(DATASET_DIR, person_name)
        image_files = [f for f in os.listdir(person_dir)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        print(f"  Processing: {person_name} ({len(image_files)} images)")
        
        person_embeddings = []
        
        for img_file in image_files:
            img_path = os.path.join(person_dir, img_file)
            frame = cv2.imread(img_path)
            
            if frame is None:
                print(f"    [!] Skip: {img_file} (load nahi hua)")
                continue
            
            # Face detect karo
            faces = detect_faces(frame, detector)
            
            if len(faces) == 0:
                print(f"    [!] Skip: {img_file} (face nahi mila)")
                continue
            
            # Pehla face lo (assume: ek hi face per image)
            x, y, w, h = faces[0]
            face_crop = crop_face(frame, x, y, w, h)
            
            # Embedding generate karo
            embedding = get_embedding(model, face_crop)
            person_embeddings.append(embedding)
        
        if len(person_embeddings) == 0:
            print(f"  [!] {person_name}: koi valid embedding nahi mili, skip.")
            continue
        
        # Mean embedding (all images ka average)
        mean_embedding = np.mean(person_embeddings, axis=0)
        database[person_name] = mean_embedding
        
        print(f"  [+] {person_name}: {len(person_embeddings)} embeddings → mean stored")
    
    return database


def save_embeddings(database):
    """Pickle file me save karo"""
    with open(EMBEDDINGS_FILE, 'wb') as f:
        pickle.dump(database, f)
    print(f"\n[+] Embeddings saved: {EMBEDDINGS_FILE}")
    print(f"    Total persons: {len(database)}")
    print(f"    Persons: {list(database.keys())}")


def load_embeddings():
    """Saved embeddings load karo"""
    with open(EMBEDDINGS_FILE, 'rb') as f:
        database = pickle.load(f)
    return database


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  Face Embedding Training Script")
    print("=" * 50)
    
    # Step 1: Model load
    model = load_facenet()
    
    # Step 2: Detector load
    detector = load_detector()
    
    # Step 3: Process dataset
    database = process_dataset(model, detector)
    
    if len(database) == 0:
        print("\n[ERROR] Koi bhi embedding generate nahi hui!")
        print("  Check karo ki dataset/ folder sahi structure me hai.")
    else:
        # Step 4: Save
        save_embeddings(database)
        print("\n[DONE] Ab recognize.py run karo!")
