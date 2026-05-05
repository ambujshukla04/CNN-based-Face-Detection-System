"""
capture_dataset.py
==================
Apna dataset webcam se capture karo!

Usage:
  python capture_dataset.py --name "Ambuj" --count 30

Ye script:
  1. Webcam kholta hai
  2. Real-time face detect karta hai
  3. SPACE press karne par photo save karta hai
  4. dataset/Ambuj/ folder me save hota hai

Controls:
  SPACE → Photo capture karo
  Q/ESC → Quit
"""

import cv2
import os
import argparse
import time


def capture_dataset(person_name, target_count=30):
    """
    Webcam se person ki images capture karo.
    
    Tips:
      - Alag alag angles lena → better accuracy
      - Lighting vary karo
      - Glasses ke saath bhi lo (agar typically pehnate ho)
    """
    save_dir = os.path.join("dataset", person_name)
    os.makedirs(save_dir, exist_ok=True)
    
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Webcam nahi khuli!")
        return
    
    count = 0
    print(f"\n[*] Dataset capture for: {person_name}")
    print(f"[*] Target: {target_count} images")
    print("[*] SPACE dabao image capture karne ke liye\n")
    
    while count < target_count:
        ret, frame = cap.read()
        if not ret:
            continue
        
        display = frame.copy()
        
        # Face detect karo (preview ke liye)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        
        for (x, y, w, h) in faces:
            cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Instructions overlay
        cv2.putText(display, f"Captured: {count}/{target_count}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(display, "SPACE = Capture | Q = Quit",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        if len(faces) > 0:
            cv2.putText(display, "Face Detected! ✓",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(display, "Face not found...",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        cv2.imshow(f"Capture Dataset — {person_name}", display)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(' '):  # SPACE
            if len(faces) > 0:
                filename = os.path.join(save_dir, f"{person_name}_{count+1:03d}.jpg")
                cv2.imwrite(filename, frame)
                count += 1
                print(f"  Saved: {filename}")
                time.sleep(0.1)  # Brief pause
            else:
                print("  [!] Face nahi mila, try karo again")
        
        elif key in [ord('q'), 27]:
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[DONE] {count} images saved to: {save_dir}/")
    
    if count >= target_count:
        print("[+] Dataset complete! Ab train_embeddings.py run karo.")
    else:
        print(f"[!] Sirf {count}/{target_count} images capture hue.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Webcam dataset capture")
    parser.add_argument("--name", required=True, help="Person ka naam (e.g. Ambuj)")
    parser.add_argument("--count", type=int, default=30, help="Kitni images chahiye")
    args = parser.parse_args()
    
    capture_dataset(args.name, args.count)
