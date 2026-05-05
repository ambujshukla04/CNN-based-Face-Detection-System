'''  
__Name__: Ambuj Shukla

__Email id__: Shuklaambuj43@gmail.com 
'''

"""
kaam karna chalo face detection karna hai video me
dekho dekhna hai ki kitne log hai video me aur unka confidence score kya hai
or kya kya karna h dekho 
"""

import cv2
import os
import sys
import urllib.request
import numpy as np
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG h
# ─────────────────────────────────────────────────────────────────────────────
INPUT_VIDEO_PATH  = "test_video.mp4"
OUTPUT_VIDEO_PATH = "output_faces.mp4"

m_c = 0.55       # detections nichche this score are ignored h

b_c     = (0, 255, 0) # hara bounding box h
b_t = 2
l_c   = (0, 255, 0)
l_s   = 0.55
l_t   = 1

# auto-downloaded if missing nhi ho koi nhi
PROTOTXT_PATH = "deploy.prototxt"
WEIGHTS_PATH  = "res10_300x300_ssd_iter_140000.caffemodel"

PROTOTXT_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/"
    "samples/dnn/face_detector/deploy.prototxt"
)
WEIGHTS_URL = (
    "https://raw.githubusercontent.com/opencv/opencv_3rdparty/"
    "dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
)

#ab dekho ye function hai jo check karega ki model files hai ya nahi, agar nahi hai to download kar dega mera kaam 

def download_if_missing(url: str, dest: str) -> None:
    if os.path.exists(dest):
        return
    print(f"  Downloading {os.path.basename(dest)} ...")
    urllib.request.urlretrieve(url, dest)
    kb = os.path.getsize(dest) / 1024
    print(f"  Saved -> {dest}  ({kb:.0f} KB)")


def ensure_model_files() -> None:
    print("\n Checking model files ...")
    download_if_missing(PROTOTXT_URL, PROTOTXT_PATH)
    download_if_missing(WEIGHTS_URL,  WEIGHTS_PATH)
    print("   Model files ready.")


# 1 2 ka 4 karna h iska

def draw_faces(frame: np.ndarray,
               detections: np.ndarray,
               img_h: int,
               img_w: int) -> int:
    """
    Draw bounding boxes or confidence scores onto a single frame (in-place) h.

    The OpenCV DNN face detector returns a blob shaped (1, 1, N, 7) h.
     row: [_, class_id, confidence, x1_norm, y1_norm, x2_norm, y2_norm]
    Coordinates are normalised to [0, 1] h.
    """
    count = 0

    for i in range(detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])

        if confidence < m_c:
            continue

        # Convert normalised coords ko isme absolute pixel coords hona h
        x1 = int(detections[0, 0, i, 3] * img_w)
        y1 = int(detections[0, 0, i, 4] * img_h)
        x2 = int(detections[0, 0, i, 5] * img_w)
        y2 = int(detections[0, 0, i, 6] * img_h)

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w - 1, x2), min(img_h - 1, y2)

        cv2.rectangle(frame, (x1, y1), (x2, y2), b_c, b_t)

        label   = f"Face {confidence:.2f}"
        label_y = max(y1 - 8, 14)
        cv2.putText(frame, label, (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, l_s,
                    l_c, l_t, cv2.LINE_AA)
        count += 1

    return count


def add_hud(frame: np.ndarray, frame_idx: int, face_count: int) -> None:
    text = f"Frame {frame_idx}  |  Faces: {face_count}"
    cv2.putText(frame, text, (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 2, cv2.LINE_AA)


#Main video processing loop jo har frame me face detect karega aur output video me save karega ab aage dekho


def process_video(input_path: str, output_path: str) -> None:
    """
    Detect faces in every frame of input_path and save annotated dekho
    video to output_path h .
    """

    if not os.path.exists(input_path):
        print(f"\n[ERROR] Video not found: {input_path}")
        print("        Place test_video.mp4 in the same folder as this script.")
        sys.exit(1)

    net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, WEIGHTS_PATH)
    print("   DNN model loaded.\n")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {input_path}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS)
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Input   : {input_path}")
    print(f"Size    : {width} x {height} px")
    print(f"FPS     : {fps:.1f}")
    print(f"Frames  : {total_frames}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frames_with_faces = 0
    total_faces_seen  = 0

    print("\nRunning face detection ...\n")

    for frame_idx in tqdm(range(total_frames), unit="frame", ncols=80):

        ret, frame = cap.read()
        if not ret:
            break

        # resize to 300x300 h subtract mean pixel values
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0),
            swapRB=False,
            crop=False
        )

        net.setInput(blob)
        detections = net.forward()     

        n_faces = draw_faces(frame, detections, height, width)

        if n_faces > 0:
            frames_with_faces += 1
            total_faces_seen  += n_faces

        add_hud(frame, frame_idx, n_faces)
        writer.write(frame)

    cap.release()
    writer.release()

    avg = total_faces_seen / total_frames if total_frames > 0 else 0

    print(f"\nDone!")
    print(f"Output saved   : {output_path}")
    print(f"Total frames   : {total_frames}")
    print(f"Frames w/ face : {frames_with_faces}")
    print(f"Avg faces/fr   : {avg:.3f}")

if __name__ == "__main__":
    ensure_model_files()
    process_video(INPUT_VIDEO_PATH, OUTPUT_VIDEO_PATH)
