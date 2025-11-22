import cv2
from deepface import DeepFace
from datetime import datetime
import os
import csv
import time

DATASET_DIR = "dataset"          
CSV_FILE = "attendance.csv"      
LOG_INTERVAL_SECONDS = 10        
FRAME_SKIP = 5                  
MODEL_NAME = "VGG-Face"          
DETECTOR_BACKEND = "opencv"      


def ensure_csv_exists():
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "time"])
        print(f"[INFO] Created {CSV_FILE}")


def extract_name(identity_path):
    identity_path = os.path.normpath(identity_path)
    parts = identity_path.split(os.sep)
    return parts[-2] if len(parts) >= 2 else "Unknown"


def log_to_csv(name, last_seen):
    now = time.time()
    if name in last_seen and now - last_seen[name] < LOG_INTERVAL_SECONDS:
        return

    last_seen[name] = now
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([name, timestamp])

    print(f"[LOGGED] {name} at {timestamp}")


def main():
    if not os.path.isdir(DATASET_DIR):
        print(f"[ERROR] No dataset folder found.")
        return

    ensure_csv_exists()
    last_seen = {}

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not access webcam.")
        return

    print("[INFO] Press 'q' to exit.")

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Webcam error.")
            break

        frame_count += 1
        display_frame = frame.copy()

        if frame_count % FRAME_SKIP == 0:
            try:
                result = DeepFace.find(
                    img_path=frame,
                    db_path=DATASET_DIR,
                    model_name=MODEL_NAME,
                    detector_backend=DETECTOR_BACKEND,
                    enforce_detection=False,
                    distance_metric="cosine"
                )

                if isinstance(result, list):
                    result = result[0]

                if result is not None and not result.empty:
                    identity_path = result.iloc[0]["identity"]
                    name = extract_name(identity_path)
                    log_to_csv(name, last_seen)

                    cv2.putText(display_frame, name, (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1,
                                (0, 255, 0), 2)

            except Exception as e:
                print(f"[DeepFace Error] {e}")

        cv2.imshow("DeepFace Attendance", display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()