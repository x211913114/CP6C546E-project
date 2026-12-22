import cv2
import torch
import numpy as np
from ultralytics import YOLO
from insightface.app import FaceAnalysis
from deepface import DeepFace
import os
import sys
import time
from collections import deque
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score, confusion_matrix

# =========================
# RESOURCE PATH
# =========================
def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# =========================
# DEVICE AUTO-SELECTION
# =========================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
use_gpu = device.type == "cuda"
print(f"{'✅ GPU' if use_gpu else '⚠️ CPU'} mode active")

# =========================
# CONFIG
# =========================
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REFERENCE_DATASET = os.path.join(SCRIPT_DIR, "reference_faces")
YOLO_MODEL_PATH = os.path.join(SCRIPT_DIR, "yolo12n.pt")

CONF_THRESHOLD = 0.3
DIST_THRESHOLD = 0.5
ROLLING_WINDOW = 5
MARGIN_FACTOR = 0.25  # Shrink bounding box by 25% for tighter crop

MODEL_NAME = "ArcFace"
DETECTOR_BACKEND = "mtcnn"

label_window = deque(maxlen=ROLLING_WINDOW)
last_box = None

# =========================
# LOAD MODELS
# =========================
print("Loading YOLO...")
yolo_model = YOLO(YOLO_MODEL_PATH)
if use_gpu:
    yolo_model.to(device)

print("Loading ArcFace...")
app = FaceAnalysis(name='buffalo_l')
ctx_id = 0 if use_gpu else -1
app.prepare(ctx_id=ctx_id)

# =========================
# EMBEDDING FUNCTION
# =========================
def get_embedding(face_img):
    faces = app.get(face_img)
    if len(faces) == 0:
        return None
    return faces[0].embedding

# =========================
# LOAD REFERENCE EMBEDDINGS
# =========================
print("Generating reference embeddings...")
reference_embeddings = {}
for person in os.listdir(REFERENCE_DATASET):
    person_dir = os.path.join(REFERENCE_DATASET, person)
    if not os.path.isdir(person_dir):
        continue

    embeddings = []
    for img_file in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue

        emb = get_embedding(img)
        if emb is None:
            try:
                emb = DeepFace.represent(
                    img_path=img_path,
                    model_name=MODEL_NAME,
                    detector_backend=DETECTOR_BACKEND,
                    enforce_detection=True
                )[0]["embedding"]
                emb = np.array(emb)
            except:
                continue

        embeddings.append(emb)

    if len(embeddings) == 0:
        raise Exception(f"No embeddings for {person}")
    reference_embeddings[person] = np.mean(embeddings, axis=0)

known_identities = set(reference_embeddings.keys())
print("✅ Known identities:", known_identities)

# =========================
# COSINE DISTANCE
# =========================
def cosine_distance(a, b):
    return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# =========================
# METRICS STORAGE
# =========================
iou_history = []
confidence_scores = []
pred_labels = []
true_labels = []
fps_list = []

# =========================
# WEBCAM
# =========================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise Exception("❌ Webcam error")

prev_time = time.time()
print("🎥 Press 'q' to quit")

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    results = yolo_model.predict(frame, device=0 if use_gpu else "cpu", verbose=False)

    frame_iou = 0
    frame_conf = 0
    frame_label = "Unknown"
    found_face = False

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < CONF_THRESHOLD:
                continue
            found_face = True

            # Original box
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bw, bh = x2 - x1, y2 - y1

            # TIGHTER CROPPING
            x1 += int(bw * MARGIN_FACTOR / 2)
            y1 += int(bh * MARGIN_FACTOR / 2)
            x2 -= int(bw * MARGIN_FACTOR / 2)
            y2 -= int(bh * MARGIN_FACTOR / 2)

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue

            # Embedding
            emb = get_embedding(face)
            if emb is None:
                try:
                    emb = DeepFace.represent(
                        img_path=face,
                        model_name=MODEL_NAME,
                        detector_backend="skip",
                        enforce_detection=False
                    )[0]["embedding"]
                    emb = np.array(emb)
                except:
                    emb = None

            # Match
            best_match = "Unknown"
            best_dist = 1.0
            if emb is not None:
                for person, ref_emb in reference_embeddings.items():
                    dist = cosine_distance(emb, ref_emb)
                    if dist < best_dist:
                        best_dist = dist
                        best_match = person
                if best_dist > DIST_THRESHOLD:
                    best_match = "Unknown"

            label_window.append(best_match)
            frame_label = max(set(label_window), key=label_window.count)
            frame_conf = max(0, 1 - best_dist)

            # IoU
            if last_box is not None:
                xi1 = max(x1, last_box[0])
                yi1 = max(y1, last_box[1])
                xi2 = min(x2, last_box[2])
                yi2 = min(y2, last_box[3])
                inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
                union = (x2-x1)*(y2-y1) + (last_box[2]-last_box[0])*(last_box[3]-last_box[1]) - inter
                frame_iou = inter / union if union != 0 else 0
            last_box = (x1, y1, x2, y2)

            # DRAW NAME + CONFIDENCE
            color = (0, 255, 0) if frame_label != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            cv2.putText(frame, f"{frame_label} ({frame_conf:.2f})", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time
    fps_list.append(fps)

    # STORE METRICS
    if found_face:
        iou_history.append(frame_iou)
        confidence_scores.append(frame_conf)
        pred_labels.append(frame_label)
        true_labels.append(frame_label if frame_label in known_identities else "Unknown")
    else:
        iou_history.append(0)
        confidence_scores.append(0)
        pred_labels.append("Unknown")
        true_labels.append("Unknown")

    cv2.imshow("Face Recognition - Tighter Crop", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# =========================
# METRICS
# =========================
y_true = np.array([
    1 if (pred_labels[i] == true_labels[i] and true_labels[i] != "Unknown") else 0
    for i in range(len(pred_labels))
])
y_scores = np.array(confidence_scores)

if len(y_true) > 0:
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    ap50 = average_precision_score(y_true, y_scores)
    y_pred = (y_scores >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fps_avg = np.mean(fps_list)

    print("\n=== PERFORMANCE ===")
    print(f"mAP@0.5: {ap50:.3f}")
    print(f"TPR: {tpr:.3f}")
    print(f"FPR: {fpr:.3f}")
    print(f"FPS: {fps_avg:.2f}")

# =========================
# PLOTS
# =========================
plt.figure(figsize=(14,10))
plt.subplot(3,1,1)
plt.plot(iou_history)
plt.title("IoU over Frames")
plt.ylim(0,1)

plt.subplot(3,1,2)
plt.plot(recall, precision)
plt.title(f"Precision-Recall Curve (mAP@0.5={ap50:.3f})")

plt.subplot(3,1,3)
map_trend = np.cumsum(y_scores) / (np.arange(len(y_scores)) + 1)
plt.plot(map_trend)
plt.title("mAP Trend")
plt.tight_layout()
plt.show()