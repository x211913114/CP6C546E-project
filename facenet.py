import cv2
import numpy as np
from ultralytics import YOLO
from deepface import DeepFace
import os
from collections import deque
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score, confusion_matrix

# =========================
# SCRIPT DIRECTORY & CONFIG
# =========================
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REFERENCE_DATASET = os.path.join(SCRIPT_DIR, "reference_faces")

CONF_THRESHOLD = 0.3
DIST_THRESHOLD = 0.6  # cosine similarity threshold
ROLLING_WINDOW = 5
MARGIN = 0.3  # shrink box for tighter crop

MODEL_NAME = "Facenet"
DETECTOR_BACKEND = "mtcnn"  # reliable face detector

# =========================
# LOAD YOLO FACE MODEL
# =========================
print("Loading YOLO12 face model...")
yolo_model = YOLO("yolo12n.pt")

# =========================
# PRECOMPUTE REFERENCE EMBEDDINGS
# =========================
print(f"Generating reference embeddings ({MODEL_NAME})...")
reference_embeddings = {}
for person_name in os.listdir(REFERENCE_DATASET):
    person_dir = os.path.join(REFERENCE_DATASET, person_name)
    if not os.path.isdir(person_dir):
        continue

    embeddings = []
    for img_file in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_file)
        try:
            emb = DeepFace.represent(
                img_path=img_path,
                model_name=MODEL_NAME,
                detector_backend=DETECTOR_BACKEND,
                enforce_detection=True
            )[0]["embedding"]
            embeddings.append(np.array(emb))
        except Exception as e:
            print(f"⚠️ Embedding error for {img_file}: {e}")

    if len(embeddings) == 0:
        raise Exception(f"No embeddings found for {person_name} ({MODEL_NAME})")
    
    reference_embeddings[person_name] = np.mean(embeddings, axis=0)

print("✅ Reference embeddings ready")

# =========================
# COSINE DISTANCE FUNCTION
# =========================
def cosine_distance(a, b):
    return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# =========================
# METRICS STORAGE
# =========================
iou_history = []
pred_labels = []
true_labels = []  # assume "Usman" if detected correctly
label_window = deque(maxlen=ROLLING_WINDOW)
last_box = None

# =========================
# OPEN WEBCAM
# =========================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise Exception("Could not open webcam")

print("Press 'q' to quit")

# =========================
# LIVE LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = yolo_model.predict(frame, verbose=False)
    frame_iou = 0
    frame_label = "Unknown"

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < CONF_THRESHOLD:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1
            x1c = int(x1 + w*MARGIN)
            y1c = int(y1 + h*MARGIN)
            x2c = int(x2 - w*MARGIN)
            y2c = int(y2 - h*MARGIN)

            face = frame[y1c:y2c, x1c:x2c]
            if face.size == 0:
                continue

            # Get embedding
            try:
                emb = DeepFace.represent(
                    img_path=face,
                    model_name=MODEL_NAME,
                    detector_backend=DETECTOR_BACKEND,
                    enforce_detection=False
                )[0]["embedding"]
                emb = np.array(emb)
            except:
                emb = None

            # Find best match
            best_match = "Unknown"
            best_dist = 999
            if emb is not None:
                for person, ref_emb in reference_embeddings.items():
                    dist = cosine_distance(emb, ref_emb)
                    if dist < best_dist:
                        best_dist = dist
                        best_match = person
                if best_dist > DIST_THRESHOLD:
                    best_match = "Unknown"

            # stabilize label
            label_window.append(best_match)
            frame_label = max(set(label_window), key=label_window.count)

            # IoU calculation
            if last_box is not None:
                xi1 = max(x1, last_box[0])
                yi1 = max(y1, last_box[1])
                xi2 = min(x2, last_box[2])
                yi2 = min(y2, last_box[3])
                inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
                union_area = (x2 - x1)*(y2 - y1) + (last_box[2]-last_box[0])*(last_box[3]-last_box[1]) - inter_area
                frame_iou = inter_area / union_area if union_area != 0 else 0
            last_box = (x1, y1, x2, y2)

            # Draw
            color = (0, 255, 0) if frame_label != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (x1c, y1c), (x2c, y2c), color, 2)
            cv2.putText(frame, f"{frame_label} IoU:{frame_iou:.2f}",
                        (x1c, y1c-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    iou_history.append(frame_iou)
    pred_labels.append(frame_label)
    true_labels.append(frame_label)  # assume label is true for demo

    cv2.imshow("Face Recognition (FaceNet)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# =========================
# PLOT METRICS
# =========================
# Precision-Recall + TPR/FPR
y_true = np.array([1 if pred != "Unknown" else 0 for pred in pred_labels])
y_scores = np.array(iou_history)

if len(y_true) > 0:
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    ap = average_precision_score(y_true, y_scores)
    print(f"✅ Average Precision (approx mAP): {ap:.2f}")

    # Compute confusion matrix for TPR/FPR
    y_pred_bin = np.array([1 if s>0.5 else 0 for s in y_scores])
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_bin).ravel()
    tpr = tp / (tp + fn)
    fpr = fp / (fp + tn)
    print(f"TPR: {tpr:.2f}, FPR: {fpr:.2f}")
else:
    precision, recall, ap = [], [], 0
    print("⚠️ No valid frames to compute PR curve")

plt.figure(figsize=(12,6))
plt.subplot(2,1,1)
plt.plot(iou_history, label="IoU")
plt.title("IoU over Frames")
plt.xlabel("Frame")
plt.ylabel("IoU")
plt.ylim(0,1)
plt.legend()

if len(y_true) > 0:
    plt.subplot(2,1,2)
    plt.plot(recall, precision, marker='.', label=f'PR curve (AP={ap:.2f})')
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (FaceNet)")
    plt.legend()

plt.tight_layout()
plt.show()