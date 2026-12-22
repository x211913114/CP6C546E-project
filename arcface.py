import cv2 
import torch 
import numpy as np 
import os 
import time 
from collections import deque 
import matplotlib.pyplot as plt 
from ultralytics import YOLO 
from insightface.app import FaceAnalysis 
from deepface import DeepFace 
from sklearn.metrics import precision_recall_curve, average_precision_score, confusion_matrix

# CONFIG

class Config: 
    CONF_THRESHOLD = 0.3 
    DIST_THRESHOLD = 0.5 
    ROLLING_WINDOW = 5 
    MARGIN_FACTOR = 0.25 
    MODEL_NAME = "ArcFace" 
    DETECTOR_BACKEND = "mtcnn"

# DEVICE CPU/GPU MODULE

class DeviceManager: 
    def __init__(self): 
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") 
        self.use_gpu = self.device.type == "cuda" 
        print(f"{'GPU' if self.use_gpu else 'CPU'} mode active")

    def get_device(self):
        return self.device

    def is_gpu(self):
        return self.use_gpu

# DATASET MODULE

class Dataset: 
    def __init__(self, dataset_path): 
        self.dataset_path = dataset_path

    def load_images(self):
        data = {}
        for person in os.listdir(self.dataset_path):
            person_dir = os.path.join(self.dataset_path, person)
            if not os.path.isdir(person_dir):
                continue

            images = []
            for img_file in os.listdir(person_dir):
                img_path = os.path.join(person_dir, img_file)
                img = cv2.imread(img_path)
                if img is not None:
                    images.append((img, img_path))

            data[person] = images
        return data

# EMBEDDINGS MODULE

class Embeddings: 
    def __init__(self, device_manager): 
        #buffalo_l initialises onto GPU
        ctx_id = 0 if device_manager.is_gpu() else -1 
        self.app = FaceAnalysis(name='buffalo_l') 
        self.app.prepare(ctx_id=ctx_id)

    def get_embedding(self, face_img):
        #buffalo_l model runs on GPU
        faces = self.app.get(face_img)
        if len(faces) == 0:
            return None
        return faces[0].embedding

    def fallback_embedding(self, img_path_or_array,model,detector_name,enforce_detect):
        try:
            emb = DeepFace.represent(
                img_path=img_path_or_array,
                model_name=model,
                detector_backend=detector_name,
                enforce_detection=enforce_detect
                )[0]["embedding"]
            
            #Arcface model runs on GPU using torch "to" method
            if device_manager.is_gpu() :
                emb.to(device_manager.get_device())
            return np.array(emb)
        except:
            return None

# TRAINING MODULE

class Trainer: 
    def __init__(self, embeddings): 
        self.embeddings = embeddings

    def train(self, dataset):
        reference_embeddings = {}

        for person, images in dataset.items():
            embs = []
            print(f"Processing: {person},images: {len(images)}")
            
            for img, path in images:
                emb = self.embeddings.get_embedding(img)
            
                if emb is None:
                    print("Embedding failed")
                    emb = self.embeddings.fallback_embedding(img,Config.MODEL_NAME,Config.DETECTOR_BACKEND,True)
                
                if emb is not None:
                        emb = emb / np.linalg.norm(emb)
                        embs.append(emb)
                else:
                    print(f"Embedding failed for: {path}")

            if len(embs) == 0:
                print(f"No embeddings for: {person}")
                continue
            
            reference_embeddings[person] = np.mean(embs, axis=0)
            
        print("Final identities",reference_embeddings.keys())
        
        return reference_embeddings, set(reference_embeddings.keys())

# INFERENCE MODULE

class Inference: 
    def __init__(self, yolo_model, embeddings, reference_embeddings): 
        self.yolo = yolo_model 
        self.embeddings = embeddings 
        self.reference_embeddings = reference_embeddings

    def cosine_distance(self, a, b):
        return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    def crop_face(self, frame, box):
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        bw, bh = x2 - x1, y2 - y1

        x1 += int(bw * Config.MARGIN_FACTOR / 2)
        y1 += int(bh * Config.MARGIN_FACTOR / 2)
        x2 -= int(bw * Config.MARGIN_FACTOR / 2)
        y2 -= int(bh * Config.MARGIN_FACTOR / 2)

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        return frame[y1:y2, x1:x2], (x1, y1, x2, y2)
    
    # Pipeline : 5. Third Stage, Perform Face Recognition (Buffalo_l,Arcface)
    def recognize(self, face):
        emb = self.embeddings.get_embedding(face)
        if emb is None:
            print("Embedding failed")
            emb = self.embeddings.fallback_embedding(face,Config.MODEL_NAME,"skip",False)

        best_match = "Unknown"
        best_dist = 1.0
        
        # Pipeline : 6. Fourth Stage, dot product of face embedding vs all dict ref embedding
        if emb is not None:
            emb = emb / np.linalg.norm(emb)
            print("Embedding successful")
            for person, ref_emb in self.reference_embeddings.items():
                dist = self.cosine_distance(emb, ref_emb)
                if dist < best_dist:
                    best_dist = dist
                    best_match = person

            if best_dist > Config.DIST_THRESHOLD:
                best_match = "Unknown"

        return best_match, 1 - best_dist

# REAL-TIME GPU PROCESSING MODULE

class RealTimeGPUProcessor: 
    def __init__(self, device_manager, yolo_model): 
        self.device_manager = device_manager 
        self.yolo = yolo_model

    def predict(self, frame):
        # YOLO face detection runs on GPU
        device = 0 if self.device_manager.is_gpu() else "cpu"
        return self.yolo.predict(frame, device=device, verbose=False)

# METRICS & PLOTS MODULE

class PerformanceMetrics: 
    def __init__(self, known_identities): 
        self.iou_history = [] 
        self.confidence_scores = [] 
        self.pred_labels = [] 
        self.true_labels = [] 
        self.fps_list = [] 
        self.known_identities = known_identities

    def update(self, iou, conf, pred_label, fps):
        self.iou_history.append(iou)
        self.confidence_scores.append(conf)
        self.pred_labels.append(pred_label)
        self.true_labels.append(pred_label if pred_label in self.known_identities else "Unknown")
        self.fps_list.append(fps)

    def compute(self):
        y_true = np.array([
            1 if (self.pred_labels[i] == self.true_labels[i] and self.true_labels[i] != "Unknown") else 0
            for i in range(len(self.pred_labels))
            ])
        y_scores = np.array(self.confidence_scores)

        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        ap50 = average_precision_score(y_true, y_scores)

        y_pred = (y_scores >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        tpr = tp/(tp+fn) if (tp+fn)>0 else 0
        fpr = fp/(fp+tn) if (fp+tn)>0 else 0
        fps_avg = np.mean(self.fps_list)

        print("\n=== PERFORMANCE ===")
        print(f"mAP@0.5: {ap50:.3f}")
        print(f"TPR: {tpr:.3f}")
        print(f"FPR: {fpr:.3f}")
        print(f"FPS: {fps_avg:.2f}")

        return precision, recall, ap50

    def plot(self, precision, recall, ap50):
        plt.figure(figsize=(14,10))

        plt.subplot(3,1,1)
        plt.plot(self.iou_history)
        plt.title("IoU over Frames")
        plt.ylim(0,1)

        plt.subplot(3,1,2)
        plt.plot(recall, precision)
        plt.title(f"Precision-Recall Curve (mAP@0.5={ap50:.3f})")

        plt.subplot(3,1,3)
        map_trend = np.cumsum(self.confidence_scores)/(np.arange(len(self.confidence_scores))+1)
        plt.plot(map_trend)
        plt.title("mAP Trend")

        plt.tight_layout()
        plt.show()

# REAL-TIME VIDEO MODULE

class RealTimeVideo: 
    def __init__(self, inference, gpu_processor, metrics): 
        self.inference = inference 
        self.gpu_processor = gpu_processor 
        self.metrics = metrics 
        self.label_window = deque(maxlen=Config.ROLLING_WINDOW) 
        self.last_box = None

    def run(self):
        # Pipeline : 3. First Stage, Capture Unknown real-time data
        cap = cv2.VideoCapture(0)
        prev_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Pipeline : 4. Second Stage, Perform Face Detection (YOLO)
            results = self.gpu_processor.predict(frame)
            frame_iou = 0
            frame_conf = 0
            frame_label = "Unknown"

            for r in results:
                for box in r.boxes:
                    conf = float(box.conf[0])
                    if conf < Config.CONF_THRESHOLD:
                        continue

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    face, (x1, y1, x2, y2) = self.inference.crop_face(frame, (x1,y1,x2,y2))

                    if face.size == 0:
                        continue
                    
                    # Pipeline : 5. Third Stage, Perform Face Recognition (Buffalo_l,Arcface)
                    label, confidence = self.inference.recognize(face)
                    
                    # Pipeline : 7. Fifth Stage, display rectangle plus lable
                    self.label_window.append(label)
                    frame_label = max(set(self.label_window), key=self.label_window.count)
                    frame_conf = confidence

                    # IoU calculation
                    if self.last_box is not None:
                        xi1 = max(x1, self.last_box[0])
                        yi1 = max(y1, self.last_box[1])
                        xi2 = min(x2, self.last_box[2])
                        yi2 = min(y2, self.last_box[3])
                        inter = max(0, xi2-xi1) * max(0, yi2-yi1)
                        union = (x2-x1)*(y2-y1) + (self.last_box[2]-self.last_box[0])*(self.last_box[3]-self.last_box[1]) - inter
                        frame_iou = inter/union if union != 0 else 0

                    self.last_box = (x1, y1, x2, y2)

                    color = (0,255,0) if frame_label != "Unknown" else (0,0,255)
                    cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                    
                    cv2.putText(frame,f"{frame_label} ({frame_conf:.2f})",(x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,0.7,color,2)

            fps = 1/(time.time()-prev_time)
            prev_time = time.time()
            
            # Pipeline : 8. Sixth Stage, Performance Metric
            self.metrics.update(frame_iou, frame_conf, frame_label, fps)

            # cv2.putText(frame, f"FPS: {fps:.2f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)

            cv2.imshow("Face Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        precision, recall, ap50 = self.metrics.compute()
        self.metrics.plot(precision, recall, ap50)

# MAIN

if __name__ == "__main__": 
    device_manager = DeviceManager()

# YOLO detection model for live video stream
    yolo = YOLO("yolo12n.pt")
    
# YOLO face detector Model on NVidia GPU
    if device_manager.is_gpu():
        yolo.to(device_manager.get_device())

# Pipeline : 1. Data
    dataset = Dataset("reference_faces").load_images()
    print("Dataset path:",os.listdir("reference_faces"))

# Create object Embeddings 
    embeddings = Embeddings(device_manager)

# Create object Training
    trainer = Trainer(embeddings)
 
# Pipeline : 2. Training with Data
    ref_embs, identities = trainer.train(dataset)

# Create object Inference
    inference = Inference(yolo, embeddings, ref_embs)
# Create object GPUProcessor
    gpu_processor = RealTimeGPUProcessor(device_manager, yolo)

# Create object Performance Metrics
    metrics = PerformanceMetrics(identities)

# Run Capturing Video and Inference
    app = RealTimeVideo(inference, gpu_processor, metrics)
    app.run()