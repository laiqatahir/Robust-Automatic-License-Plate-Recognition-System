import cv2
import numpy as np
import easyocr
import os
import urllib.request
import json
from tqdm import tqdm

# ==============================
# CONFIGURATION
# ==============================
# [IMPORTANT] Point this to your CLEANED dataset folder
IMAGE_DIR = r"D:\7th semester\DIP\CEP\dataset\cleaned_dataset\images"
# [IMPORTANT] Point this to the original BIG JSON file (we filter it automatically)
JSON_PATH = r"D:\7th semester\DIP\CEP\dataset\License Plate Recognition.v11i.coco\train\_annotations.coco.json"

# LIMIT PROCESSING (Set to None for full accuracy test)
MAX_IMAGES = None

DEBUG_DIR = "debug_failures_balanced"
os.makedirs(DEBUG_DIR, exist_ok=True)
IOU_THRESHOLD = 0.3

# ==============================
# INITIALIZE OCR
# ==============================
print("[INFO] Initializing OCR...")
reader = easyocr.Reader(['en'], gpu=False)

# ==============================
# 1. CASCADE DOWNLOADER
# ==============================
def get_cascades():
    cascades = {
        "russian_standard": ("haarcascade_russian_plate_number.xml", 
                             "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_russian_plate_number.xml"),
        "russian_16stages": ("haarcascade_licence_plate_rus_16stages.xml", 
                             "https://raw.githubusercontent.com/anaustinbeing/haar-cascade-files/master/haarcascade_licence_plate_rus_16stages.xml")
    }
    paths = {}
    for key, (fname, url) in cascades.items():
        if not os.path.exists(fname):
            try:
                urllib.request.urlretrieve(url, fname)
            except: pass
        paths[key] = fname
    return paths

# ==============================
# 2. BALANCED VALIDATION (Optimized)
# ==============================
def validate_plate_candidate(roi):
    h, w = roi.shape[:2]
    if h == 0 or w == 0: return False

    # TWEAK 3: Widened range (2.2 - 6.5) to catch angled/square plates
    aspect = w / float(h)
    if not (2.2 < aspect < 6.5): 
        return False

    # Density Check (Keeps noise out)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    density = np.count_nonzero(edges) / (w * h)

    return 0.08 < density < 0.45

# ==============================
# 3. BALANCED DETECTION (Optimized)
# ==============================
def detect_plate(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    paths = get_cascades()
    candidates = []

    # TWEAK 1: minNeighbors=4 (The "Sweet Spot" between strict and loose)
    # TWEAK 2: scaleFactor=1.05 (Scans more thoroughly than 1.1)
    
    # Pass 1: Standard
    if os.path.exists(paths["russian_standard"]):
        cascade = cv2.CascadeClassifier(paths["russian_standard"])
        rects = cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(60, 20))
        for r in rects: candidates.append(r)

    # Pass 2: 16-Stages
    if os.path.exists(paths["russian_16stages"]):
        cascade = cv2.CascadeClassifier(paths["russian_16stages"])
        rects = cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(60, 20))
        for r in rects: candidates.append(r)
    
    best_box = None
    max_area = 0
    
    for (x, y, w, h) in candidates:
        roi = image[y:y+h, x:x+w]
        
        # Apply Validation
        if validate_plate_candidate(roi):
            area = w * h
            if area > max_area:
                max_area = area
                best_box = (x, y, w, h)
                
    return best_box

# ==============================
# 4. PREPROCESSING (Standard)
# ==============================
def preprocess_for_ocr(plate):
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    # Bilateral Filter (Denoise)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    # Upscale 1.5x (Critical for small text)
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    # Equalize (Contrast)
    gray = cv2.equalizeHist(gray)
    return gray

# ==============================
# 5. COCO PARSER
# ==============================
def load_coco_annotations(json_path):
    print(f"[INFO] Loading JSON file: {json_path}...")
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    images = {img['id']: img['file_name'] for img in data['images']}
    ground_truth = {}
    
    for ann in data['annotations']:
        image_id = ann['image_id']
        file_name = images.get(image_id)
        if file_name is None: continue
        bbox = list(map(int, ann['bbox'])) 
        if file_name not in ground_truth:
            ground_truth[file_name] = []
        ground_truth[file_name].append(tuple(bbox))
        
    return ground_truth

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0]+boxA[2], boxB[0]+boxB[2])
    yB = min(boxA[1]+boxA[3], boxB[1]+boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = boxA[2] * boxA[3]
    areaB = boxB[2] * boxB[3]
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0

# ==============================
# MAIN LOOP
# ==============================
if __name__ == "__main__":
    # 1. Load Data
    gt_data = load_coco_annotations(JSON_PATH)
    
    stats = {
        "total": 0, "detected": 0, "correct_loc": 0, "readable": 0
    }
    
    # 2. FILTER LIST: Only process images that are actually in the folder
    available_files = set(os.listdir(IMAGE_DIR))
    file_list = [f for f in gt_data.keys() if f in available_files]
    
    if MAX_IMAGES: 
        file_list = file_list[:MAX_IMAGES]

    print(f"[INFO] Processing {len(file_list)} images (Balanced Mode)...")

    for img_name in tqdm(file_list):
        img_path = os.path.join(IMAGE_DIR, img_name)
        if not os.path.exists(img_path): continue
        
        image = cv2.imread(img_path)
        if image is None: continue
        
        gt_boxes = gt_data[img_name]
        stats["total"] += 1
        
        # Detect
        pred_box = detect_plate(image)
        
        if pred_box is not None:
            stats["detected"] += 1
            best_iou = 0
            matching_gt = None
            
            for gt in gt_boxes:
                iou = compute_iou(pred_box, gt)
                if iou > best_iou:
                    best_iou = iou
                    matching_gt = gt
            
            if best_iou >= IOU_THRESHOLD:
                stats["correct_loc"] += 1
                
                # Preprocess & OCR
                x, y, w, h = pred_box
                plate_roi = image[y:y+h, x:x+w]
                ocr_input = preprocess_for_ocr(plate_roi)
                
                res = reader.readtext(ocr_input, detail=0)
                text = "".join(res).replace(" ", "")
                
                if len(text) >= 4:
                    stats["readable"] += 1
            else:
                # Save Failure (Detected wrong object)
                cv2.imwrite(f"{DEBUG_DIR}/fail_iou_{img_name}", image)
        else:
             # Save Failure (Missed completely)
             cv2.imwrite(f"{DEBUG_DIR}/fail_miss_{img_name}", image)

    print("\n========== FINAL EVALUATION RESULTS ==========")
    print(f"Total Images         : {stats['total']}")
    print(f"Plates Detected      : {stats['detected']}")
    print(f"Correct Localizations: {stats['correct_loc']} (IoU >= {IOU_THRESHOLD})")
    
    acc = (stats['correct_loc']/stats['total'])*100 if stats['total'] else 0
    print(f"Detection Accuracy   : {acc:.2f}%")
    
    print(f"OCR Readable         : {stats['readable']}")
    
    ocr_rate = (stats['readable']/stats['correct_loc'])*100 if stats['correct_loc'] else 0
    print(f"OCR Readability Rate : {ocr_rate:.2f}%")
    print("==============================================")