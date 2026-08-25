import cv2
import os
import shutil
import json
from tqdm import tqdm

# ==============================
# CONFIGURATION
# ==============================
SOURCE_IMG_DIR = r"D:\7th semester\DIP\CEP\dataset\License Plate Recognition.v11i.coco\train"
SOURCE_JSON = r"D:\7th semester\DIP\CEP\dataset\License Plate Recognition.v11i.coco\train\_annotations.coco.json"

# OUTPUT FOLDERS
DEST_DIR = r"D:\7th semester\DIP\CEP\dataset\cleaned_dataset"
DEST_IMG_DIR = os.path.join(DEST_DIR, "images")

# ==============================
# SAFETY: WIPE OLD FOLDER
# ==============================
if os.path.exists(DEST_DIR):
    print(f"[INFO] Removing existing folder: {DEST_DIR}")
    shutil.rmtree(DEST_DIR)  # Wipes the folder clean

os.makedirs(DEST_IMG_DIR, exist_ok=True)

# ==============================
# HAAR INIT
# ==============================
def get_cascades():
    p1 = "haarcascade_russian_plate_number.xml"
    p2 = "haarcascade_licence_plate_rus_16stages.xml"
    return p1, p2

cascade_paths = get_cascades()
c1 = cv2.CascadeClassifier(cascade_paths[0])
c2 = cv2.CascadeClassifier(cascade_paths[1])

# ==============================
# PROCESSING
# ==============================
print("[INFO] Loading JSON...")
with open(SOURCE_JSON, 'r') as f:
    coco = json.load(f)

# Structure for NEW JSON
new_json = {
    "info": coco.get("info", {}),
    "licenses": coco.get("licenses", []),
    "categories": coco.get("categories", []),
    "images": [],
    "annotations": []
}

valid_image_ids = set()
processed_filenames = set() # Safety set to prevent duplicate files
kept_count = 0

print("[INFO] Filtering dataset (Removing duplicates & non-detectable images)...")

for img_meta in tqdm(coco['images']):
    filename = img_meta['file_name']
    image_id = img_meta['id']
    
    # SAFETY CHECK 1: File already processed?
    if filename in processed_filenames:
        continue

    img_path = os.path.join(SOURCE_IMG_DIR, filename)
    
    # SAFETY CHECK 2: Does file exist?
    if not os.path.exists(img_path): 
        continue
    
    # Read Image
    img = cv2.imread(img_path)
    if img is None: continue
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # CHECK: Can Haar detect it?
    found = False
    
    # Try Cascade 1
    rects = c1.detectMultiScale(gray, 1.1, 3, minSize=(60, 20))
    if len(rects) > 0: found = True
    
    # If not, Try Cascade 2
    if not found:
        rects = c2.detectMultiScale(gray, 1.1, 3, minSize=(60, 20))
        if len(rects) > 0: found = True
        
    # IF FOUND -> KEEP IT
    if found:
        dest_path = os.path.join(DEST_IMG_DIR, filename)
        
        # Only copy if we haven't already (double safety)
        if not os.path.exists(dest_path):
            shutil.copy(img_path, dest_path)
            new_json['images'].append(img_meta)
            valid_image_ids.add(image_id)
            processed_filenames.add(filename)
            kept_count += 1

# COPY ANNOTATIONS
print("[INFO] Copying matching annotations...")
for ann in coco['annotations']:
    if ann['image_id'] in valid_image_ids:
        new_json['annotations'].append(ann)

# SAVE JSON
with open(os.path.join(DEST_DIR, "_annotations.coco.json"), 'w') as f:
    json.dump(new_json, f)

print(f"\n========== CLEANUP SUCCESS ==========")
print(f"Original Images: {len(coco['images'])}")
print(f"Kept Images    : {kept_count}")
print(f"Duplicates/Bad : {len(coco['images']) - kept_count}")
print(f"Dataset saved to: {DEST_DIR}")