import os
import cv2
from config import *
from roi_extractor import extract_rois
from preprocessing import preprocess
from segmentation import segment_characters
from recognition import recognize
from evaluation import evaluate_and_log

# =========================
# CREATE OUTPUT DIRS
# =========================
os.makedirs(PLATE_DIR, exist_ok=True)
os.makedirs(CHAR_DIR, exist_ok=True)

# =========================
# LOAD ROIs USING ANNOTATIONS
# =========================
rois = extract_rois(
    image_dir=IMAGE_DIR,
    annotation_path=ANNOT_FILE,
    max_images=MAX_IMAGES
)

print(f"[INFO] Total ROIs Loaded: {len(rois)}")

results = []

# =========================
# MAIN PIPELINE
# =========================
for idx, (img_name, plate_roi) in enumerate(rois):

    # Save plate ROI
    plate_path = os.path.join(PLATE_DIR, img_name)
    cv2.imwrite(plate_path, plate_roi)

    # -------------------------
    # PREPROCESS
    # -------------------------
    gray = preprocess(plate_roi)

    # -------------------------
    # SEGMENT CHARACTERS
    # -------------------------
    chars = segment_characters(gray)

    # Save characters
    for j, ch in enumerate(chars):
        cv2.imwrite(f"{CHAR_DIR}/{idx}_{j}.png", ch)

    # -------------------------
    # RECOGNITION
    # -------------------------
    raw_text = recognize(chars)

    # -------------------------
    # STORE RESULT
    # -------------------------
    results.append((img_name, raw_text))

    print(f"{img_name} → {raw_text}")

# =========================
# EVALUATION
# =========================
evaluate_and_log(results)

print("\n[INFO] Processing complete. Results saved.")
