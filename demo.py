import cv2
import numpy as np
import easyocr
import matplotlib.pyplot as plt
import urllib.request
import os
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# ==============================
# OCR INIT
# ==============================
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
# 2. STRICT PLATE VALIDATION (Restored from your original code)
# ==============================
def validate_plate_candidate(roi):
    h, w = roi.shape[:2]
    if h == 0 or w == 0: return False

    # STRICT Aspect Ratio (Filters out square signs/headlights)
    aspect = w / float(h)
    if not (2.5 < aspect < 6.0): 
        return False

    # STRICT Density (Filters out empty boxes or super messy textures)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    density = np.count_nonzero(edges) / (w * h)

    return 0.08 < density < 0.40

# ==============================
# 3. DETECTION (Hybrid: Dual Cascade + Strict Settings)
# ==============================
def detect_plate(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    paths = get_cascades()
    candidates = []

    # --- Pass 1: Standard (Strict Mode) ---
    if os.path.exists(paths["russian_standard"]):
        cascade = cv2.CascadeClassifier(paths["russian_standard"])
        # minNeighbors=5 prevents False Positives
        rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 20))
        for r in rects: candidates.append(r)

    # --- Pass 2: 16-Stages (Backup) ---
    # Only runs if Pass 1 found nothing, or adds to candidates
    if os.path.exists(paths["russian_16stages"]):
        cascade = cv2.CascadeClassifier(paths["russian_16stages"])
        rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 20))
        for r in rects: candidates.append(r)
    
    best_box = None
    best_roi = None
    max_area = 0
    
    for (x, y, w, h) in candidates:
        roi = image[y:y+h, x:x+w]
        
        # Apply STRICT Validation
        if validate_plate_candidate(roi):
            area = w * h
            if area > max_area:
                max_area = area
                best_box = (x, y, w, h)
                best_roi = roi
                
    return best_roi, best_box

# ==============================
# 4. PREPROCESSING (Keep the Up-scaling, it helps OCR)
# ==============================
def preprocess_for_ocr(plate):
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    # Upscaling helps read small text (The one improvement we keep)
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    gray = cv2.equalizeHist(gray)
    return gray

# ==============================
# VISUALIZATION
# ==============================
def show(title, img):
    plt.figure(figsize=(6,4))
    if len(img.shape) == 2:
        plt.imshow(img, cmap='gray')
    else:
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
    plt.show()

# ==============================
# MAIN DEMO
# ==============================
if __name__ == "__main__":
    Tk().withdraw()
    path = askopenfilename(filetypes=[("Images", "*.jpg *.png *.jpeg")])
    if not path: exit()

    image = cv2.imread(path)
    plate, box = detect_plate(image)

    if plate is None:
        print("[INFO] No plate detected matching strict criteria.")
        show("Original Image", image)
        exit()

    # OCR Pipeline
    ocr_input = preprocess_for_ocr(plate)
    results = reader.readtext(ocr_input, detail=0)
    text = "".join(results).replace(" ", "").upper()

    print("Detected Plate Text:", text)

    # Draw Box
    x, y, w, h = box
    cv2.rectangle(image, (x,y), (x+w,y+h), (0,255,0), 2)
    cv2.putText(image, text, (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    show("Detected Plate", plate)
    show("OCR Input", ocr_input)
    show("Final Result", image)