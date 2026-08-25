import json
import cv2
import os

def extract_rois(image_dir, annotation_path, max_images=100):
    with open(annotation_path, "r") as f:
        data = json.load(f)

    images = {img["id"]: img for img in data["images"]}
    rois = []

    for ann in data["annotations"][:max_images]:
        img_info = images[ann["image_id"]]
        img_path = os.path.join(image_dir, img_info["file_name"])
        img = cv2.imread(img_path)

        if img is None:
            continue

        x, y, w, h = map(int, ann["bbox"])
        plate = img[y:y+h, x:x+w]

        if plate.size > 0:
            rois.append((img_info["file_name"], plate))

    return rois
