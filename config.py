import os

DATASET_DIR = "dataset/License Plate Recognition.v11i.coco/train"
IMAGE_DIR = DATASET_DIR
ANNOT_FILE = os.path.join(DATASET_DIR, "_annotations.coco.json")

OUTPUT_DIR = "output"
PLATE_DIR = os.path.join(OUTPUT_DIR, "plates")
CHAR_DIR = os.path.join(OUTPUT_DIR, "chars")

MAX_IMAGES = 1000
EXPECTED_CHARS = 7   # average plate length
