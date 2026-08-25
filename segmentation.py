import cv2
import numpy as np

def segment_characters(plate_gray):

    # 1. Resize: Doubling size helps separate touching characters
    plate_gray = cv2.resize(plate_gray, None, fx=2, fy=2)
    h_plate, w_plate = plate_gray.shape

    # 2. Adaptive Threshold:
    # - Block Size 29: Good for local contrast
    # - C = 15: Increased back from 11 to 15 to reduce background noise/speckles
    thresh = cv2.adaptiveThreshold(
        plate_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        29,
        15
    )

    # 3. Morphological Operations: 
    # Keep iterations=1 to avoid merging characters
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 4. Find Contours
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    chars = []

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        
        # Calculate Aspect Ratio (Width / Height)
        aspect_ratio = w / float(h)

        # ==========================================================
        # FILTERS (The Tuning Part)
        # ==========================================================
        
        # Check 1: Height
        # Must be at least 30% of the plate height. 
        # (Previous 0.18 was picking up screws/bolts)
        height_check = h > 0.30 * h_plate
        
        # Check 2: Width relative to plate
        # Character shouldn't be too wide (> 25% of plate)
        width_check = 0.02 * w_plate < w < 0.25 * w_plate
        
        # Check 3: Aspect Ratio (CRITICAL)
        # Characters are usually tall. Ratio should be between 0.15 and 0.9.
        # This eliminates squares (bolts) and flat rectangles (frames).
        ratio_check = 0.15 < aspect_ratio < 0.9

        if height_check and width_check and ratio_check:
            roi = thresh[y:y+h, x:x+w]

            # Check 4: Pixel Density (Vertical Projection)
            # Ensure it's not just a solid block or an empty box
            vertical_sum = np.sum(roi, axis=0)
            if np.count_nonzero(vertical_sum) > 0.15 * roi.shape[1]:
                char = plate_gray[y:y+h, x:x+w]
                char = cv2.resize(char, (32, 64))
                chars.append((x, char))

    # Sort characters from left to right
    chars = sorted(chars, key=lambda x: x[0])
    
    # [OPTIONAL SAFETY]
    # If we found way too many chars (e.g., > 12), it's likely noise.
    # But usually, the Aspect Ratio filter handles this.
    
    return [c[1] for c in chars]