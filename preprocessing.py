import cv2

def preprocess(plate):
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    
    # CHANGED: Use GaussianBlur instead of Bilateral (faster and smoother for segmentation)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # CHANGED: Use CLAHE instead of equalizeHist
    # CLAHE adds local contrast without amplifying global noise
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    return gray