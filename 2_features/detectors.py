import cv2
import numpy as np



# --------- Creación de detectores (SIFT u ORB) ---------

def create_detector(detector_type: str):
    """
    Crea el detector y el matcher base (BFMatcher)
    según tu lógica original.
    """
    name = detector_type.lower()

    if name == "sift":
        detector = cv2.SIFT_create()
        bf = cv2.BFMatcher()  # L2
        norm_type = None  # No se usa con SIFT
    elif name == "orb":
        detector = cv2.ORB_create(10000)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        norm_type = cv2.NORM_HAMMING
    else:
        raise ValueError("detector_type debe ser 'sift' o 'orb'.")

    return detector, bf, norm_type



# --------- Extracción de features (detectAndCompute) ---------

def compute_features(detector, img):
    """
    Detecta keypoints y descriptores.
    Convierte a gray si es necesario.
    """
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    kp, des = detector.detectAndCompute(gray, None)
    return kp, des