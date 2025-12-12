import cv2
import numpy as np

def adjust_brightness_contrast(img: np.ndarray, alpha: float = 1.0, beta: float = 0.0) -> np.ndarray:
    """
    Ajusta brillo y contraste usando convertScaleAbs.
    Es exactamente tu función original.
    """
    if img is None:
        return img

    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)