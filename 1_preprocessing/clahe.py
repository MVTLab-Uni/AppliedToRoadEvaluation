import cv2
import numpy as np

def apply_clahe_bgr(img: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8, blend: float = 0.9) -> np.ndarray:
    """
    Aplica CLAHE en el canal L de LAB para imágenes BGR.
    Es tu implementación exacta del código original.
    """
    if img is None:
        return img

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size), int(tile_grid_size))
    )

    l_clahe = clahe.apply(l)

    # Mezcla controlada para suavizar resultados exagerados
    if 0.0 <= float(blend) < 1.0:
        l_out = cv2.addWeighted(l_clahe, float(blend), l, 1.0 - float(blend), 0)
    else:
        l_out = l_clahe

    lab2 = cv2.merge([l_out, a, b])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)


def apply_clahe_gray(img_gray: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8) -> np.ndarray:
    """
    Aplica CLAHE a imágenes en escala de grises.
    También respeta exactamente tu lógica previa.
    """
    if img_gray is None:
        return img_gray

    if img_gray.ndim == 3:
        img_gray = cv2.cvtColor(img_gray, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size), int(tile_grid_size))
    )

    return clahe.apply(img_gray)
