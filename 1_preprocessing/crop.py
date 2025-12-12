import numpy as np

def crop_center_by_percent(img: np.ndarray, pct_y: float = 0.10, pct_x: float = 0.10) -> np.ndarray:
    """
    Recorta proporcionalmente desde los bordes manteniendo el centro.
    Esta es tu lógica exacta, sin ningún cambio.
    """
    if not (0.0 <= pct_y < 0.5) or not (0.0 <= pct_x < 0.5):
        raise ValueError("pct_y y pct_x deben estar en [0.0, 0.5).")

    h, w = img.shape[:2]
    dy = int(round(pct_y * h))
    dx = int(round(pct_x * w))

    y1, y2 = dy, h - dy
    x1, x2 = dx, w - dx

    if y2 <= y1 or x2 <= x1:
        raise ValueError("El recorte solicitado deja tamaño no positivo.")

    return img[y1:y2].copy()[:, x1:x2]
