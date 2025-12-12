import numpy as np
import cv2


# --------- VALIDACIÓN DE RECTANGULARIDAD DEL PLANO TRANSFORMADO ---------
def validate_rectangularity(H, img_shape, ang_tol_deg, side_ratio_tol):
    """
    Verifica si la transformación mantiene la forma rectangular del frame:
    • ángulos cercanos a 90°
    • lados opuestos con longitudes consistentes
    """
    h, w = img_shape[:2]

    corners = np.array(
        [[[0, 0], [w, 0], [w, h], [0, h]]],
        dtype=np.float64
    )

    transformed = cv2.perspectiveTransform(corners, H)[0]

    # Vectores laterales
    v = [transformed[(i + 1) % 4] - transformed[i] for i in range(4)]
    L = [np.linalg.norm(vi) for vi in v]

    # Ángulos internos
    ang = []
    for i in range(4):
        a = -v[i - 1]
        b = v[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            ang.append(0.0)
        else:
            cosang = np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)
            ang.append(np.degrees(np.arccos(cosang)))

    # Condiciones geométricas
    rect_ok = all(abs(a - 90.0) <= ang_tol_deg for a in ang)

    def rel_diff(a, b):
        m = max(a, b, 1e-9)
        return abs(a - b) / m

    len_ok = (
        rel_diff(L[0], L[2]) <= side_ratio_tol and
        rel_diff(L[1], L[3]) <= side_ratio_tol
    )

    return rect_ok and len_ok, ang, L


# --------- MAGNITUD DE LA COMPONENTE PROYECTIVA ---------
def projective_strength(H):
    """
    Evalúa la magnitud del término proyectivo (fila 3 de H).
    Valores elevados indican deformaciones severas.
    """
    return float(np.hypot(H[2, 0], H[2, 1]))


# --------- REDUCCIÓN DE LA COMPONENTE PROYECTIVA ---------
def clamp_projective_terms(H):
    """
    Suprime los componentes proyectivos de la homografía como 
    medida de contención ante modelos inestables.
    """
    Hc = H.copy()
    Hc[2, 0] = 0.0
    Hc[2, 1] = 0.0
    return Hc
