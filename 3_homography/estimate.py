import cv2
import numpy as np
from .guards import validate_rectangularity, projective_strength, clamp_projective_terms
from .ty_consistency import TyConsistency


# --------- ESTIMACIÓN DE LA HOMOGRAFÍA PRINCIPAL MEDIANTE RANSAC ---------
def estimate_homography(p1, p2, ransac_thresh=1.25):
    """
    Estima la homografía proyectiva a partir de correspondencias entre ambos frames.
    Se emplea RANSAC para garantizar robustez frente a outliers.
    """
    try:
        H, _ = cv2.findHomography(p1, p2, cv2.RANSAC, ransac_thresh)
    except Exception:
        return None
    return H


# --------- ESTIMACIÓN DE UN MODELO AFIN COMO ALTERNATIVA ESTABLE ---------
def estimate_affine_as_H(p1, p2, ransac_thresh):
    """
    Cuando la homografía proyectiva no es estable,
    se estima un modelo afín parcial como alternativa más conservadora.
    La matriz afín se expande a formato 3×3 para mantener compatibilidad.
    """
    M, _ = cv2.estimateAffinePartial2D(
        p1, p2,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_thresh
    )
    if M is None:
        return None

    H_aff = np.eye(3, dtype=np.float64)
    H_aff[:2, :3] = M
    return H_aff


# --------- SELECCIÓN ENTRE MODELOS (PROYECTIVO, AFIN O RECORTE PROYECTIVO) ---------
def choose_best_model(H_step, H_aff, img_shape, cfg):
    """
    Selecciona el modelo geométrico más adecuado entre:
    - Homografía proyectiva completa
    - Transformación afín parcial
    - Homografía proyectiva con términos proyectivos reducidos (clamping)

    La selección se basa en:
    • conservación de la rectangularidad del plano (ángulos cercanos a 90°)
    • consistencia en la longitud relativa de los lados
    • magnitud razonable del componente proyectivo
    """

    # Caso trivial: la estimación principal falló
    if H_step is None:
        return H_aff, "fallback: homografía inicial inválida"

    # Se evalúa rectangularidad y magnitud proyectiva
    rect_ok, ang, L = validate_rectangularity(
        H_step, img_shape,
        cfg["ang_tol_deg"], cfg["side_ratio_tol"]
    )
    proj_mag = projective_strength(H_step)

    # Si la homografía proyectiva es consistente, se acepta
    if rect_ok and proj_mag <= cfg["proj_thresh"]:
        return H_step, None

    # Se evalúa la opción afín como alternativa estable
    if H_aff is not None:
        rect_ok2, ang2, L2 = validate_rectangularity(
            H_aff, img_shape,
            cfg["ang_tol_deg"], cfg["side_ratio_tol"]
        )
        proj2 = projective_strength(H_aff)

        if rect_ok2 and proj2 <= cfg["proj_thresh"]:
            return H_aff, "fallback: modelo afín seleccionado"

    # Como último recurso, se recorta la componente proyectiva
    H_clamped = clamp_projective_terms(H_step)
    return H_clamped, "fallback: se redujo el término proyectivo"
