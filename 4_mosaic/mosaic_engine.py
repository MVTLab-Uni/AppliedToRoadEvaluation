import numpy as np
import cv2

from preprocessing.clahe import apply_clahe_bgr, apply_clahe_gray
from preprocessing.crop import crop_center_by_percent
from preprocessing.brightness_contrast import adjust_brightness_contrast

from features.detectors import compute_features
from features.matchers import match_features
from features.vector_consensus import filter_match_consensus

from homography.estimate import (
    estimate_homography,
    estimate_affine_as_H,
    choose_best_model
)

from homography.ty_consistency import TyConsistency


# --------- MOTOR PRINCIPAL DE MOSAICADO MULTI-FRAME ---------
class MosaicEngine:
    """
    Este motor implementa un sistema de mosaico incremental diseñado para
    secuencias de video capturadas desde un punto de vista aproximadamente
    cenital y con desplazamiento dominante vertical.

    Sus responsabilidades incluyen:
    • administrar la imagen de salida (canvas)
    • procesar cada frame mediante:
        - preprocesamiento (recorte, CLAHE, ajustes radiométricos)
        - extracción de características (SIFT/ORB)
        - emparejamiento robusto (ratio test, cross-check, consenso vectorial)
    • estimar la transformación geométrica entre frames consecutivos
    • validar la homografía a través de criterios geométricos y estadísticos
    • asegurar estabilidad temporal del desplazamiento vertical (ty)
    • proyectar el frame sobre el mosaico final mediante warp adaptativo
    """

    # ---------------------------------------------------------
    #     INICIALIZACIÓN DEL MOSAICO Y PRIMER FRAME
    # ---------------------------------------------------------
    def __init__(
        self,
        first_raw,
        first_clahe,
        output_height,
        output_width_factor,
        detector_type="orb",
        reversed_mode=False,
        grayscale_output=False,
        initial_y_shift=0.0,
        rect_guard_cfg=None
    ):
        """
        Inicializa el canvas del mosaico, establece la homografía inicial
        y computa las características del primer frame.
        """

        # Dimensiones del canvas
        h0, w0 = first_raw.shape[:2]
        self.grayscale_output = bool(grayscale_output)
        self.reversed_mode = bool(reversed_mode)

        if not grayscale_output:
            self.canvas = np.zeros(
                (output_height, int(output_width_factor * w0), first_raw.shape[2]),
                dtype=first_raw.dtype
            )
        else:
            self.canvas = np.zeros(
                (output_height, int(output_width_factor * w0)),
                dtype=np.uint8
            )

        # Homografía inicial (simple traslación)
        base_x = int(self.canvas.shape[1] / 2 - w0 / 2)
        base_y = 0 if not reversed_mode else int(self.canvas.shape[0] - h0)

        self.H_acc = np.array([
            [1.0, 0.0, base_x],
            [0.0, 1.0, base_y + float(initial_y_shift)],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

        # Inserta el primer frame
        self._warp_into_canvas(first_raw, self.H_acc)

        # Computa características del primer frame
        self.detector_type = detector_type
        self.kp_prev, self.des_prev = compute_features(first_clahe, detector_type)

        # Estado de desplazamiento vertical
        self.vertical_pos = float(initial_y_shift)
        self.ty_filter = TyConsistency()

        # Configuración geométrica
        self.rect_guard_cfg = rect_guard_cfg or {
            "ang_tol_deg": 10.0,
            "side_ratio_tol": 0.35,
            "proj_thresh": 5e-3
        }


    # ---------------------------------------------------------
    #            PROCESAMIENTO DE CADA FRAME
    # ---------------------------------------------------------
    def process_frame(self, raw_frame, clahe_frame):
        """
        Procesa un frame del video a través de:
        • extracción de características
        • emparejamiento
        • estimación y validación de la homografía
        • actualización acumulativa
        • warp sobre el canvas
        """

        # ---- Extracción de características ----
        kp_cur, des_cur = compute_features(clahe_frame, self.detector_type)

        # ---- Matching (ratio test, cross-check) ----
        matches = match_features(kp_cur, des_cur, self.kp_prev, self.des_prev)
        if len(matches) < 4:
            return False  # sin suficientes correspondencias

        # ---- Consenso vectorial dx/dy ----
        matches = filter_match_consensus(kp_cur, kp_prev=self.kp_prev, matches=matches)

        if len(matches) < 4:
            return False

        # Coordenadas de correspondencias
        p1 = np.float32([kp_cur[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        p2 = np.float32([self.kp_prev[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        # ---- Estimación de modelos geométricos ----
        H_step = estimate_homography(p1, p2)
        H_aff  = estimate_affine_as_H(p1, p2, ransac_thresh=2.0)

        # ---- Selección del modelo más estable ----
        H_sel, reason = choose_best_model(
            H_step, H_aff,
            img_shape=raw_frame.shape,
            cfg=self.rect_guard_cfg
        )

        # ---- Consistencia temporal (ty) ----
        ty = float(H_sel[1, 2])
        if not self.ty_filter.is_consistent(ty):
            return False

        self.ty_filter.update(ty)

        # ---- Homografía acumulativa ----
        H_abs = self.H_acc @ H_sel
        self.H_acc = H_abs.copy()

        # Desplazamiento vertical acumulado
        self.vertical_pos += ( -ty if self.reversed_mode else ty )

        # ---- Warp del frame al canvas ----
        self._warp_into_canvas(raw_frame, H_abs)

        # ---- Actualiza características previas ----
        self.kp_prev, self.des_prev = kp_cur, des_cur

        return True


    # ---------------------------------------------------------
    #          WARP OPTIMIZADO SOBRE REGIÓN DE INTERÉS
    # ---------------------------------------------------------
    def _warp_into_canvas(self, frame_raw, H):
        """
        Proyecta un frame sobre el canvas calculando solo el ROI necesario.
        Esto optimiza el tiempo y evita recomputar regiones no afectadas.
        """
        H_out, W_out = self.canvas.shape[:2]
        h, w = frame_raw.shape[:2]

        # Esquinas del frame
        corners = np.array([[[0, 0], [w, 0], [w, h], [0, h]]], dtype=np.float32)
        quad = cv2.perspectiveTransform(corners, H).reshape(-1, 2)

        # Región de interés (ROI) del canvas
        xmin = max(0, int(np.floor(np.min(quad[:, 0]))))
        xmax = min(W_out, int(np.ceil(np.max(quad[:, 0]))))
        ymin = max(0, int(np.floor(np.min(quad[:, 1]))))
        ymax = min(H_out, int(np.ceil(np.max(quad[:, 1]))))

        if xmax <= xmin or ymax <= ymin:
            return

        # Traslación para recortar el warp solo al ROI
        T = np.array([
            [1, 0, -xmin],
            [0, 1, -ymin],
            [0, 0, 1]
        ], dtype=np.float32)

        H_roi = (T @ H).astype(np.float32)
        roi_w, roi_h = xmax - xmin, ymax - ymin

        if self.grayscale_output:
            src = frame_raw if frame_raw.ndim == 2 else cv2.cvtColor(frame_raw, cv2.COLOR_BGR2GRAY)
            warped = cv2.warpPerspective(src, H_roi, (roi_w, roi_h),
                                         flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_TRANSPARENT)
            mask = warped > 0
            self.canvas[ymin:ymax, xmin:xmax][mask] = warped[mask]
        else:
            warped = cv2.warpPerspective(frame_raw, H_roi, (roi_w, roi_h),
                                         flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_TRANSPARENT)
            mask = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) > 0
            dst = self.canvas[ymin:ymax, xmin:xmax]
            dst[mask] = warped[mask]
