# ===============================================================
#  WARP MODULE
#  Warpeo eficiente de frames RAW sobre el canvas del mosaico
#  usando ROI dinámico y homografías ajustadas localmente.
# ===============================================================

import numpy as np
import cv2


class WarpEngine:
    """
    Implementa el warpeo eficiente de un frame RAW sobre el canvas del mosaico.
    Replica la lógica original del autor, basada en ROI dinámico, ajuste local
    de la homografía y copia selectiva de píxeles válidos.
    """

    # --------- WARP PRINCIPAL (RAW a CANVAS)  ------------------

    @staticmethod
    def warp_into_canvas(canvas, frame_raw, H):
        """
        Aplica la homografía H a un frame RAW y lo inserta en el canvas,
        usando un ROI mínimo para maximizar eficiencia.

        Parámetros:
            canvas:     imagen destino (canvas gigante del mosaico)
            frame_raw:  imagen del frame actual (RAW)
            H:          homografía absoluta (3×3)

        Retorna:
            canvas actualizado
        """

        # --------- DIMENSIONES  --------------------------------
        H_out, W_out = canvas.shape[:2]
        h, w = frame_raw.shape[:2]

        # --------- (1) TRANSFORMAR CUADRILÁTERO -----------------
        corners = np.array([[[0, 0], [w, 0], [w, h], [0, h]]], dtype=np.float32)
        quad = cv2.perspectiveTransform(corners, H).reshape(-1, 2)

        # --------- (2) COMPUTAR ROI MÍNIMO ----------------------
        xmin = max(0, int(np.floor(np.min(quad[:, 0]))))
        xmax = min(W_out, int(np.ceil(np.max(quad[:, 0]))))
        ymin = max(0, int(np.floor(np.min(quad[:, 1]))))
        ymax = min(H_out, int(np.ceil(np.max(quad[:, 1]))))

        # No hay área válida para warpear
        if xmax <= xmin or ymax <= ymin:
            return canvas

        roi_w = xmax - xmin
        roi_h = ymax - ymin

        # --------- (3) AJUSTAR HOMOGRAFÍA PARA EL ROI ---------
        T = np.array([
            [1, 0, -xmin],
            [0, 1, -ymin],
            [0, 0,     1]
        ], dtype=np.float32)

        H_roi = (T @ H).astype(np.float32)

        # --------- (4) WARPEO LOCAL AL ROI ---------------------
        if frame_raw.ndim == 2:
            # Imagen en escala de grises
            warped = cv2.warpPerspective(
                frame_raw,
                H_roi,
                (roi_w, roi_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_TRANSPARENT
            )

            # --------- (5) MÁSCARA DE PÍXELES VÁLIDOS ----------
            mask = warped > 0
            dst_roi = canvas[ymin:ymax, xmin:xmax]
            dst_roi[mask] = warped[mask]

        else:
            # Imagen BGR
            warped = cv2.warpPerspective(
                frame_raw,
                H_roi,
                (roi_w, roi_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_TRANSPARENT
            )

            # --------- (5) MÁSCARA DE PÍXELES VÁLIDOS ----------
            mask = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) > 0
            dst_roi = canvas[ymin:ymax, xmin:xmax]
            dst_roi[mask] = warped[mask]

        return canvas
