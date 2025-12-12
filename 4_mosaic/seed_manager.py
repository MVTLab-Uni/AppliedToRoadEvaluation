# ===============================================================
#  SEED MANAGER
#  Gestión de la semilla geométrica para continuidad entre secciones
#  del mosaico multi-frame.
# ===============================================================

from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------
#  ACLARACIÓN IMPORTANTE
# ---------------------------------------------------------------
# En el pipeline existen dos tipos conceptualmente distintos de “semilla”:
#
# (1) Semilla geométrica (administrada por este módulo):
#     - Contiene un frame RAW y un frame CLAHE.
#     - Permite iniciar una nueva sección del mosaico manteniendo
#       continuidad visual y geométrica con la sección previa.
#     - Es indispensable para calcular la primera homografía de la
#       siguiente sección, ya que los keypoints se extraen desde CLAHE
#       y el warp final se aplica sobre RAW.
#
# (2) Semilla lógica o métrica (NO administrada por este módulo):
#     - Corresponde a la altura acumulada vertical (vertical_pixel_count).
#     - Solo indica hasta qué punto se ha extendido el mosaico.
#     - No contiene imágenes.
#
# Este módulo gestiona exclusivamente la semilla geométrica, necesaria
# para garantizar la continuidad entre secciones en el proceso de stitching.
# ---------------------------------------------------------------


@dataclass
class SeedData:
    """Estructura que almacena los datos necesarios para reanudar el mosaico."""
    raw: any
    clahe: any
    frame_index: int
    vertical_position_at_seed: float


class SeedManager:
    """
    Administra la creación, almacenamiento y preparación de la semilla
    geométrica utilizada para iniciar nuevas secciones del mosaico una vez
    alcanzado el umbral de solape.

    La semilla guarda tanto el frame RAW (usado para el warp final) como
    el frame CLAHE (usado para la detección y descripción de características).
    """

    def __init__(self):
        self.seed: Optional[SeedData] = None
        self.seed_saved: bool = False

    # ---------------------------------------------------------------
    #  REGISTRO DEL FRAME SEMILLA
    # ---------------------------------------------------------------
    def save_seed(self, raw_frame, clahe_frame, frame_index, vertical_position):
        """
        Registra la semilla geométrica a partir del frame en el cual se
        superó el umbral de solape.

        Parámetros:
            raw_frame:   imagen en RAW (para warp final)
            clahe_frame: imagen procesada con CLAHE (para features)
            frame_index: índice lógico del frame en el video
            vertical_position: posición vertical acumulada al momento del solape
        """
        self.seed = SeedData(
            raw=raw_frame.copy(),
            clahe=clahe_frame.copy(),
            frame_index=frame_index,
            vertical_position_at_seed=vertical_position
        )
        self.seed_saved = True

    def has_seed(self) -> bool:
        """Indica si ya existe una semilla geométrica registrada."""
        return self.seed_saved and (self.seed is not None)

    # ---------------------------------------------------------------
    #  CÁLCULO DEL DESPLAZAMIENTO VERTICAL (OFFSET)
    # ---------------------------------------------------------------
    @staticmethod
    def compute_vertical_offset(
        frame_height: int,
        crop_pct_y: float,
        overlap_start_pixels: float,
        prev_vertical_position: float
    ) -> float:
        """
        Calcula el desplazamiento vertical inicial (initial_y_shift) que debe
        aplicarse al comenzar una nueva sección del mosaico, de manera que
        ésta continúe exactamente donde finalizó la sección previa.

        Este cálculo reproduce con fidelidad la lógica implementada por el
        autor del pipeline:

            offset_y = - [ crop_height + (overlap_start_pixels - prev_vertical_position) ]

        donde:
            crop_height = frame_height * crop_pct_y
            (overlap_start_pixels - prev_vertical_position) ajusta el origen
            de la nueva sección para que esté alineado con la semilla.

        Retorna:
            offset_y: desplazamiento vertical negativo para alinear secciones.
        """

        crop_height = frame_height * crop_pct_y
        delta = overlap_start_pixels - prev_vertical_position

        offset_y = -(crop_height + delta)
        return float(offset_y)

    # ---------------------------------------------------------------
    #  PREPARACIÓN DE LA NUEVA SECCIÓN
    # ---------------------------------------------------------------
    def prepare_next_section(
        self,
        frame_height: int,
        crop_pct_y: float,
        overlap_start_pixels: float
    ):
        """
        Prepara la información necesaria para iniciar la siguiente sección
        del mosaico:

        Retorna:
            - seed_raw:          frame RAW almacenado
            - seed_clahe:        frame CLAHE almacenado
            - seed_frame_index:  índice lógico del frame semilla
            - initial_y_shift:   desplazamiento vertical inicial calculado
        """

        if not self.has_seed():
            raise RuntimeError("No existe semilla registrada para la siguiente sección.")

        seed = self.seed

        initial_y_shift = self.compute_vertical_offset(
            frame_height=frame_height,
            crop_pct_y=crop_pct_y,
            overlap_start_pixels=overlap_start_pixels,
            prev_vertical_position=seed.vertical_position_at_seed
        )

        return {
            "seed_raw": seed.raw,
            "seed_clahe": seed.clahe,
            "seed_frame_index": seed.frame_index,
            "initial_y_shift": initial_y_shift
        }
