import numpy as np
from collections import deque


class TyConsistency:
    """
    Evalúa la coherencia temporal del desplazamiento vertical (ty)
    para evitar saltos abruptos entre frames consecutivos.
    Se aplica un umbral basado en mediana + MAD.
    """

    def __init__(self, window=10, mad_k=4.0, abs_jump=60.0, min_hist=5):
        self.window = int(window)
        self.mad_k = float(mad_k)
        self.abs_jump = float(abs_jump)
        self.min_hist = int(min_hist)
        self.hist = deque(maxlen=self.window)

    def update(self, ty_value):
        self.hist.append(float(ty_value))

    def is_consistent(self, ty_value):
        if len(self.hist) < self.min_hist:
            return True

        arr = np.array(self.hist, dtype=np.float64)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        threshold = max(self.abs_jump, self.mad_k * (mad if mad > 1e-9 else 1.0))

        return abs(ty_value - med) <= threshold
