import numpy as np


# --------- CALCULO DE DESPLAZAMIENTOS dx, dy ---------
def compute_displacements(kp_cur, kp_prev, matches):
    """
    Convierte matches en vectores dx, dy exactamente como en tu código original.
    """
    dx = np.empty(len(matches), dtype=np.float32)
    dy = np.empty(len(matches), dtype=np.float32)

    for i, m in enumerate(matches):
        x2, y2 = kp_prev[m.trainIdx].pt
        x1, y1 = kp_cur[m.queryIdx].pt
        dx[i] = x2 - x1
        dy[i] = y2 - y1

    return dx, dy


# --------- FILTRO MAD (robusto contra outliers) ---------
def mad_filter(arr, k):
    """
    |x - med| <= k * MAD
    """
    med = np.median(arr)
    mad = np.median(np.abs(arr - med))
    if mad < 1e-9:
        return np.ones_like(arr, dtype=bool)
    return np.abs(arr - med) <= k * mad


# --------- VECTOR CONSENSUS (dx, dy) ---------
def vector_consensus(kp_cur, kp_prev, matches, cfg):
    """
    Implementa el pipeline completo:
    - Cálculo de dx, dy
    - Eliminación de radios pequeños
    - Binning por celdas (dx, dy)
    - Selección del cluster dominante
    - Agregación con vecinos (3×3)
    - MAD filtering
    - Reglas de tamaño mínimo
    """

    # --------- REQUISITO MÍNIMO ---------
    if len(matches) < 4:
        return matches

    # --------- 1. CALCULAR dx, dy ---------
    dx, dy = compute_displacements(kp_cur, kp_prev, matches)
    r = np.hypot(dx, dy)

    # --------- IGNORAR VECTORES PEQUEÑOS ---------
    mask_r = r >= cfg["vc_ignore_small_r"]
    if not np.any(mask_r):
        return matches

    dx = dx[mask_r]
    dy = dy[mask_r]
    filtered_matches = [m for i, m in enumerate(matches) if mask_r[i]]

    # --------- 2. BINNING ESPACIAL ---------
    bs = cfg["vc_bin_size"]
    ix = np.floor(dx / bs).astype(np.int32)
    iy = np.floor(dy / bs).astype(np.int32)

    cells = {}
    for i in range(len(ix)):
        key = (int(ix[i]), int(iy[i]))
        cells[key] = cells.get(key, 0) + 1

    if not cells:
        return filtered_matches

    # --------- CELDA MODA ---------
    mode_cell = max(cells.items(), key=lambda kv: kv[1])[0]
    nx, ny = mode_cell

    # --------- VECINDAD 3×3 ---------
    neighborhood = {
        (nx + ox, ny + oy)
        for ox in (-1, 0, 1)
        for oy in (-1, 0, 1)
    }

    in_cluster = np.array([(ix[i], iy[i]) in neighborhood for i in range(len(ix))])
    if not np.any(in_cluster):
        return filtered_matches

    dx_c = dx[in_cluster]
    dy_c = dy[in_cluster]
    matches_c = [filtered_matches[i] for i, ok in enumerate(in_cluster) if ok]

    # --------- 3. VALIDACION DE TAMAÑO ---------
    abs_min = cfg["vc_min_cluster_abs"]
    frac_min = int(np.ceil(cfg["vc_min_cluster_frac"] * len(filtered_matches)))
    min_needed = max(abs_min, frac_min)

    if len(matches_c) < min_needed:
        return filtered_matches

    # --------- 4. FILTRO MAD ---------
    okx = mad_filter(dx_c, cfg["vc_mad_k"])
    oky = mad_filter(dy_c, cfg["vc_mad_k"])
    ok = okx & oky

    final_matches = [matches_c[i] for i, keep in enumerate(ok) if keep]

    # --------- 5. FALLBACK SI QUEDA MUY POCO ---------
    if len(final_matches) < max(4, int(0.5 * len(matches_c))):
        return matches_c

    return final_matches
