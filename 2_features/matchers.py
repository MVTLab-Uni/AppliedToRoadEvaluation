import cv2
import numpy as np


def apply_ratio_test(knn_matches, ratio_thresh):
    """Filtra matches con el ratio test de Lowe."""
    good = []
    for pair in knn_matches:
        if len(pair) < 2:
            continue
        m, n = pair[0], pair[1]
        if m.distance < ratio_thresh * n.distance:
            good.append(m)
    return good


def apply_cross_check(candidates, des_prev, des_cur, detector_type):
    """Realiza cross-check para asegurar correspondencia mutua."""
    if detector_type == "sift":
        bf_rev = cv2.BFMatcher()
    else:
        bf_rev = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    rev = bf_rev.knnMatch(des_prev, des_cur, k=1)

    best_reverse = {m[0].queryIdx: m[0].trainIdx
                    for m in rev if len(m) >= 1}

    checked = [m for m in candidates
               if best_reverse.get(m.trainIdx, -1) == m.queryIdx]

    return checked


def select_top_matches(matches, max_k=100):
    """Ordena por distancia y retorna top-K."""
    matches = sorted(matches, key=lambda x: x.distance)
    return matches[:min(len(matches), max_k)]


def match_features(detector_type, bf, des_cur, des_prev,
                   ratio_thresh=0.85,
                   enable_ratio=True,
                   enable_cross=True,
                   enable_vector_consensus=False,
                   vector_consensus_fn=None,
                   kp_cur=None, kp_prev=None,
                   vc_params=None):



    if des_cur is None or des_prev is None:
        return []

    # --------- 1. KNN matching ---------
    if detector_type == "sift":
        knn = bf.knnMatch(des_cur, des_prev, k=2)
    else:
        bf_knn = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn = bf_knn.knnMatch(des_cur, des_prev, k=2)

    # --------- 2. Ratio Test ---------
    if enable_ratio:
        matches = apply_ratio_test(knn, ratio_thresh)
    else:
        matches = [p[0] for p in knn if len(p) >= 1]

    if not matches:
        return []

    # --------- 3. Cross-Check ---------
    if enable_cross:
        matches = apply_cross_check(matches, des_prev, des_cur, detector_type)
        if not matches:
            return []

    # --------- 4. Vector Consensus ---------
    if enable_vector_consensus and len(matches) >= 4:
        matches = vector_consensus_fn(
            kp_cur, kp_prev, matches, vc_params
        )
        if not matches:
            return []

    # --------- 5. Ordenar y seleccionar ---------
    matches = select_top_matches(matches)

    return matches