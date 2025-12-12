import cv2


# --------- ABRIR VIDEO CON VALIDACIÓN --------------------------
def abrir_video(video_path: str):
    """
    Abre un archivo de video y valida que esté disponible.
    Retorna el objeto cv2.VideoCapture.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")
    return cap


# --------- MOVER PUNTERO A UN FRAME ----------------------------
def set_frame_position(cap, frame_idx: int):
    """
    Posiciona el puntero del video en el frame solicitado.
    """
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)


# --------- LEER UN FRAME (READ ROBUSTO) -------------------------
def leer_frame(cap):
    """
    Lee un frame del objeto VideoCapture.
    Retorna (ret, frame). Si ret es False, se llegó al final del video.
    """
    return cap.read()


# --------- OBTENER FPS -----------------------------------------
def get_fps(cap):
    """
    Retorna el FPS real del video, o fallback a 30.0 si no está disponible.
    """
    fps = cap.get(cv2.CAP_PROP_FPS)
    return fps if fps else 30.0


# --------- CONTAR FRAMES ---------------------------------------
def get_total_frames(cap):
    """
    Retorna la cantidad total de frames del video o -1 si no está disponible.
    """
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    return int(total) if total else -1
