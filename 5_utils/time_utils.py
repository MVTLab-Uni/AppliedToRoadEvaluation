# --------- CONVERTIR SEGUNDOS A (h, m, s) ----------------------
def segundos_a_hms(segundos: float):
    """
    Convierte un tiempo en segundos al formato (horas, minutos, segundos),
    manteniendo dos decimales en la parte fraccionaria.
    """
    horas = int(segundos // 3600)
    minutos = int((segundos % 3600) // 60)
    segundos_restantes = segundos % 60
    return horas, minutos, round(segundos_restantes, 2)


# --------- FORMATEAR (h, m, s) COMO STRING ---------------------
def hms_str(h: int, m: int, s: float):
    """
    Devuelve un string con formato HH:MM:SS.sss
    """
    return f"{h:02d}:{m:02d}:{s:06.3f}"