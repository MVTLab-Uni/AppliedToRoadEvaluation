
"""
MAIN(video_path, picture_height, detector, sections, start_time, ...):

    --------------------------------------------------------------
    # (1) INICIALIZACIÓN GENERAL — UTILIZA utils/video_utils
    --------------------------------------------------------------
    abrir video con VideoCapture(video_path)
    fps ← obtener FPS del video
    total_frames ← número total de frames
    frame_start ← convertir start_time a índice de frame
    posicionar al frame_start

    frame_number ← frame_start
    finish ← False

    crear instancia SeedManager()
    y_offset_seed ← 0


    --------------------------------------------------------------
    # (2) BUCLE POR SECCIONES
    --------------------------------------------------------------
    para section en [0 .. sections-1]:

        registrar tiempo de inicio
        is_first_frame ← True
        suppress_initial_grabs ← True
        mosaic_engine ← NULL

        bandera solape_guardado ← False


        ----------------------------------------------------------
        # (3) PROCESAMIENTO FRAME A FRAME
        ----------------------------------------------------------
        mientras el video esté disponible Y no se cerró la sección:

            ------------------------------------------------------
            # (3.1) AVANCE CONTROLADO — utils/video_utils
            ------------------------------------------------------
            si no suppress_initial_grabs:
                saltar frame_step - 1 frames → cap.grab()

            suppress_initial_grabs ← False

            frame_bgr ← leer frame
            si frame inválido:
                finish ← True
                romper

            si opción flip:
                frame_bgr ← voltear imagen


            ------------------------------------------------------
            # (3.2) PRE-PROCESAMIENTO — preprocessing/*
            ------------------------------------------------------
            if grayscale_output:
                frame_raw ← convertir a gris
            else:
                frame_raw ← frame_bgr

            si no es primer frame:
                frame_raw ← preprocessing.crop(frame_raw, crop_pct_x, crop_pct_y)

            frame_clahe ← aplicar CLAHE con preprocessing.clahe(...)
            reescalar frame_raw y frame_clahe si scale ≠ 1
            ajustar brillo/contraste SOLO en frame_raw:
                frame_raw ← preprocessing.brightness_contrast(frame_raw, alpha, beta)


            ------------------------------------------------------
            # (3.3) PRIMER FRAME → CREACIÓN DEL MOSAIC ENGINE
            ------------------------------------------------------
            si is_first_frame:

                mosaic_engine ← crear MosaicEngine(
                    seed_raw = frame_raw,
                    seed_clahe = frame_clahe,
                    detector_type = detector,
                    initial_y_shift = y_offset_seed,
                    parámetros de homografía y control de calidad…
                )

                is_first_frame ← False
                actualizar frame_number
                continuar


            ------------------------------------------------------
            # (3.4) PROCESAR FRAME — mosaic/mosaic_engine.py
            ------------------------------------------------------
            resultado ← mosaic_engine.process_frame(
                            frame_raw,
                            frame_clahe,
                            frame_idx = frame_number
                        )

            # internamente process_frame ejecuta:
            #   features/detectors.py → detección de keypoints
            #   features/matchers.py → ratio-test + cross-check
            #   features/vector_consensus.py → dx–dy clustering
            #   homography/estimate.py → findHomography / affine
            #   homography/guards.py → rectangularidad + proyección
            #   homography/ty_consistency.py → control de saltos verticales
            #   mosaic/warp.py → warp en ROI sobre output_img

            si resultado es None o "skipped":
                continuar con siguiente frame


            ------------------------------------------------------
            # (3.5) DETECCIÓN DEL UMBRAL DE SOLAPE — SeedManager
            ------------------------------------------------------
            si vertical_pixel_count ≥ overlap_start_pixels y NO solape_guardado:

                seed_manager.save_seed(
                    raw = frame_raw,
                    clahe = frame_clahe,
                    frame_idx = frame_number - frame_step,
                    v_position = mosaic_engine.vertical_pixel_prev
                )

                # cálculo del desfase vertical para iniciar la siguiente tira
                delta ← overlap_start_pixels - vertical_pixel_prev
                crop_h ← altura_frame_original * crop_pct_y
                y_offset_seed ← -(crop_h + delta)

                solape_guardado ← True


            ------------------------------------------------------
            # (3.6) IMPRESIÓN DE PROGRESO — utils/time_utils
            ------------------------------------------------------
            mostrar:
                sección actual
                índice de frame lógico
                pixel_count acumulado


            ------------------------------------------------------
            # (3.7) ACTUALIZAR CONTADOR DE FRAMES
            ------------------------------------------------------
            frame_number ← frame_number + frame_step
            si reverse=True:
                reposicionar puntero de video


            ------------------------------------------------------
            # (3.8) CRITERIOS DE CIERRE DE SECCIÓN
            ------------------------------------------------------
            si vertical_pixel_count ≥ picture_height
                O frame_number fuera de rango:

                reconstrucción ← mosaic_engine.output_img

                si horizontal=True:
                    rotar reconstrucción

                guardar imagen reconstrucción

                flush de logs (si corresponde)


                --------------------------------------------------
                # (3.8.1) PREPARAR SEMILLA PARA SIGUIENTE TIRA
                --------------------------------------------------
                si existe semilla de solape:
                    (seed_raw, seed_clahe, seed_idx, initial_y_shift)
                        ← seed_manager.get_seed()

                    reposicionar video en seed_idx
                    suppress_initial_grabs ← True

                    crear nuevo MosaicEngine con:
                        seed_raw, seed_clahe, initial_y_shift

                sino:
                    # fallback: usar último frame
                    seed_raw ← último frame_raw
                    seed_clahe ← último frame_clahe
                    reposicionar pointer para reusar frame
                    initial_y_shift ← 0
                    crear nuevo MosaicEngine


                romper bucle interno


    --------------------------------------------------------------
    # (4) CIERRE DEL PROGRAMA
    --------------------------------------------------------------
    cerrar video
    limpiar ventanas OpenCV (caso sea necesario)

"""