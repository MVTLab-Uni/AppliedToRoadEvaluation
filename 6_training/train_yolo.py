# from roboflow import Roboflow
from ultralytics import YOLO

# Repositorio genérico de dataset con etiquetado de fisuras
# https://universe.roboflow.com/project-m2syz/crack-detection-8p6ir



if __name__ == "__main__": 
    
    model = YOLO("yolo12l.pt")  # centrado en mecanismos de atención
    model.info()

    data_path = r'C:\Users\Luite\Documents\GitHub\AppliedToRoadEvaluation\6_training\data.yaml'


    model.train(
        data=data_path,
        epochs=200,
        imgsz=640,
        batch=20,
        lr0=0.001,
        device=0,
        workers=3, 
        name='entrenamiento crack',
        project='Crack Detection'
    )