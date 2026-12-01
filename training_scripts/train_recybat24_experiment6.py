from ultralytics import YOLO

def main():
    model = YOLO(
        "training_runs/recybat24_swim3_hardnegatives_100ep/weights/best.pt"
    )

    model.train(
        data="data/processed/recybat24_swim3_hardnegatives_corrected/data.yaml",
        epochs=100,
        imgsz=640,
        batch=8,
        workers=0,
        device=0,
        amp=True,
        project="C:/School/AI/Automated_Trashcan/training_runs",
        name="recybat24_experiment6_corrected_100ep",
        exist_ok=False
    )

if __name__ == "__main__":
    main()
