from ultralytics import YOLO


def main():
    # Load pretrained YOLO26n
    model = YOLO("yolo26n.pt")

    # Train on combined SynWasteNet + TACO dataset
    model.train(
        data="data/processed/combined_synwastenet_taco/data.yaml",
        epochs=100,
        imgsz=640,
        batch=8,
        workers=0,
        device=0,
        amp=True,
        project="C:/School/AI/Automated_Trashcan/training_runs",
        name="synwastenet_taco_100ep",
        exist_ok=False
    )


if __name__ == "__main__":
    main()
