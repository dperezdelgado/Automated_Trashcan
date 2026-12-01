from ultralytics import YOLO
import torch

def main():
    print("=" * 50)
    print("SYNWASTENET BASELINE TRAINING")
    print("=" * 50)
    print("CUDA:", torch.cuda.is_available())
    print("GPU:", torch.cuda.get_device_name(0))

    model = YOLO("yolo26n.pt")

    model.train(
        data="data/raw/synthetic_outdoor_waste/SynWasteNet/verified_splits/data.yaml",
        epochs=100,
        imgsz=640,
        batch=8,
        workers=0,
        device=0,
        project="C:/School/AI/Automated_Trashcan/training_runs",
        name="synwastenet_baseline_100ep",
        amp=True,
        save=True,
        plots=True
    )

if __name__ == "__main__":
    main()
