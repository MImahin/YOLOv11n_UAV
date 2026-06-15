from ultralytics import YOLO

def main():
    # 1. Load the pre-trained model
    model = YOLO(r"C:\Mim\Antigravity\ML\UAV Waste Detection.v1i.yolov11\yolo11n.pt")

    # 2. Path to your data file
    data_config = r"C:\Mim\Antigravity\ML\UAV Waste Detection.v1i.yolov11\data.yaml"

    # 3. Train the model
    model.train(
        data=data_config,
        epochs=100,
        imgsz=640,
        batch=32,
        project="Waste-DMS",
        name="yolo11n_fixed_training",
        freeze=20,
        workers=0  # Setting workers=0 is a common fix to avoid process spawning issues on Windows
    )

if __name__ == '__main__':
    main()