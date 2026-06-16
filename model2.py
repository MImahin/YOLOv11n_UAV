from ultralytics import YOLO

def main():
    
    model = YOLO(r"C:\Mim\Antigravity\ML\UAV Waste Detection.v1i.yolov11\yolo11n.pt")

    
    data_config = r"C:\Mim\Antigravity\ML\UAV Waste Detection.v1i.yolov11\data.yaml"

    
    model.train(
        data=data_config,
        epochs=100,
        imgsz=640,
        batch=32,
        project="Waste-DMS",
        name="yolo11n_fixed_training",
        freeze=20,
        workers=0,
        device=0,


        
        lr0=0.01,                   # Initial learning rate (e.g., SGD=1E-2, Adam=1E-3)
        lrf=0.01,                   # Final learning rate fraction (lr0 * lrf)
        momentum=0.937,             # SGD momentum / Adam beta1
        weight_decay=0.0005,        # Optimizer weight decay
        warmup_epochs=3.0,          # Target epochs for learning rate warmup phase
        warmup_momentum=0.8,        # Initial momentum during warmup phase
        warmup_bias_lr=0.1,         # Initial bias learning rate during warmup phase
        box=7.5,                    # Box loss gain weight
        cls=0.5,                    # Class loss gain weight
        dfl=1.5,                    # Distribution Focal Loss gain weight
        pose=12.0,                  # Pose loss gain (YOLO-Pose only)
        kobj=1.0,                   # Keypoint objectness loss gain (YOLO-Pose only)
        label_smoothing=0.0,        # Apply epsilon label smoothing
        hsv_h=0.015,                # Image HSV-Hue augmentation fraction
        hsv_s=0.7,                  # Image HSV-Saturation augmentation fraction
        hsv_v=0.4,                  # Image HSV-Value augmentation fraction
        degrees=0.0,                # Image rotation angle (+/- degrees)
        translate=0.1,              # Image translation fraction (+/- fraction)
        scale=0.5,                  # Image scale gain (+/- gain)
        shear=0.0,                  # Image shear angle (+/- degrees)
        perspective=0.0,            # Image perspective fraction (+/- fraction), range 0-0.001
        flipud=0.0,                 # Probability of flipping image vertically
        fliplr=0.5,                 # Probability of flipping image horizontally
        bgr=0.0,                    # Probability of flipping image channels from RGB to BGR
        mosaic=1.0,                 # Probability of applying mosaic augmentation (combining 4 images)
        mixup=0.0,                  # Probability of applying mixup augmentation (blending 2 images)
        copy_paste=0.0,             # Probability of segment copy-paste augmentation
        auto_augment="randaugment", # Auto-augmentation strategy ('randaugment', 'autoaugment')
        erasing=0.4,                # Probability of random erasing during classification training
        crop_fraction=1.0, 
    )

if __name__ == '__main__':
    main()