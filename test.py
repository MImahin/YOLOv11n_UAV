from ultralytics import YOLO
import cv2

# 1. Load your custom trained model
# Replace with the actual path to your 'best.pt' file
model_path = r"C:\Mim\Antigravity\ML\UAV Waste Detection.v1i.yolov11\runs\detect\Waste-DMS\yolo11n_fixed_training-3\weights\best.pt"
model = YOLO(model_path)

# 2. Path to the image you want to predict
image_path = r"C:\Mim\finalproject\uploaded_images\pepsi.jpg"

# 3. Perform prediction
# conf=0.25 sets the confidence threshold (only show detections > 25%)
results = model.predict(source=image_path, conf=0.25, save=True, show=True)

# 4. Access individual results (if you need to do something with the data)
for r in results:
    print(f"Detected {len(r.boxes)} objects.")
    # You can access class names and confidence scores here:
    for box in r.boxes:
        print(f"Class: {model.names[int(box.cls)]}, Confidence: {float(box.conf):.2f}")