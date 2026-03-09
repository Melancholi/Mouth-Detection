from ultralytics import YOLO

model = YOLO("yolov8n.pt")

# With GPU
model.train(
    data="./data.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    device=0
)
# no GPU
model.train(
    data="./data.yaml",
    epochs=50,
    imgsz=416,
    batch=4,
    device="cpu"
)
