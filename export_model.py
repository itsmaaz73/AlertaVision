from ultralytics import YOLO
model = YOLO('violence_model.pt')
model.export(format='openvino', half=True)