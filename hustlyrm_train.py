from ultralytics import YOLO
model = YOLO("yolov8n.pt")
model.train(data='hustlyrm.yaml',workers=0,epochs=50,batch=16)
score = model.val(data='hustlyrm.yaml')
print(score)  
model.save("best.pt")
model.export(format="onnx")