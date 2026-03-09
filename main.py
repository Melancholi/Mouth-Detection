import cv2
from ultralytics import YOLO
print (cv2.__version__)
model = YOLO("model/model.pt")

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_FPS, 15)

if not camera.isOpened():
  raise IOError("Cannot open webcam")
  
try:
  
  while True:
    ret, frame = camera.read()
    print(f"ret: {ret}, frame shape: {frame.shape if ret else 'None'}")
    if not ret:
      break
    results = model(frame, conf=0.5, verbose=False)
    
    plot_frame = results[0].plot()
    
    cv2.imshow("YOLO", plot_frame)
    
    if cv2.waitKey(1) & 0xFF == ord("q"):
      break
    
except KeyboardInterrupt:
  pass
finally:
  camera.release()
  cv2.destroyAllWindows()