from ultralytics import YOLO


model = YOLO('runs/detect/train-8/weights/best.pt')


results = model.predict(source='test2.jpg', save=True, conf=0.15)

print("Проверка завершена! Результат сохранен в папку runs/detect/predict-n")
