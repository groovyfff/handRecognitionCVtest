import cv2
from cvzone.HandTrackingModule import HandDetector

# 1. Загружаем встроенную в OpenCV модель для лиц (не требует скачивания файлов)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. Инициализируем детектор рук из cvzone (будет искать максимум 2 руки)
hand_detector = HandDetector(detectionCon=0.5, maxHands=2)

# Включаем камеру
cap = cv2.VideoCapture(0)
print("[ОК] Скрипт запущен! Для выхода нажмите 'q' в окне с видео.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Камера не найдена или занята другим процессом.")
        break

    # Зеркалим изображение, чтобы движения рук совпадали
    frame = cv2.flip(frame, 1)

    # --- РУКИ (Белые точки и линии) ---
    # cvzone сам находит руки и возвращает координаты. draw=True рисует дефолтный скелет.
    # Но так как нам нужен строго БЕЛЫЙ цвет, мы отключим стандартный рисунок и сделаем свой:
    hands, frame = hand_detector.findHands(frame, draw=False)
    
    if hands:
        for hand in hands:
            lmList = hand["lmList"]  # Список из 21 координаты точек руки
            
            # Рисуем белые линии между суставами пальцев
            connections = [
                [0,1,2,3,4], [0,5,6,7,8], [5,9,10,11,12], 
                [9,13,14,15,16], [13,17,18,19,20], [0,17]
            ]
            for path in connections:
                for i in range(len(path) - 1):
                    pt1 = tuple(lmList[path[i]][0:2])
                    pt2 = tuple(lmList[path[i+1]][0:2])
                    cv2.line(frame, pt1, pt2, (255, 255, 255), 2)
            
            # Рисуем белые кружки на суставах и кончиках пальцев
            for lm in lmList:
                cx, cy = lm[0], lm[1]
                cv2.circle(frame, (cx, cy), 5, (255, 255, 255), cv2.FILLED)

    # --- ЛИЦО (Красный квадрат) ---
    # Переводим в ч/б для более точной работы детектора лиц
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(50, 50))
    
    for (x, y, w, h) in faces:
        # Рисуем красный квадрат (В OpenCV цвета идут как BGR, красный — (0, 0, 255))
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
        cv2.putText(frame, "FACE", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # Выводим окно с результатом
    cv2.imshow("AI Face & Hand Tracker", frame)

    # Выход при нажатии на клавишу 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
