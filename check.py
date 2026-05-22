import cv2
from ultralytics import YOLO

model_path = r"D:\Robflow_Project\wilted-leaf-detection.yolov8pytorch\runs\detect\train\weights\best.pt"
model = YOLO(model_path)
print(f"模型类别: {model.names}")

cap = cv2.VideoCapture(1)  # 根据实际调整
if not cap.isOpened():
    print("摄像头打开失败")
    exit()

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 可选：缩小帧尺寸加快处理
    # frame = cv2.resize(frame, (640, 640))
    print(f"原始帧尺寸: {frame.shape}")  # 例如 (1080, 1920, 3)
    # 缩放后
    frame_resized = cv2.resize(frame, (640, 640))
    results = model(frame_resized, conf=0.4, device='cpu')
    boxes = results[0].boxes
    print(f"帧 {frame_count}: 检测到 {len(boxes)} 个目标")

    if len(boxes) > 0:
        # 打印第一个框的信息
        box = boxes[0]
        print(f"  类别: {int(box.cls[0])}, 置信度: {float(box.conf[0]):.2f}")

    annotated = results[0].plot()
    cv2.imshow("Test", annotated)

    # 每隔100帧保存一张带框的图片
    # if frame_count % 100 == 0:
    #     results[0].save(f"debug_{frame_count}.jpg")
    #     print(f"已保存 debug_{frame_count}.jpg")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    frame_count += 1

cap.release()
cv2.destroyAllWindows()