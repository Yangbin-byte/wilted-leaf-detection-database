from ultralytics import YOLO

# 加载一个预训练模型。
model = YOLO('yolov8n.pt')

# 开始训练
results = model.train(
    data='data.yaml',    # 数据集配置文件
    epochs=50,           # 训练轮数，可以先跑50轮看看效果[reference:10]
    imgsz=640,           # 输入图片尺寸，标准是640[reference:11]
    batch=16,            # 批次大小，如果显存不够就调小一点（如8或4）[reference:12]
    device='cpu',        # 用CPU训练。有英伟达显卡就改成 '0'[reference:13]
    workers=0,            # Windows 用户记得保持 0 以避免多线程错误[reference:14]
    hsv_h = 0.02,
    hsv_s = 0.8,
    hsv_v = 0.5,
    scale = 0.5,
    fliplr = 0.5,
    mixup = 0.3,
    copy_paste = 0.3,
    erasing = 0.4  # 随机擦除，强制模型关注叶片形状而非纹理
)