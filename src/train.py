from ultralytics import YOLO
from pathlib import Path


def train_model():
    # 1. 加载模型
    model = YOLO('yolov8l-seg.pt')

    # 【建议】定义绝对路径，防止报错
    # 请确保这个路径指向你的 arcade_config.yaml
    config_path = Path(r'D:\CODE\python\ARCADE_Project\arcade_config.yaml')

    # 2. 训练配置
    results = model.train(
        data=str(config_path),  # 【修改1】使用绝对路径
        epochs=100,
        imgsz=512,

        # 【修改2】显存策略
        # RTX 3080 (10G) 建议先试 8。如果报错 "CUDA out of memory"，请改成 4
        batch=8,
        device=0,

        # === 显存与优化策略 ===
        amp=True,

        # 【修改3】Windows 救命稻草
        # Windows 上必须设为 0，否则极大概率报错或卡死
        workers=0,

        # === 数据增强 ===
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,

        # === 损失函数加权 ===
        box=7.5,
        cls=0.5,
        dfl=1.5,

        project='ARCADE_Runs',
        name='yolov8l_syntax_seg',
        patience=20,
    )


if __name__ == '__main__':
    train_model()