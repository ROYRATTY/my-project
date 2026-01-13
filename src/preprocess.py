import os
import cv2
import numpy as np
import json
import shutil
from tqdm import tqdm
from pathlib import Path

# === 配置路径 ===
RAW_DATA_DIR = Path('../datasets/raw/arcade/syntax')  # 假设原始图片和JSON在这里
OUTPUT_DIR = Path('../datasets/arcade_yolo')
IMG_SIZE = 512  # 报告中设定的分辨率

# 确保输出目录存在
(OUTPUT_DIR / 'images/train').mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / 'labels/train').mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / 'images/val').mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / 'labels/val').mkdir(parents=True, exist_ok=True)


def apply_clahe(image):
    """
    应用 CLAHE (限制对比度自适应直方图均衡化)
    报告参数: clip_limit=4.0, tile_grid_size=(8,8)
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # 转回 3 通道以符合 YOLO 输入要求
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def convert_to_yolo_polygon(segmentation, img_width, img_height):
    """
    将像素坐标转换为 YOLO 归一化坐标 (x_norm, y_norm)
    """
    # 假设 segmentation 是 [[x1, y1, x2, y2, ...]] 格式
    poly = np.array(segmentation).reshape(-1, 2)
    poly[:, 0] = poly[:, 0] / img_width
    poly[:, 1] = poly[:, 1] / img_height
    return poly.flatten().tolist()


def process_dataset(json_path, image_folder, split='train'):
    """
    读取 ARCADE JSON 并转换数据
    """
    print(f"正在处理 {split} 数据集...")

    # 注意：这里假设你有一个标准的 COCO 格式 JSON。
    # 如果 ARCADE 的 JSON 结构不同，这里需要微调。
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 建立 image_id 到 file_name 的映射
    img_map = {img['id']: img for img in data['images']}

    # 按 image_id 分组注释
    annotations = {}
    for ann in data['annotations']:
        img_id = ann['image_id']
        if img_id not in annotations:
            annotations[img_id] = []
        annotations[img_id].append(ann)

    for img_id, img_info in tqdm(img_map.items()):
        file_name = img_info['file_name']
        src_img_path = image_folder / file_name

        if not src_img_path.exists():
            continue

        # 1. 读取并进行 CLAHE 增强
        img = cv2.imread(str(src_img_path))
        h, w = img.shape[:2]
        enhanced_img = apply_clahe(img)

        # 2. Resize 到 512x512 (可选，YOLO 训练时也会自动缩放，但预处理可以节省 I/O)
        enhanced_img = cv2.resize(enhanced_img, (IMG_SIZE, IMG_SIZE))

        # 3. 保存增强后的图片
        dst_img_path = OUTPUT_DIR / f'images/{split}' / file_name
        cv2.imwrite(str(dst_img_path), enhanced_img)

        # 4. 处理标签
        label_txt_path = OUTPUT_DIR / f'labels/{split}' / f"{Path(file_name).stem}.txt"

        # 【Windows 修改点 2】: 显式指定 utf-8 编码写入 TXT
        with open(label_txt_path, 'w', encoding='utf-8') as f_out:
            if img_id in annotations:
                for ann in annotations[img_id]:
                    cat_id = ann['category_id'] - 1  # YOLO 类 ID 从 0 开始，通常 JSON 从 1 开始，需确认

                    # 确保有分割信息
                    if 'segmentation' in ann and ann['segmentation']:
                        # 处理多边形
                        for seg in ann['segmentation']:
                            norm_poly = convert_to_yolo_polygon(seg, w, h)
                            # 写入: class_id x1 y1 x2 y2 ...
                            line = f"{cat_id} " + " ".join([f"{x:.6f}" for x in norm_poly])
                            f_out.write(line + "\n")


if __name__ == '__main__':
    # 1. 打印当前工作目录和目标数据目录，方便调试
    print(f"当前工作目录: {Path.cwd()}")
    print(f"数据根目录设定为: {RAW_DATA_DIR.resolve()}")

    # ================= 训练集 (Train) =================
    # 根据截图，训练集路径是: syntax -> train -> annotations -> train.json
    train_json_path = RAW_DATA_DIR / 'train/annotations/train.json'
    train_img_folder = RAW_DATA_DIR / 'train/images'

    if train_json_path.exists() and train_img_folder.exists():
        process_dataset(train_json_path, train_img_folder, split='train')
    else:
        print(f"\n❌ [错误] 找不到训练集！请检查以下路径是否存在:")
        print(f"JSON路径: {train_json_path}")
        print(f"图片路径: {train_img_folder}")

    # ================= 验证集 (Val) =================
    # 假设验证集结构与训练集一致。
    # 如果你的文件夹叫 'validation' 而不是 'val'，请修改下面这行
    val_json_path = RAW_DATA_DIR / 'val/annotations/val.json'
    val_img_folder = RAW_DATA_DIR / 'val/images'

    if val_json_path.exists() and val_img_folder.exists():
        process_dataset(val_json_path, val_img_folder, split='val')
    else:
        print(f"\n⚠️ [警告] 找不到验证集。这可能是正常的（如果文件名不同）。")
        print(f"尝试寻找路径: {val_json_path}")
        print("如果是文件名不同(例如叫 validation.json)，请手动修改代码中的 val_json_path 变量。")
    test_json_path = RAW_DATA_DIR / 'test/annotations/test.json'
    test_img_folder = RAW_DATA_DIR / 'test/images'

    # 还要确保输出目录存在 (防止报错)
    (OUTPUT_DIR / 'images/test').mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / 'labels/test').mkdir(parents=True, exist_ok=True)

    if test_json_path.exists() and test_img_folder.exists():
        process_dataset(test_json_path, test_img_folder, split='test')
    else:
        print(f"\nℹ️ [提示] 未处理测试集。")
        print(f"如果你的 raw 文件夹里有 test.json，请检查路径: {test_json_path}")
        print("如果没有 test.json (通常比赛不给)，则不需要运行此步骤，只需在推理时直接读取原图即可。")