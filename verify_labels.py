import json
import cv2
import numpy as np
from pathlib import Path

# === 配置路径 (请根据你的实际路径修改) ===
JSON_PATH = Path(r'D:\CODE\python\ARCADE_Project\datasets\raw\arcade\syntax\train\annotations\train.json')

# 2. 你生成的 YOLO 标签文件夹路径
LABEL_DIR = Path(r'D:\CODE\python\ARCADE_Project\datasets\arcade_yolo\labels\train')


def verify_dataset():
    print(f"正在读取 JSON: {JSON_PATH} ...")
    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 1. 打印类别映射表
    print("\n=== 1. 检查类别 ID 映射 (JSON -> YOLO) ===")
    print(f"{'JSON ID':<10} {'名称':<30} {'YOLO ID (预期)':<10}")
    print("-" * 60)

    # 建立 ID 映射字典
    id_map = {}
    for cat in data['categories']:
        original_id = cat['id']
        name = cat['name']
        yolo_id = original_id - 1  # 你的预处理代码里是 cat_id - 1
        id_map[original_id] = yolo_id
        print(f"{original_id:<10} {name:<30} {yolo_id:<10}")

    # 2. 随机抽取一张图片进行比对
    print("\n=== 2. 抽样比对图片标签 ===")
    # 这里我们固定取第一张有标注的图片，方便你查找
    target_img_id = None
    target_filename = ""
    target_width = 0
    target_height = 0

    # 找到第一张有标注的图片
    img_ids_with_ann = set(ann['image_id'] for ann in data['annotations'])

    for img in data['images']:
        if img['id'] in img_ids_with_ann:
            target_img_id = img['id']
            target_filename = img['file_name']
            target_width = img['width']
            target_height = img['height']
            break

    if target_img_id is None:
        print("未找到任何带有标注的图片！")
        return

    print(f"抽样图片: {target_filename}")
    print(f"图片尺寸: {target_width} x {target_height}")

    # 获取该图片的 JSON 标注
    anns = [a for a in data['annotations'] if a['image_id'] == target_img_id]
    print(f"JSON 中包含 {len(anns)} 个标注对象。")

    print("\n--- JSON 中的原始数据 (前3个) ---")
    for i, ann in enumerate(anns[:3]):
        cat_id = ann['category_id']
        yolo_id = id_map[cat_id]
        # 取第一个多边形的第一个点
        seg = ann['segmentation'][0]
        x1, y1 = seg[0], seg[1]
        nx1, ny1 = x1 / target_width, y1 / target_height  # 计算归一化坐标

        print(f"对象 {i + 1}:")
        print(f"  - 类别: {cat_id} ({yolo_id + 1}号类别, YOLO ID 应为 {yolo_id})")
        print(f"  - 原始坐标点1: ({x1}, {y1})")
        print(f"  - 预期归一化点1: ({nx1:.6f}, {ny1:.6f})")
        print(f"  - 预期 YOLO 行开头: {yolo_id} {nx1:.6f} {ny1:.6f} ...")

    # 3. 指导用户去哪里看
    txt_filename = Path(target_filename).stem + ".txt"
    txt_path = LABEL_DIR / txt_filename

    print(f"\n=== 3. 请手动打开文件进行验证 ===")
    print(f"请打开文件: {txt_path.resolve()}")
    print("检查文件中的每一行：")
    print("1. 第一列数字是否对应上面的 '预期 YOLO ID'？")
    print("2. 后面的小数是否对应上面的 '预期归一化点'？")

    if txt_path.exists():
        print("\n[自动读取文件前几行...]")
        with open(txt_path, 'r') as f:
            lines = f.readlines()
            for line in lines[:3]:
                print(f"文件内容: {line.strip()[:50]}...")
    else:
        print(f"\n❌ 警告: 找不到生成的 .txt 文件: {txt_path}")


if __name__ == '__main__':
    verify_dataset()