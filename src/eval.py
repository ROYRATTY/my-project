import time
import sys
import re  # 导入正则模块，用于实现"自然排序"
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# ================= 🔧 配置区域 (Windows 绝对路径) =================
PROJECT_ROOT = Path(r'D:\CODE\python\ARCADE_Project')

# 1. 模型路径
MODEL_PATH = PROJECT_ROOT / 'src/ARCADE_Runs/yolov8l_syntax_seg/weights/best.pt'

# 2. 配置文件路径
CONFIG_PATH = PROJECT_ROOT / 'arcade_config.yaml'

# 3. 测试图片目录 (指向 Test 集)
TEST_IMAGES_DIR = PROJECT_ROOT / 'datasets/arcade_yolo/images/test'

# 4. 结果保存目录
SAVE_DIR = PROJECT_ROOT / 'eval_results_test'
SAVE_DIR.mkdir(parents=True, exist_ok=True)


# ===============================================================

class Logger(object):
    """将控制台输出同时保存到 txt 文件"""

    def __init__(self, filename='default.log'):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self): pass


def calculate_f1(precision, recall):
    """计算 F1 Score"""
    return 2 * (precision * recall) / (precision + recall + 1e-6)


def natural_sort_key(path):
    """
    🌟 核心修复：实现自然排序 (Natural Sort)
    将文件名拆分为 [非数字, 数字, 非数字...]，让 '2.png' 排在 '10.png' 前面
    """
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', path.name)]


def main():
    # 1. 设置日志保存路径
    report_path = SAVE_DIR / 'evaluation_report_test.txt'
    sys.stdout = Logger(str(report_path))

    print(f"📄 测试集评估报告将保存到: {report_path}")
    print(f"🔄 正在加载模型: {MODEL_PATH} ...")

    if not MODEL_PATH.exists():
        print(f"❌ 错误：找不到模型文件！")
        return

    model = YOLO(MODEL_PATH)

    # ---------------------------------------------------------
    # 2. 获取图片列表并进行"自然排序"
    # ---------------------------------------------------------
    image_files = list(TEST_IMAGES_DIR.glob('*.png')) + list(TEST_IMAGES_DIR.glob('*.jpg'))

    # 🌟 关键步骤：按数字大小排序 (1, 2, ... 10)
    image_files.sort(key=natural_sort_key)

    if not image_files:
        print(f"❌ 错误: 在 {TEST_IMAGES_DIR} 下没有找到图片！")
        return

    print(f"✅ 已加载 {len(image_files)} 张测试图片，并已按数字顺序排序。")

    # ---------------------------------------------------------
    # 3. 定量评估 (Metrics)
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("📊 阶段 1: 测试集详细指标 (Test Metrics)")
    print("=" * 60)
    try:
        # split='test' 告诉 YOLO 去找 yaml 配置里的 test: 路径
        metrics = model.val(data=str(CONFIG_PATH), split='test', plots=True, device=0)

        # 提取核心指标
        mean_p = metrics.seg.mp
        mean_r = metrics.seg.mr
        map50 = metrics.seg.map50
        f1 = calculate_f1(mean_p, mean_r)

        print("\n" + "*" * 40)
        print(f"🏆 测试集最终成绩:")
        print(f"   - mAP@50    : {map50:.4f}")
        print(f"   - Precision : {mean_p:.4f}")
        print(f"   - Recall    : {mean_r:.4f}")
        print(f"   - F1 Score  : {f1:.4f}")
        print("*" * 40 + "\n")
    except Exception as e:
        print(f"⚠️ 无法计算指标 (可能是缺少 test.json 标签): {e}")

    # ---------------------------------------------------------
    # 4. 速度测试 (Speed Test)
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("⏱️ 阶段 2: 推理速度测试")
    print("=" * 60)

    # 取前50张测速
    speed_files = image_files[:50] if len(image_files) > 50 else image_files
    model.predict(str(speed_files[0]), verbose=False)  # 预热

    start_time = time.time()
    for img in speed_files:
        model.predict(str(img), verbose=False)

    avg_ms = ((time.time() - start_time) / len(speed_files)) * 1000
    print(f"⚡ 平均耗时: {avg_ms:.2f} ms/张")

    # ---------------------------------------------------------
    # 5. 可视化保存 (Visualizing Top 10)
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("🎨 阶段 3: 生成可视化样本 (自然排序前 10 张)")
    print("=" * 60)

    # 🌟 取排序后的前 10 张 (即 1.png 到 10.png)
    viz_files = image_files[:10]

    for i, img_path in enumerate(viz_files):
        # save=True: 保存图片
        # conf=0.25: 过滤低置信度
        # line_width=2: 边框粗细
        results = model.predict(str(img_path), save=True, project=str(SAVE_DIR),
                                name='vis_test', exist_ok=True, conf=0.25, line_width=2)

        print(f"   [{i + 1}/10] 已保存: {img_path.name}")

    print(f"\n🎉 全部完成！结果已保存至: {SAVE_DIR}")


if __name__ == '__main__':
    main()