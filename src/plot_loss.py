import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ================= 配置 =================
# 指向你训练结果里的 csv 文件
# 请根据你实际生成的文件夹修改 (比如 yolov8l_syntax_seg 或 yolov8l_syntax_seg2)
csv_path = Path(r'D:\CODE\python\ARCADE_Project\src\ARCADE_Runs\yolov8l_syntax_seg\results.csv')
save_dir = csv_path.parent  # 图片保存在同一目录下


# =======================================

def plot_training_results():
    if not csv_path.exists():
        print(f"❌ 错误：找不到文件 {csv_path}")
        return

    # 读取数据 (YOLO的列名通常带有空格，需要去除去)
    data = pd.read_csv(csv_path)
    data.columns = [c.strip() for c in data.columns]

    epochs = data['epoch']

    # -------------------------------------------------------
    # 1. 绘制损失函数图 (Loss Curves)
    # -------------------------------------------------------
    plt.figure(figsize=(10, 6))

    # 绘制训练集的三个 Loss
    # box_loss: 检测框定位误差, seg_loss: 分割掩膜误差, cls_loss: 分类误差
    plt.plot(epochs, data['train/box_loss'], label='Train Box Loss', linewidth=2)
    plt.plot(epochs, data['train/seg_loss'], label='Train Mask Loss', linewidth=2)
    plt.plot(epochs, data['train/cls_loss'], label='Train Class Loss', linewidth=2)

    # 也可以把验证集的 Loss 画上去对比 (可选)
    # plt.plot(epochs, data['val/seg_loss'], label='Val Mask Loss', linestyle='--', alpha=0.7)

    plt.title('Training Loss Convergence', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss Value', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)

    loss_img_path = save_dir / 'report_loss_curve.png'
    plt.savefig(loss_img_path, dpi=300)
    print(f"✅ 损失函数图已保存: {loss_img_path}")
    plt.close()

    # -------------------------------------------------------
    # 2. 绘制精度变化图 (mAP Curves)
    # -------------------------------------------------------
    plt.figure(figsize=(10, 6))

    # 绘制 Mask 的 mAP
    plt.plot(epochs, data['metrics/mAP50(M)'], label='mAP@50 (Mask)', color='green', linewidth=2)
    plt.plot(epochs, data['metrics/mAP50-95(M)'], label='mAP@50-95 (Mask)', color='orange', linewidth=2)

    plt.title('Validation Accuracy (mAP) over Epochs', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('mAP Score', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)

    map_img_path = save_dir / 'report_map_curve.png'
    plt.savefig(map_img_path, dpi=300)
    print(f"✅ 精度趋势图已保存: {map_img_path}")
    plt.close()


if __name__ == '__main__':
    plot_training_results()