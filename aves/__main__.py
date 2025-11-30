"""猪语音情绪分类主程序（含损失曲线、混淆矩阵、特征散点图）"""
import argparse
import logging
import os
from pathlib import Path
import torch
import torch.optim as optim
from datetime import datetime
from typing import Union, Optional, List, Dict, Tuple
import numpy as np

# 可视化相关导入
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.manifold import TSNE  # 新增：t-SNE降维

from .aves import load_config, AVESClassifier, load_feature_extractor
from .utils import (
    load_audio, parse_audio_file_paths, save_embedding,
    parse_layers_argument, DEFAULT_DEVICE, create_data_loaders,
    train_one_epoch, validate
)

# 设置 matplotlib 支持英文，优化图表样式
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-whitegrid')

# 定义7个类别的颜色和标记（避免重复，便于区分）
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']
MARKERS = ['o', 's', '^', 'D', 'v', '<', '>']

# 日志配置
def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    return logging.getLogger("aves")

logger = setup_logging()
MAX_LAYERS = 24

# -------------------------- 可视化工具函数 --------------------------
def plot_loss_curve(train_losses: List[float], val_losses: List[float], save_path: str):
    """绘制训练/验证损失曲线（英文标注）"""
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, 'b-', linewidth=2, label='Train Loss')
    plt.plot(epochs, val_losses, 'r-', linewidth=2, label='Validation Loss')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training and Validation Loss Curve', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Loss curve saved to {save_path}")

def plot_acc_curve(train_accs: List[float], val_accs: List[float], save_path: str):
    """绘制训练/验证准确率曲线（英文标注）"""
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_accs) + 1)
    plt.plot(epochs, train_accs, 'g-', linewidth=2, label='Train Accuracy')
    plt.plot(epochs, val_accs, 'orange', linewidth=2, label='Validation Accuracy')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Training and Validation Accuracy Curve', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Accuracy curve saved to {save_path}")

def plot_confusion_matrix(y_true: List[int], y_pred: List[int], class_names: List[str], save_path: str):
    """绘制混淆矩阵（英文标注）"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        annot_kws={'fontsize': 8}
    )
    plt.xlabel('Predicted Class', fontsize=12)
    plt.ylabel('True Class', fontsize=12)
    plt.title('Confusion Matrix (Validation Set)', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")

def generate_classification_report(y_true: List[int], y_pred: List[int], class_names: List[str], save_path: str):
    """生成分类报告（英文，含 Precision/Recall/F1）"""
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=False
    )
    # 保存为文本文件
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(f"Classification Report (Validation Set)\n")
        f.write(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*80 + "\n")
        f.write(report)

    # 计算宏观/微观指标并打印
    macro_precision = precision_score(y_true, y_pred, average='macro')
    macro_recall = recall_score(y_true, y_pred, average='macro')
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    micro_precision = precision_score(y_true, y_pred, average='micro')
    micro_recall = recall_score(y_true, y_pred, average='micro')
    micro_f1 = f1_score(y_true, y_pred, average='micro')

    logger.info("\n" + "="*80)
    logger.info("Classification Metrics Summary (Validation Set)")
    logger.info("="*80)
    logger.info(f"Macro Precision: {macro_precision:.4f}")
    logger.info(f"Macro Recall:    {macro_recall:.4f}")
    logger.info(f"Macro F1-Score:  {macro_f1:.4f}")
    logger.info(f"Micro Precision: {micro_precision:.4f}")
    logger.info(f"Micro Recall:    {micro_recall:.4f}")
    logger.info(f"Micro F1-Score:  {micro_f1:.4f}")
    logger.info("="*80 + "\n")

    logger.info(f"Classification report saved to {save_path}")

def plot_feature_scatter(
    features: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    save_path: str,
    sample_size: int = 1000  # 采样数量（避免点太多导致图表拥挤）
):
    """绘制特征嵌入散点图（t-SNE降维，英文标注）"""
    logger.info(f"Generating feature scatter plot (t-SNE dim reduction)...")

    # 采样（如果样本数超过sample_size，随机采样避免拥挤）
    if len(features) > sample_size:
        indices = np.random.choice(len(features), size=sample_size, replace=False)
        features = features[indices]
        labels = labels[indices]

    # t-SNE降维（2维）
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, learning_rate=200)
    features_2d = tsne.fit_transform(features)

    # 绘制散点图
    plt.figure(figsize=(12, 10))
    for idx, class_name in enumerate(class_names):
        # 筛选当前类别的特征和标签
        mask = labels == idx
        plt.scatter(
            features_2d[mask, 0],
            features_2d[mask, 1],
            c=COLORS[idx],
            marker=MARKERS[idx],
            label=class_name,
            alpha=0.7,  # 透明度（避免重叠）
            s=50,  # 点大小
            edgecolors='black',  # 点边框（增强区分度）
            linewidth=0.5
        )

    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.title('Feature Embedding Scatter Plot (t-SNE Reduction, Validation Set)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10, loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Feature scatter plot saved to {save_path}")

# -------------------------- 训练命令逻辑 --------------------------
def train_command(args):
    """训练命令（含完整可视化：损失/准确率/混淆矩阵/特征散点图）"""
    # 加载配置
    logger.info(f"Loading config: {args.config_path}")
    config = load_config(args.config_path)
    # 必要参数校验
    required = ["num_classes", "class_names", "data_dir"]
    for key in required:
        if key not in config:
            raise ValueError(f"Config missing required key: {key}")

    # 解析配置
    num_classes = config["num_classes"]
    class_names = config["class_names"]
    data_dir = config["data_dir"]
    batch_size = config.get("batch_size", 32)
    epochs = config.get("epochs", 70)
    lr = config.get("learning_rate", 1e-4)
    weight_decay = config.get("weight_decay", 1e-5)
    train_val_split = config.get("train_val_split", 0.8)
    max_duration = config.get("audio_max_duration", 1.0)
    device = args.device if torch.cuda.is_available() else "cpu"
    logger.info(f"Training config: device={device}, classes={num_classes}, epochs={epochs}, batch_size={batch_size}")

    # 创建数据加载器
    train_loader, val_loader = create_data_loaders(
        data_dir=data_dir,
        class_names=class_names,
        batch_size=batch_size,
        train_val_split=train_val_split,
        max_duration=max_duration,
        shuffle=True
    )

    # 初始化模型
    logger.info("Initializing classifier...")
    model = AVESClassifier(
        config_path=args.config_path,
        num_classes=num_classes,
        model_path=args.pretrained_model_path,
        freeze_feature_extractor=args.freeze_extractor,
        device=device
    ).to(device)

    # 优化器和调度器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        eps=1e-8
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=5, factor=0.5,
        verbose=True, min_lr=1e-6
    )

    # 记录训练过程数据（用于可视化）
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []

    # 训练主循环
    best_val_acc = 0.0
    output_path = Path(args.output_model_path)
    output_path.parent.mkdir(exist_ok=True)
    logger.info("="*60)
    logger.info(f"Start training at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("="*60)

    for epoch in range(epochs):
        epoch_num = epoch + 1
        logger.info(f"\nEpoch {epoch_num:2d}/{epochs} | " + "-"*40)

        # 训练
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        logger.info(f"Train | Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # 验证
        val_loss, val_acc = validate(model, val_loader, device)
        logger.info(f"Val   | Loss: {val_loss:.4f} | Acc: {val_acc:.4f}")
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        # 学习率调度
        scheduler.step(val_acc)

        # 保存最优模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch_num,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_acc": best_val_acc,
                "config": config,
                "train_losses": train_losses,
                "train_accs": train_accs,
                "val_losses": val_losses,
                "val_accs": val_accs
            }, output_path)
            logger.info(f"✅ Saved best model (val_acc={best_val_acc:.4f}) to {output_path}")

    # 训练结束：生成可视化图表
    logger.info("\n" + "="*60)
    logger.info("Generating training visualization reports...")
    logger.info("="*60)

    # 创建可视化目录
    vis_dir = Path("./visualization")
    vis_dir.mkdir(exist_ok=True)

    # 1. 绘制损失曲线
    plot_loss_curve(
        train_losses, val_losses,
        save_path=str(vis_dir / "loss_curve.png")
    )

    # 2. 绘制准确率曲线
    plot_acc_curve(
        train_accs, val_accs,
        save_path=str(vis_dir / "accuracy_curve.png")
    )

    # 3. 提取验证集特征、真实标签、预测标签（用于后续可视化）
    logger.info("Extracting validation set features and predictions...")
    model.eval()
    all_features = []  # 用于散点图：模型提取的高维特征
    all_y_true = []    # 真实标签
    all_y_pred = []    # 预测标签

    with torch.no_grad():
        for audio, labels in val_loader:
            audio = audio.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # 提取特征（CNN输出的256维特征）
            features = model.feature_extractor(audio)  # (batch, 256)
            all_features.extend(features.cpu().numpy())

            # 预测标签
            _, logits = model(audio, labels)
            preds = torch.argmax(logits, dim=1)
            all_y_true.extend(labels.cpu().numpy().tolist())
            all_y_pred.extend(preds.cpu().numpy().tolist())

    # 转换为numpy数组
    all_features = np.array(all_features)
    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)

    # 4. 绘制混淆矩阵
    plot_confusion_matrix(
        all_y_true, all_y_pred, class_names,
        save_path=str(vis_dir / "confusion_matrix.png")
    )

    # 5. 生成分类报告
    generate_classification_report(
        all_y_true, all_y_pred, class_names,
        save_path=str(vis_dir / "classification_report.txt")
    )

    # 6. 绘制特征嵌入散点图（新增）
    plot_feature_scatter(
        features=all_features,
        labels=all_y_true,  # 用真实标签着色
        class_names=class_names,
        save_path=str(vis_dir / "feature_scatter_plot.png"),
        sample_size=2000  # 采样2000个点（可调整，越大越清晰但耗时）
    )

    # 训练结束总结
    logger.info("="*60)
    logger.info(f"Training finished! Best val acc: {best_val_acc:.4f}")
    logger.info(f"Model saved to: {output_path}")
    logger.info(f"Visualization reports saved to: {vis_dir}")
    logger.info("- loss_curve.png: 训练/验证损失曲线")
    logger.info("- accuracy_curve.png: 训练/验证准确率曲线")
    logger.info("- confusion_matrix.png: 混淆矩阵")
    logger.info("- classification_report.txt: 分类指标报告")
    logger.info("- feature_scatter_plot.png: 特征嵌入散点图（t-SNE降维）")
    logger.info("="*60)


def predict_command(args):
    """推理命令（保持不变）"""
    device = args.device if torch.cuda.is_available() else "cpu"
    logger.info(f"Inference device: {device}")

    # 加载模型和配置
    logger.info(f"Loading model: {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=device)
    config = checkpoint.get("config", load_config(args.config_path))
    num_classes = config.get("num_classes", 7)
    class_names = config.get("class_names", [f"class_{i}" for i in range(num_classes)])

    # 初始化模型
    model = AVESClassifier(
        config_path=args.config_path,
        num_classes=num_classes,
        device=device
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()
    logger.info("Model loaded and set to eval mode")

    # 加载音频文件
    if args.audio_paths:
        audio_files = [Path(p.strip('"')) for p in args.audio_paths]
    elif args.path_to_audio_dir:
        audio_files = parse_audio_file_paths(args.path_to_audio_dir, args.audio_file_extension)
    else:
        raise ValueError("Must provide --audio_paths or --path_to_audio_dir")

    audio_files = [f for f in audio_files if f.exists()]
    if not audio_files:
        raise ValueError("No valid audio files found")
    logger.info(f"Found {len(audio_files)} audio files to process")

    # 处理音频
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    for idx, audio_file in enumerate(audio_files, 1):
        logger.info(f"\nProcessing {idx}/{len(audio_files)}: {audio_file.name}")
        try:
            audio = load_audio(audio_file, mono=args.mono, mono_avg=args.mono_avg)
            pred_class, confidence = model.predict(audio, class_names)
            logger.info(f"Prediction: {pred_class} (confidence: {confidence:.4f})")

            # 保存结果
            result_path = output_dir / f"{audio_file.stem}_prediction.txt"
            with open(result_path, "w", encoding="utf-8") as f:
                f.write(f"Audio path: {audio_file}\n")
                f.write(f"Predicted class: {pred_class}\n")
                f.write(f"Confidence: {confidence:.4f}\n")
                f.write(f"Processing time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        except Exception as e:
            logger.error(f"Failed to process {audio_file.name}: {str(e)}", exc_info=True)
            continue

    logger.info(f"\nInference finished! Results saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Pig Emotion Classification Tool (Full Visualization)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 训练子命令
    train_parser = subparsers.add_parser("train", help="Train the classification model (with full visualization)")
    train_parser.add_argument("--config_path", type=str, required=True, help="Path to config JSON file")
    train_parser.add_argument("--pretrained_model_path", type=str, default=None, help="Path to pretrained feature extractor (optional)")
    train_parser.add_argument("--output_model_path", type=str, default="trained_pig_model.pt", help="Path to save trained model")
    train_parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Training device")
    train_parser.add_argument("--freeze_extractor", action="store_true", default=True, help="Freeze feature extractor (default: True)")
    train_parser.add_argument("--no_freeze_extractor", action="store_false", dest="freeze_extractor", help="Unfreeze feature extractor")

    # 推理子命令
    predict_parser = subparsers.add_parser("predict", help="Infer emotion from audio files")
    predict_parser.add_argument("--config_path", type=str, required=True, help="Path to config JSON file")
    predict_parser.add_argument("--model_path", type=str, required=True, help="Path to trained model (.pt)")
    predict_parser.add_argument("--audio_paths", type=str, nargs="+", default=None, help="Path to single/multiple audio files")
    predict_parser.add_argument("--path_to_audio_dir", type=str, default=None, help="Directory containing audio files")
    predict_parser.add_argument("--audio_file_extension", type=str, default=None, help="Filter by audio extension (e.g., wav)")
    predict_parser.add_argument("--output_dir", type=str, default="./predict_results", help="Directory to save predictions")
    predict_parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Inference device")
    predict_parser.add_argument("--mono", action="store_true", default=True, help="Convert audio to mono (default: True)")
    predict_parser.add_argument("--no_mono", action="store_false", dest="mono", help="Keep original channels")
    predict_parser.add_argument("--mono_avg", action="store_true", default=False, help="Average channels when converting to mono")

    args = parser.parse_args()
    if args.command == "train":
        train_command(args)
    elif args.command == "predict":
        predict_command(args)


if __name__ == "__main__":
    main()