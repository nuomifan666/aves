"""AVES: 基于 CNN 的猪情绪分类模型（无复杂依赖）"""
import logging
import json
from pathlib import Path
from typing import List, Tuple, Union, Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("aves")
DEFAULT_DTYPE = torch.float32
TARGET_SR = 16000
MAX_AUDIO_DURATION = 1.0
MAX_SAMPLES = TARGET_SR * MAX_AUDIO_DURATION  # 16000 个采样点


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, "r", encoding="utf-8") as ff:
        obj = json.load(ff)
    return obj


class CNNFeatureExtractor(nn.Module):
    """简单可靠的 CNN 特征提取器（替换 Wav2Vec2）"""
    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.embed_dim = embed_dim
        # CNN 特征提取层
        self.conv_layers = nn.Sequential(
            # 输入: (batch, 16000) → (batch, 64, 7984)
            nn.Conv1d(1, 64, kernel_size=32, stride=2, padding=15),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4),

            # (batch, 64, 1996) → (batch, 128, 994)
            nn.Conv1d(64, 128, kernel_size=16, stride=2, padding=7),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4),

            # (batch, 128, 248) → (batch, 256, 122)
            nn.Conv1d(128, 256, kernel_size=8, stride=2, padding=3),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),

            # (batch, 256, 61) → (batch, embed_dim, 30)
            nn.Conv1d(256, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
        )
        # 全局平均池化
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor, layers: Optional[Union[List[int], int]] = -1) -> torch.Tensor:
        # 输入形状: (batch, 16000) → (batch, 1, 16000)
        x = x.unsqueeze(1)
        # CNN 特征提取
        features = self.conv_layers(x)
        # 全局平均池化 → (batch, embed_dim)
        pooled = self.global_avg_pool(features).squeeze(-1)
        return pooled  # 返回 (batch, embed_dim)


def load_feature_extractor(
    config_path: Union[str, Path],
    model_path: Optional[Union[str, Path]] = None,
    device: str = "cuda",
    for_inference: bool = True,
) -> CNNFeatureExtractor:
    """加载 CNN 特征提取器"""
    config = load_config(str(config_path))
    embed_dim = config.get("encoder", {}).get("embed_dim", 256)
    model = CNNFeatureExtractor(embed_dim=embed_dim)
    model = model.to(device)

    # 加载预训练权重（如果有）
    if model_path is not None:
        try:
            checkpoint = torch.load(str(model_path), map_location=device)
            if "feature_extractor" in checkpoint:
                model.load_state_dict(checkpoint["feature_extractor"], strict=False)
                logger.info(f"Loaded pretrained feature extractor from {model_path}")
        except Exception as e:
            logger.warning(f"Failed to load pretrained feature extractor: {str(e)}")

    if for_inference:
        model.eval()
    return model


class AVESClassifier(nn.Module):
    """情绪分类器（CNN + 全连接层）"""
    def __init__(
        self,
        config_path: Union[str, Path],
        num_classes: int,
        model_path: Optional[Union[str, Path]] = None,
        freeze_feature_extractor: bool = True,
        for_inference: bool = False,
        device: str = "cuda",
    ):
        super().__init__()
        # 加载特征提取器
        self.feature_extractor = load_feature_extractor(
            config_path, model_path, for_inference=for_inference, device=device
        )
        self.embedding_dim = self.feature_extractor.embed_dim

        # 分类头
        self.classifier_head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.embedding_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

        # 设备配置
        self.device = "cuda" if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.to(self.device)

        # 冻结特征提取器
        if freeze_feature_extractor:
            logger.info("Freezing feature extractor (CNN layers)")
            for param in self.feature_extractor.parameters():
                param.requires_grad = False

        # 损失函数
        self.loss_func = nn.CrossEntropyLoss()

    @property
    def config(self) -> dict:
        """获取配置"""
        return load_config(str(self.config_path)) if hasattr(self, "config_path") else {}

    def forward(
        self, inputs: torch.Tensor, labels: Optional[torch.Tensor] = None
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        # 特征提取
        features = self.feature_extractor(inputs)
        # 分类预测
        logits = self.classifier_head(features)

        # 计算损失
        loss = None
        if labels is not None:
            loss = self.loss_func(logits, labels.to(self.device))
        return loss, logits

    @torch.no_grad()
    def predict(
        self, inputs: torch.Tensor, class_names: List[str]
    ) -> Tuple[str, float]:
        self.eval()
        # 处理输入形状
        if inputs.ndim == 1:
            inputs = inputs.unsqueeze(0)  # (16000,) → (1, 16000)
        inputs = inputs.to(self.device).to(DEFAULT_DTYPE)

        # 预测
        _, logits = self.forward(inputs)
        confidences = torch.softmax(logits, dim=1)
        max_idx = torch.argmax(confidences, dim=1).item()

        return class_names[max_idx], round(confidences[0][max_idx].item(), 4)