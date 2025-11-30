"""工具函数（适配 CNN 模型）"""
import os
import logging
from typing import Literal, Tuple, List, Dict, Optional, Union
from pathlib import Path

import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader, random_split
from torchaudio.transforms import Resample

logger = logging.getLogger("aves")
TARGET_SR = 16000
DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_AUDIO_DURATION = 1.0
MAX_SAMPLES = int(TARGET_SR * MAX_AUDIO_DURATION)  # 16000 个采样点


class PigEmotionDataset(Dataset):
    """猪情绪数据集（适配 CNN 输入）"""
    def __init__(
        self,
        data_dir: Union[str, Path],
        class_names: List[str],
        max_duration: float = MAX_AUDIO_DURATION,
        target_sr: int = TARGET_SR
    ):
        self.data_dir = Path(data_dir).resolve()
        self.class_names = class_names
        self.class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}
        self.max_duration = max_duration
        self.target_sr = target_sr
        self.max_samples = int(target_sr * max_duration)
        self.audio_paths, self.labels = self._scan_dataset()

        if len(self.audio_paths) == 0:
            raise RuntimeError(f"No audio files found in {self.data_dir}")
        logger.info(f"Dataset loaded: {len(self.audio_paths)} files | {len(class_names)} classes")

    def _scan_dataset(self) -> Tuple[List[Path], List[int]]:
        audio_paths = []
        labels = []
        for cls in self.class_names:
            cls_dir = self.data_dir / cls
            if not cls_dir.exists():
                logger.warning(f"Class directory {cls_dir} not found, skipping")
                continue
            # 只读取wav文件
            files = list(cls_dir.rglob("*.wav")) + list(cls_dir.rglob("*.WAV"))
            if files:
                logger.info(f"Class {cls}: {len(files)} .wav files")
                audio_paths.extend(files)
                labels.extend([self.class_to_idx[cls]] * len(files))
        return audio_paths, labels

    def __len__(self) -> int:
        return len(self.audio_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        audio_path = self.audio_paths[idx]
        label = self.labels[idx]
        audio = self._load_and_preprocess(audio_path)
        return audio, label

    def _load_and_preprocess(self, audio_path: Path) -> torch.Tensor:
        try:
            # 加载音频（强制单通道）
            waveform, sr = torchaudio.load(audio_path, normalize=True)
            # 转单通道
            if waveform.ndim > 1:
                waveform = waveform.mean(dim=0, keepdim=False)  # (channels, samples) → (samples)
            # 重采样到 16kHz
            if sr != self.target_sr:
                resampler = Resample(orig_freq=sr, new_freq=self.target_sr)
                waveform = resampler(waveform)
            # 截取/补零到 16000 个采样点（1秒）
            waveform = waveform[:self.max_samples]
            if len(waveform) < self.max_samples:
                waveform = torch.nn.functional.pad(waveform, (0, self.max_samples - len(waveform)))
            # 确保形状为 (16000,)
            return waveform.to(torch.float32)
        except Exception as e:
            logger.error(f"Failed to load {audio_path}: {str(e)}")
            raise RuntimeError(f"Invalid audio file: {audio_path}") from e


def create_data_loaders(
    data_dir: Union[str, Path],
    class_names: List[str],
    batch_size: int = 32,
    train_val_split: float = 0.8,
    max_duration: float = MAX_AUDIO_DURATION,
    shuffle: bool = True,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader]:
    """创建训练/验证数据加载器"""
    dataset = PigEmotionDataset(
        data_dir=data_dir,
        class_names=class_names,
        max_duration=max_duration
    )
    # 划分数据集
    train_size = int(train_val_split * len(dataset))
    val_size = len(dataset) - train_size
    if val_size == 0:
        train_size -= 1
        val_size = 1
        logger.warning(f"Val set too small, forced split: train={train_size}, val={val_size}")

    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    # 创建DataLoader（CPU训练时num_workers=0，避免多线程错误）
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers if DEFAULT_DEVICE == "cuda" else 0,
        pin_memory=True if DEFAULT_DEVICE == "cuda" else False,
        drop_last=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers if DEFAULT_DEVICE == "cuda" else 0,
        pin_memory=True if DEFAULT_DEVICE == "cuda" else False,
        drop_last=False
    )
    logger.info(f"DataLoaders created: train={len(train_loader)} batches, val={len(val_loader)} batches")
    return train_loader, val_loader


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str = DEFAULT_DEVICE
) -> Tuple[float, float]:
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_idx, (audio, labels) in enumerate(loader):
        audio = audio.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # 前向传播
        loss, logits = model(audio, labels)
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪
        optimizer.step()

        # 统计指标
        batch_size = audio.shape[0]
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        preds = torch.argmax(logits, dim=1)
        total_correct += (preds == labels).sum().item()

        # 打印进度（每10个批次）
        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(loader):
            batch_acc = (preds == labels).sum().item() / batch_size
            logger.info(f"Batch {batch_idx+1:4d}/{len(loader)} | Loss: {loss.item():.4f} | Acc: {batch_acc:.4f}")

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str = DEFAULT_DEVICE
) -> Tuple[float, float]:
    """验证一个epoch"""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for audio, labels in loader:
            audio = audio.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            loss, logits = model(audio, labels)
            batch_size = audio.shape[0]
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            preds = torch.argmax(logits, dim=1)
            total_correct += (preds == labels).sum().item()

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


def load_audio(
    audio_file: Union[str, os.PathLike, Path],
    mono: bool = True,
    mono_avg: bool = True,
    target_sr: int = TARGET_SR
) -> torch.Tensor:
    """加载单条音频（推理用）"""
    audio_file = Path(audio_file).resolve()
    if not audio_file.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_file}")

    waveform, sr = torchaudio.load(audio_file, normalize=True)
    # 转单通道
    if mono and waveform.ndim > 1:
        if mono_avg:
            waveform = waveform.mean(dim=0, keepdim=False)
        else:
            waveform = waveform[0, :]
    # 重采样
    if sr != target_sr:
        resampler = Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
    # 截取/补零到 16000 个采样点
    waveform = waveform[:MAX_SAMPLES]
    if len(waveform) < MAX_SAMPLES:
        waveform = torch.nn.functional.pad(waveform, (0, MAX_SAMPLES - len(waveform)))
    return waveform.to(torch.float32)


def parse_audio_file_paths(
    audio_dir: Union[str, Path],
    audio_file_extension: Optional[str] = None
) -> List[Path]:
    """解析音频文件路径"""
    audio_dir = Path(audio_dir).resolve()
    if not audio_dir.exists():
        raise NotADirectoryError(f"Directory not found: {audio_dir}")

    audio_files = []
    extensions = [audio_file_extension.lower()] if audio_file_extension else ["wav", "mp3", "flac"]
    for ext in extensions:
        files = list(audio_dir.rglob(f"*.{ext}")) + list(audio_dir.rglob(f"*.{ext.upper()}"))
        audio_files.extend(files)
    audio_files = list(set(audio_files))  # 去重
    audio_files.sort()
    return audio_files


def save_embedding(
    embedding: Union[torch.Tensor, List[torch.Tensor]],
    output_path: Union[str, Path],
    save_as: Literal["pt", "npy"] = "npy"
) -> None:
    """保存特征嵌入"""
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(exist_ok=True, parents=True)

    if save_as == "pt":
        torch.save(embedding, f"{output_path}.pt")
    elif save_as == "npy":
        if isinstance(embedding, list):
            np_embedding = [e.cpu().numpy() for e in embedding]
        else:
            np_embedding = embedding.cpu().numpy()
        np.save(output_path, np_embedding)
    else:
        raise ValueError(f"Unsupported format: {save_as}")
    logger.info(f"Embedding saved to {output_path}.{save_as}")


def parse_layers_argument(layers: str, max_layers: int = 24) -> Union[List[int], int, None]:
    """解析层参数（兼容原有接口）"""
    layers = layers.strip().lower()
    if layers == "all":
        return None
    try:
        return int(layers)
    except:
        if "-" in layers:
            start, end = layers.split("-")
            return list(range(int(start), int(end) + 1))
        elif "," in layers:
            return [int(l.strip()) for l in layers.split(",")]
        else:
            raise ValueError(f"Invalid layers format: {layers}")