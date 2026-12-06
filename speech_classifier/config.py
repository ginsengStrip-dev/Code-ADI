"""Configuration shared by audio front ends, models, and the CLI."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class FeatureConfig:
    sample_rate: int = 16_000
    n_mfcc: int = 40
    n_mels: int = 64
    n_fft: int = 512
    hop_length: int = 160
    f_min: float = 20.0
    f_max: Optional[float] = None
    top_db: float = 80.0
    mel_power: float = 2.0
    mfcc_deltas: bool = False
    spec_augment: bool = True
    freq_mask_width: int = 10
    time_mask_width: int = 20

    def __post_init__(self):
        if self.f_max is None:
            self.f_max = self.sample_rate / 2
        if self.sample_rate <= 0 or self.n_fft <= 0 or self.hop_length <= 0:
            raise ValueError("sample_rate, n_fft, and hop_length must be positive")
        if self.n_mfcc <= 0 or self.n_mels <= 0:
            raise ValueError("n_mfcc and n_mels must be positive")
        if self.freq_mask_width < 0 or self.time_mask_width < 0:
            raise ValueError("SpecAugment mask widths cannot be negative")
        if not 0 <= self.f_min < self.f_max <= self.sample_rate / 2:
            raise ValueError("Require 0 <= f_min < f_max <= Nyquist frequency")
        if self.mel_power <= 0 or self.top_db <= 0:
            raise ValueError("mel_power and top_db must be positive")


@dataclass
class ModelConfig:
    lstm_hidden: int = 128
    lstm_layers: int = 2
    lstm_dropout: float = 0.3
    transformer_dim: int = 128
    transformer_heads: int = 4
    transformer_layers: int = 3
    transformer_ff_dim: int = 256
    transformer_dropout: float = 0.1
    transformer_max_tokens: int = 512
    pretrained_model: Optional[str] = None
    freeze_backbone: bool = True

    def __post_init__(self):
        if min(self.lstm_hidden, self.lstm_layers, self.transformer_dim,
               self.transformer_heads, self.transformer_layers,
               self.transformer_ff_dim, self.transformer_max_tokens) <= 0:
            raise ValueError("Model dimensions and layer counts must be positive")
        if self.transformer_dim % self.transformer_heads:
            raise ValueError("transformer_dim must be divisible by transformer_heads")
        for name, value in (("lstm_dropout", self.lstm_dropout),
                            ("transformer_dropout", self.transformer_dropout)):
            if not 0 <= value < 1:
                raise ValueError(f"{name} must be in [0, 1)")


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 1e-3
    backbone_learning_rate: float = 2e-5
    weight_decay: float = 1e-2
    gradient_clip: float = 1.0
    label_smoothing: float = 0.1
    early_stopping_patience: int = 8
    class_weights: bool = False
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"
    duration: float = 5.0
    waveform_augmentation: bool = True

    def __post_init__(self):
        if self.epochs <= 0 or self.batch_size <= 0 or self.duration <= 0:
            raise ValueError("epochs, batch_size, and duration must be positive")
        if self.num_workers < 0 or self.early_stopping_patience < 0:
            raise ValueError("num_workers and early_stopping_patience cannot be negative")
        if not 0 <= self.label_smoothing < 1:
            raise ValueError("label_smoothing must be in [0, 1)")
        if self.learning_rate <= 0 or self.backbone_learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning rates must be positive and weight_decay cannot be negative")
        if self.gradient_clip < 0:
            raise ValueError("gradient_clip cannot be negative")

