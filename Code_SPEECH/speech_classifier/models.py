"""Model registry and reusable speech classification architectures."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FeatureConfig, ModelConfig
from .features import SpectrogramFrontend


@dataclass(frozen=True)
class ModelSpec:
    name: str
    feature: str
    family: str
    bidirectional: bool = False


MODEL_SPECS: Dict[str, ModelSpec] = {
    "mfcc-cnn": ModelSpec("mfcc-cnn", "mfcc", "cnn"),
    "mel-cnn": ModelSpec("mel-cnn", "mel", "cnn"),
    "logmel-cnn": ModelSpec("logmel-cnn", "logmel", "cnn"),
    "mfcc-cnn-lstm": ModelSpec("mfcc-cnn-lstm", "mfcc", "cnn_lstm"),
    "mel-cnn-lstm": ModelSpec("mel-cnn-lstm", "mel", "cnn_lstm"),
    "logmel-cnn-lstm": ModelSpec("logmel-cnn-lstm", "logmel", "cnn_lstm"),
    "mfcc-cnn-bilstm": ModelSpec("mfcc-cnn-bilstm", "mfcc", "cnn_lstm", True),
    "mel-cnn-bilstm": ModelSpec("mel-cnn-bilstm", "mel", "cnn_lstm", True),
    "logmel-cnn-bilstm": ModelSpec("logmel-cnn-bilstm", "logmel", "cnn_lstm", True),
    "mel-lstm": ModelSpec("mel-lstm", "mel", "lstm"),
    "logmel-lstm": ModelSpec("logmel-lstm", "logmel", "lstm"),
    "logmel-cnn-transformer": ModelSpec("logmel-cnn-transformer", "logmel", "transformer"),
    "wav2vec2-bilstm": ModelSpec("wav2vec2-bilstm", "wav2vec2", "ssl", True),
    "hubert-bilstm": ModelSpec("hubert-bilstm", "hubert", "ssl", True),
    "wavlm-bilstm": ModelSpec("wavlm-bilstm", "wavlm", "ssl", True),
}

_DEFAULT_PRETRAINED = {
    "wav2vec2": "facebook/wav2vec2-base",
    "hubert": "facebook/hubert-base-ls960",
    "wavlm": "microsoft/wavlm-base",
}
_NORMALIZE_WAVEFORM = {"wav2vec2": True, "hubert": False, "wavlm": False}


def _normalize_name(name: str) -> str:
    return "-".join(name.strip().lower().replace("_", "-").split())


_MODEL_ALIASES = {}
for _name in MODEL_SPECS:
    _MODEL_ALIASES[_name] = _name
    _MODEL_ALIASES[_name.replace("-", "")] = _name
    if _name.startswith("mel-"):
        _MODEL_ALIASES["mel-spectrogram-" + _name[len("mel-") :]] = _name
    elif _name.startswith("logmel-"):
        suffix = _name[len("logmel-") :]
        _MODEL_ALIASES["log-mel-" + suffix] = _name
        _MODEL_ALIASES["log-mel-spectrogram-" + suffix] = _name


def canonical_model_name(name: str) -> str:
    """Resolve a registry key or a readable architecture name to its key."""
    normalized = _normalize_name(name)
    try:
        return _MODEL_ALIASES[normalized]
    except KeyError as error:
        supported = ", ".join(MODEL_SPECS)
        raise ValueError(f"Unknown model '{name}'. Choose one of: {supported}") from error


def _conv_block(in_channels: int, out_channels: int, pool, dropout: float = 0.0):
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if pool is not None:
        layers.append(nn.MaxPool2d(pool))
    if dropout:
        layers.append(nn.Dropout2d(dropout))
    return layers


class CNNClassifier(nn.Module):
    """Four-block CNN with global pooling, matching the standalone CNN scripts."""

    def __init__(self, frontend: SpectrogramFrontend, num_classes: int):
        super().__init__()
        self.frontend = frontend
        channels = frontend.output_channels
        blocks = []
        blocks += _conv_block(channels, 32, 2)
        blocks += _conv_block(32, 64, 2, 0.1)
        blocks += _conv_block(64, 128, None, 0.15)
        blocks += _conv_block(128, 128, None, 0.2)
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4), nn.Linear(128, 64), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(64, num_classes),
        )

    def forward(self, waveform):
        x = self.frontend(waveform)
        return self.classifier(self.pool(self.features(x)))


class CNNRecurrentClassifier(nn.Module):
    """CNN over local spectrogram patterns followed by an LSTM/BiLSTM head."""

    def __init__(
        self,
        frontend: SpectrogramFrontend,
        num_classes: int,
        hidden: int,
        layers: int,
        dropout: float,
        bidirectional: bool,
    ):
        super().__init__()
        self.frontend = frontend
        blocks = []
        blocks += _conv_block(frontend.output_channels, 32, 2)
        blocks += _conv_block(32, 64, 2, 0.1)
        blocks += _conv_block(64, 128, (2, 1), 0.15)
        self.cnn = nn.Sequential(*blocks)
        cnn_frequency = frontend.frequency_bins // 8
        self.lstm = nn.LSTM(
            input_size=128 * cnn_frequency,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        output_size = hidden * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(output_size * 2, 64), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(64, num_classes),
        )

    def forward(self, waveform):
        x = self.cnn(self.frontend(waveform))
        batch, channels, frequency, frames = x.shape
        x = x.permute(0, 3, 1, 2).reshape(batch, frames, channels * frequency)
        x, _ = self.lstm(x)
        x = torch.cat((x.mean(dim=1), x.max(dim=1).values), dim=1)
        return self.classifier(x)


class SpectrogramLSTMClassifier(nn.Module):
    """LSTM applied directly to mel bins at each frame, without a CNN stage."""

    def __init__(self, frontend: SpectrogramFrontend, num_classes: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.frontend = frontend
        self.lstm = nn.LSTM(
            input_size=frontend.frequency_bins,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=False,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(hidden * 2, 64), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(64, num_classes),
        )

    def forward(self, waveform):
        x = self.frontend(waveform).squeeze(1).transpose(1, 2)
        x, _ = self.lstm(x)
        x = torch.cat((x.mean(dim=1), x.max(dim=1).values), dim=1)
        return self.classifier(x)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, dimension: int, max_tokens: int):
        super().__init__()
        position = torch.arange(max_tokens, dtype=torch.float32).unsqueeze(1)
        scale = torch.exp(torch.arange(0, dimension, 2, dtype=torch.float32) * (-torch.log(torch.tensor(10_000.0)) / dimension))
        encoding = torch.zeros(max_tokens, dimension)
        encoding[:, 0::2] = torch.sin(position * scale)
        encoding[:, 1::2] = torch.cos(position * scale[: encoding[:, 1::2].shape[1]])
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, x):
        if x.size(1) > self.encoding.size(1):
            raise ValueError(
                f"Sequence has {x.size(1)} tokens but positional encoding supports "
                f"{self.encoding.size(1)}; increase --transformer-max-tokens"
            )
        return x + self.encoding[:, : x.size(1)]


class CNNTransformerClassifier(nn.Module):
    """Log-mel CNN tokens followed by a Transformer encoder and CLS pooling."""

    def __init__(self, frontend: SpectrogramFrontend, num_classes: int, config: ModelConfig):
        super().__init__()
        if config.transformer_dim % config.transformer_heads:
            raise ValueError("transformer_dim must be divisible by transformer_heads")
        blocks = []
        blocks += _conv_block(frontend.output_channels, 32, 2)
        blocks += _conv_block(32, 64, 2, 0.1)
        blocks += _conv_block(64, 128, (2, 1), 0.15)
        self.frontend = frontend
        self.cnn = nn.Sequential(*blocks)
        token_width = 128 * (frontend.frequency_bins // 8)
        self.projection = nn.Sequential(
            nn.LayerNorm(token_width),
            nn.Linear(token_width, config.transformer_dim),
            nn.Dropout(config.transformer_dropout),
        )
        self.position = SinusoidalPositionalEncoding(config.transformer_dim, config.transformer_max_tokens)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.transformer_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=config.transformer_dim,
            nhead=config.transformer_heads,
            dim_feedforward=config.transformer_ff_dim,
            dropout=config.transformer_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=config.transformer_layers, norm=nn.LayerNorm(config.transformer_dim),
            enable_nested_tensor=False,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(config.transformer_dim * 2, 64), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(64, num_classes),
        )

    def forward(self, waveform):
        x = self.cnn(self.frontend(waveform))
        batch, channels, frequency, frames = x.shape
        x = x.permute(0, 3, 1, 2).reshape(batch, frames, channels * frequency)
        x = self.position(self.projection(x))
        cls = self.cls_token.expand(batch, -1, -1)
        x = self.transformer(torch.cat((cls, x), dim=1))
        pooled = torch.cat((x[:, 0], x[:, 1:].mean(dim=1)), dim=1)
        return self.classifier(pooled)


class SSLFrontend(nn.Module):
    """Hugging Face speech encoder with a trainable weighted hidden-layer sum."""

    def __init__(self, feature_type: str, config: ModelConfig):
        super().__init__()
        try:
            from transformers import AutoModel
        except ImportError as error:
            raise RuntimeError(
                "Pretrained architectures require Hugging Face Transformers. "
                "Install it with: pip install transformers"
            ) from error
        self.feature_type = feature_type
        self.freeze_backbone = config.freeze_backbone
        model_name = config.pretrained_model or _DEFAULT_PRETRAINED[feature_type]
        try:
            self.backbone = AutoModel.from_pretrained(model_name, layerdrop=0.0)
        except Exception as error:
            raise RuntimeError(f"Could not load pretrained model '{model_name}': {error}") from error

        self.hidden_size = self.backbone.config.hidden_size
        layer_count = getattr(self.backbone.config, "num_hidden_layers", None)
        if layer_count is None:
            raise ValueError(f"Pretrained model '{model_name}' does not expose num_hidden_layers")
        self.layer_weights = nn.Parameter(torch.zeros(layer_count + 1))
        self.norm = nn.LayerNorm(self.hidden_size)
        if self.freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
        elif hasattr(self.backbone, "freeze_feature_encoder"):
            self.backbone.freeze_feature_encoder()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, waveform):
        if _NORMALIZE_WAVEFORM[self.feature_type]:
            waveform = (waveform - waveform.mean(dim=1, keepdim=True)) / (
                waveform.std(dim=1, keepdim=True) + 1e-7
            )
        context = torch.no_grad() if self.freeze_backbone else nullcontext()
        with context:
            output = self.backbone(waveform, output_hidden_states=True)
        hidden_states = output.hidden_states
        if hidden_states is None:
            raise RuntimeError("The pretrained encoder did not return hidden states")
        if len(hidden_states) != self.layer_weights.numel():
            raise RuntimeError(
                f"Expected {self.layer_weights.numel()} hidden states, got {len(hidden_states)}"
            )
        weights = F.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        features = (weights * torch.stack(hidden_states, dim=0)).sum(dim=0)
        return self.norm(features)


class SSLBiLSTMClassifier(nn.Module):
    def __init__(self, frontend: SSLFrontend, num_classes: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.frontend = frontend
        self.input_dropout = nn.Dropout(0.2)
        self.lstm = nn.LSTM(
            input_size=frontend.hidden_size,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(hidden * 4, 64), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(64, num_classes),
        )

    def forward(self, waveform):
        x = self.input_dropout(self.frontend(waveform))
        x, _ = self.lstm(x)
        x = torch.cat((x.mean(dim=1), x.max(dim=1).values), dim=1)
        return self.classifier(x)


def build_model(
    name: str,
    num_classes: int,
    feature_config: Optional[FeatureConfig] = None,
    model_config: Optional[ModelConfig] = None,
) -> nn.Module:
    """Build one of the 15 registered architectures."""
    key = canonical_model_name(name)
    feature_config = feature_config or FeatureConfig()
    model_config = model_config or ModelConfig()
    spec = MODEL_SPECS[key]

    if spec.family == "ssl":
        frontend = SSLFrontend(spec.feature, model_config)
        return SSLBiLSTMClassifier(
            frontend, num_classes, model_config.lstm_hidden,
            model_config.lstm_layers, model_config.lstm_dropout,
        )

    frequency_bins = feature_config.n_mfcc if spec.feature == "mfcc" else feature_config.n_mels
    min_frequency_bins = 8 if spec.family in {"cnn_lstm", "transformer"} else 4
    if spec.family in {"cnn", "cnn_lstm", "transformer"} and frequency_bins < min_frequency_bins:
        raise ValueError(f"{key} requires at least {min_frequency_bins} feature bins")
    feature_config.mfcc_deltas = spec.feature == "mfcc" and spec.family == "cnn_lstm"
    if spec.feature == "mfcc":
        feature_config.freq_mask_width = 4 if spec.family == "cnn_lstm" else 8
    frontend = SpectrogramFrontend(spec.feature, feature_config)
    if spec.family == "cnn":
        return CNNClassifier(frontend, num_classes)
    if spec.family == "cnn_lstm":
        return CNNRecurrentClassifier(
            frontend, num_classes, model_config.lstm_hidden, model_config.lstm_layers,
            model_config.lstm_dropout, spec.bidirectional,
        )
    if spec.family == "lstm":
        return SpectrogramLSTMClassifier(
            frontend, num_classes, model_config.lstm_hidden, model_config.lstm_layers,
            model_config.lstm_dropout,
        )
    if spec.family == "transformer":
        return CNNTransformerClassifier(frontend, num_classes, model_config)
    raise AssertionError(f"Unhandled model family: {spec.family}")

