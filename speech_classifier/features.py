"""Torch audio feature extraction modules used by the classifiers."""

import torch
import torch.nn as nn
import torchaudio

from .config import FeatureConfig


class SpectrogramFrontend(nn.Module):
    """Convert batched waveforms to normalized MFCC, mel, or log-mel features."""

    def __init__(self, kind: str, config: FeatureConfig):
        super().__init__()
        if kind not in {"mfcc", "mel", "logmel"}:
            raise ValueError(f"Unknown feature type: {kind}")
        self.kind = kind
        self.config = config

        if kind == "mfcc":
            self.transform = torchaudio.transforms.MFCC(
                sample_rate=config.sample_rate,
                n_mfcc=config.n_mfcc,
                dct_type=2,
                norm="ortho",
                log_mels=False,
                melkwargs={
                    "n_fft": config.n_fft,
                    "hop_length": config.hop_length,
                    "n_mels": config.n_mels,
                    "f_min": config.f_min,
                    "f_max": config.f_max,
                    "center": True,
                    "norm": "slaney",
                    "mel_scale": "slaney",
                },
            )
            self.to_db = None
        else:
            self.transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=config.sample_rate,
                n_fft=config.n_fft,
                hop_length=config.hop_length,
                n_mels=config.n_mels,
                f_min=config.f_min,
                f_max=config.f_max,
                power=config.mel_power if kind == "mel" else 2.0,
                center=True,
                norm="slaney",
                mel_scale="slaney",
            )
            self.to_db = (
                torchaudio.transforms.AmplitudeToDB(stype="power", top_db=config.top_db)
                if kind == "logmel"
                else None
            )

    @property
    def output_channels(self):
        return 3 if self.kind == "mfcc" and self.config.mfcc_deltas else 1

    @property
    def frequency_bins(self):
        return self.config.n_mfcc if self.kind == "mfcc" else self.config.n_mels

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Return [batch, channels, frequency bins, frames]."""
        if waveform.ndim != 2:
            raise ValueError(f"Expected waveform shape [batch, samples], got {tuple(waveform.shape)}")

        x = self.transform(waveform)
        if self.kind == "mfcc":
            x = (x - x.mean(dim=2, keepdim=True)) / (x.std(dim=2, keepdim=True) + 1e-6)
            if self.config.mfcc_deltas:
                delta = torchaudio.functional.compute_deltas(x)
                delta_delta = torchaudio.functional.compute_deltas(delta)
                x = torch.stack((x, delta, delta_delta), dim=1)
            else:
                x = x.unsqueeze(1)
        else:
            if self.to_db is not None:
                x = self.to_db(x.unsqueeze(1))
            else:
                x = x.unsqueeze(1)
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            std = x.std(dim=(1, 2, 3), keepdim=True)
            x = (x - mean) / (std + 1e-6)

        if self.training and self.config.spec_augment:
            x = self._spec_augment(x)
        return x

    def _spec_augment(self, features: torch.Tensor) -> torch.Tensor:
        batch, _, frequency, frames = features.shape
        max_frequency = min(self.config.freq_mask_width, frequency)
        max_time = min(self.config.time_mask_width, frames)
        if max_frequency == 0 and max_time == 0:
            return features
        device = features.device
        frequency_width = torch.randint(max_frequency + 1, (batch, 1, 1), device=device)
        frequency_start = (
            torch.rand(batch, 1, 1, device=device) * (frequency - frequency_width + 1)
        ).long()
        frequency_index = torch.arange(frequency, device=device).view(1, frequency, 1)
        frequency_mask = (frequency_index >= frequency_start) & (
            frequency_index < frequency_start + frequency_width
        )

        time_width = torch.randint(max_time + 1, (batch, 1, 1), device=device)
        time_start = (torch.rand(batch, 1, 1, device=device) * (frames - time_width + 1)).long()
        time_index = torch.arange(frames, device=device).view(1, 1, frames)
        time_mask = (time_index >= time_start) & (time_index < time_start + time_width)
        mask = (frequency_mask | time_mask).unsqueeze(1)
        return features.masked_fill(mask, 0.0)
