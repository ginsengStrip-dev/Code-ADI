"""Folder-based audio dataset and data loader helpers."""

from pathlib import Path
from typing import Optional, Sequence

import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset


AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aiff", ".aif"}


class SpeechFolderDataset(Dataset):
    """Read ``root/class_name/audio_file`` trees and return fixed-size waveforms."""

    def __init__(
        self,
        root: str,
        sample_rate: int,
        duration: float,
        classes: Optional[Sequence[str]] = None,
        train: bool = False,
        waveform_augmentation: bool = True,
    ):
        self.root = Path(root).expanduser()
        self.sample_rate = sample_rate
        self.num_samples = int(sample_rate * duration)
        self.train = train
        self.waveform_augmentation = waveform_augmentation and train
        if not self.root.is_dir():
            raise FileNotFoundError(f"Audio split directory does not exist: {self.root}")
        if self.num_samples <= 0:
            raise ValueError("duration must be positive")

        discovered = sorted(p.name for p in self.root.iterdir() if p.is_dir())
        self.classes = list(classes) if classes is not None else discovered
        if not self.classes:
            raise ValueError(f"No class subdirectories found in {self.root}")
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}

        unknown = sorted(set(discovered) - set(self.classes))
        if unknown:
            raise ValueError(f"Unexpected classes in {self.root}: {', '.join(unknown)}")

        self.samples = []
        for class_name in self.classes:
            class_dir = self.root / class_name
            if not class_dir.is_dir():
                continue
            for path in sorted(class_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
                    self.samples.append((path, self.class_to_idx[class_name]))
        if not self.samples:
            raise ValueError(f"No supported audio files found in {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        waveform, source_rate = torchaudio.load(str(path))  # [channels, samples]
        waveform = waveform.mean(dim=0)
        if source_rate != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, source_rate, self.sample_rate)

        length = waveform.numel()
        if length > self.num_samples:
            if self.train:
                start = int(torch.randint(0, length - self.num_samples + 1, ()).item())
            else:
                start = 0
            waveform = waveform[start : start + self.num_samples]
        elif length < self.num_samples:
            waveform = torch.nn.functional.pad(waveform, (0, self.num_samples - length))

        if self.waveform_augmentation:
            max_shift = self.sample_rate // 4
            shift = int(torch.randint(-max_shift, max_shift + 1, ()).item())
            waveform = torch.roll(waveform, shifts=shift)
            waveform = waveform * torch.empty(()).uniform_(0.7, 1.3)
            noise_scale = torch.rand(()) * 0.005
            waveform = waveform + torch.randn_like(waveform) * noise_scale

        return waveform.to(dtype=torch.float32), torch.tensor(label, dtype=torch.long)


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int, device: torch.device):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
