"""Training, checkpointing, and split evaluation."""

import json
import random
import csv
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tqdm.auto import tqdm

from .config import FeatureConfig, ModelConfig, TrainConfig
from .data import SpeechFolderDataset, make_loader
from .models import MODEL_SPECS, build_model, canonical_model_name


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but CUDA is not available")
    return device


def _run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scheduler=None,
    gradient_clip=1.0,
    progress_desc: Optional[str] = None,
):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    predictions, targets = [], []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        batches = tqdm(loader, desc=progress_desc, leave=False, dynamic_ncols=True) if progress_desc else loader
        for waveform, labels in batches:
            waveform = waveform.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(waveform)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                if gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            total_loss += loss.item() * labels.size(0)
            predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
            targets.extend(labels.detach().cpu().tolist())
            if progress_desc:
                batches.set_postfix(loss=f"{loss.item():.4f}")

    mean_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(targets, predictions)
    macro_f1 = f1_score(targets, predictions, average="macro", zero_division=0)
    return {"loss": mean_loss, "accuracy": float(accuracy), "macro_f1": float(macro_f1)}, predictions, targets


def _checkpoint_load(path: Path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # compatibility with PyTorch versions before weights_only
        return torch.load(path, map_location=device)


def _save_confusion_matrix(output_path: Path, matrix: np.ndarray, classes):
    """Write a labeled CSV and heatmap for the test confusion matrix."""
    csv_path = output_path / "confusion_matrix.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true/predicted", *classes])
        for class_name, row in zip(classes, matrix):
            writer.writerow([class_name, *row.astype(int).tolist()])

    import matplotlib.pyplot as plt

    figure_size = max(6.0, min(18.0, 4.0 + 0.6 * len(classes)))
    figure, axis = plt.subplots(figsize=(figure_size, figure_size))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted label",
        ylabel="True label",
        title="Test confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size and matrix.max() else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{int(matrix[row, column])}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(output_path / "confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def train_and_evaluate(
    model_name: str,
    train_dir: str,
    val_dir: str,
    test_dir: str,
    output_dir: str,
    feature_config: FeatureConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
) -> Dict:
    """Train one model, save the best checkpoint, and report test metrics."""
    seed_everything(train_config.seed)
    device = resolve_device(train_config.device)
    key = canonical_model_name(model_name)
    spec = MODEL_SPECS[key]
    output_path = Path(output_dir).expanduser()
    output_path.mkdir(parents=True, exist_ok=True)

    train_data = SpeechFolderDataset(
        train_dir, feature_config.sample_rate, train_config.duration,
        train=True, waveform_augmentation=train_config.waveform_augmentation,
    )
    classes = train_data.classes
    val_data = SpeechFolderDataset(
        val_dir, feature_config.sample_rate, train_config.duration,
        classes=classes, train=False,
    )
    test_data = SpeechFolderDataset(
        test_dir, feature_config.sample_rate, train_config.duration,
        classes=classes, train=False,
    )
    train_loader = make_loader(train_data, train_config.batch_size, True, train_config.num_workers, device)
    val_loader = make_loader(val_data, train_config.batch_size, False, train_config.num_workers, device)
    test_loader = make_loader(test_data, train_config.batch_size, False, train_config.num_workers, device)

    model = build_model(key, len(classes), feature_config, model_config).to(device)
    print(f"Model: {key} | device: {device} | classes: {classes}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,} total, "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable")

    weights = None
    if train_config.class_weights:
        counts = torch.bincount(torch.tensor([label for _, label in train_data.samples]), minlength=len(classes))
        weights = (len(train_data) / (len(classes) * counts.clamp_min(1).float())).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=train_config.label_smoothing)

    backbone_parameters = []
    head_parameters = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if spec.family == "ssl" and ".backbone." in name:
            backbone_parameters.append(parameter)
        else:
            head_parameters.append(parameter)
    parameter_groups = [{"params": head_parameters, "lr": train_config.learning_rate}]
    max_lrs = [train_config.learning_rate]
    if backbone_parameters:
        parameter_groups.append({"params": backbone_parameters, "lr": train_config.backbone_learning_rate})
        max_lrs.append(train_config.backbone_learning_rate)
    optimizer = optim.AdamW(parameter_groups, weight_decay=train_config.weight_decay)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lrs,
        steps_per_epoch=len(train_loader),
        epochs=train_config.epochs,
    )

    best_f1 = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    checkpoint_path = output_path / "best_model.pth"

    for epoch in range(1, train_config.epochs + 1):
        train_metrics, _, _ = _run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            scheduler,
            train_config.gradient_clip,
            progress_desc=f"Epoch {epoch}/{train_config.epochs} [Train]",
        )
        val_metrics, _, _ = _run_epoch(
            model,
            val_loader,
            criterion,
            device,
            progress_desc=f"Epoch {epoch}/{train_config.epochs} [Val]",
        )
        row = {"epoch": epoch, "train": train_metrics, "validation": val_metrics}
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{train_config.epochs} "
            f"train loss={train_metrics['loss']:.4f} acc={train_metrics['accuracy']:.4f} "
            f"val loss={val_metrics['loss']:.4f} acc={val_metrics['accuracy']:.4f} "
            f"macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": key,
                    "classes": classes,
                    "num_classes": len(classes),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "feature_config": asdict(feature_config),
                    "model_config": asdict(model_config),
                    "train_config": asdict(train_config),
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if train_config.early_stopping_patience and epochs_without_improvement >= train_config.early_stopping_patience:
                print(f"Early stopping after epoch {epoch}; best epoch was {best_epoch}.")
                break

    with (output_path / "training_history.json").open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    checkpoint = _checkpoint_load(checkpoint_path, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, predictions, targets = _run_epoch(
        model, test_loader, criterion, device, progress_desc="Test"
    )
    report = classification_report(
        targets,
        predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(targets, predictions, labels=list(range(len(classes))))
    _save_confusion_matrix(output_path, matrix, classes)
    results = {
        "model": key,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "test": test_metrics,
        "classes": classes,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }
    with (output_path / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(f"Test loss={test_metrics['loss']:.4f} accuracy={test_metrics['accuracy']:.4f} "
          f"macro_f1={test_metrics['macro_f1']:.4f}")
    print(classification_report(targets, predictions, labels=list(range(len(classes))), target_names=classes, zero_division=0))
    print(f"Saved checkpoint and metrics to {output_path.resolve()}")
    return results

