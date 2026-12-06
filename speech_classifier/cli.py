"""Command-line interface for training any registered architecture."""

import argparse
from pathlib import Path

from .config import FeatureConfig, ModelConfig, TrainConfig
from .engine import train_and_evaluate
from .models import MODEL_SPECS, canonical_model_name


def _model_argument(value):
    try:
        return canonical_model_name(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def build_parser():
    parser = argparse.ArgumentParser(
        prog="speech-classifier",
        description="Train and evaluate a speech classifier using a shared PyTorch pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model", required=True, type=_model_argument, choices=sorted(MODEL_SPECS),
        help="Architecture key (the full names such as Mel-Spectrogram-CNN are accepted too).",
    )
    parser.add_argument("--data-dir", help="Root containing train/, val/, and test/ class folders.")
    parser.add_argument("--train-dir", help="Training split directory; use with --val-dir and --test-dir.")
    parser.add_argument("--val-dir", help="Validation split directory.")
    parser.add_argument("--test-dir", help="Test split directory.")
    parser.add_argument("--output-dir", help="Run output directory (defaults to runs/<model>).")

    audio = parser.add_argument_group("audio and features")
    audio.add_argument("--sample-rate", type=int, default=16_000)
    audio.add_argument("--duration", type=float, default=5.0, help="Fixed waveform length in seconds.")
    audio.add_argument("--n-mfcc", type=int, default=40)
    audio.add_argument("--n-mels", type=int, default=64)
    audio.add_argument("--n-fft", type=int, default=512)
    audio.add_argument("--hop-length", type=int, default=160)
    audio.add_argument("--f-min", type=float, default=20.0)
    audio.add_argument("--f-max", type=float, help="Defaults to Nyquist (sample-rate / 2).")
    audio.add_argument("--top-db", type=float, default=80.0)
    audio.add_argument("--mel-power", type=float, default=2.0)
    audio.add_argument("--no-spec-augment", action="store_true", help="Disable feature masking during training.")
    audio.add_argument("--no-waveform-augmentation", action="store_true")

    training = parser.add_argument_group("training")
    training.add_argument("--epochs", type=int, default=30)
    training.add_argument("--batch-size", type=int, help="Defaults to 16 for pretrained models, 32 otherwise.")
    training.add_argument("--learning-rate", type=float, default=1e-3)
    training.add_argument("--backbone-learning-rate", type=float, default=2e-5)
    training.add_argument("--weight-decay", type=float, default=1e-2)
    training.add_argument("--gradient-clip", type=float, default=1.0)
    training.add_argument("--label-smoothing", type=float, default=0.1)
    training.add_argument("--early-stopping-patience", type=int, default=8)
    training.add_argument("--class-weights", action="store_true")
    training.add_argument("--num-workers", type=int, default=0, help="Use 0 for reliable Windows behavior.")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--device", default="auto", help="auto, cpu, cuda, or another torch device string.")

    model = parser.add_argument_group("model dimensions")
    model.add_argument("--lstm-hidden", type=int, default=128)
    model.add_argument("--lstm-layers", type=int, default=2)
    model.add_argument("--lstm-dropout", type=float, default=0.3)
    model.add_argument("--transformer-dim", type=int, default=128)
    model.add_argument("--transformer-heads", type=int, default=4)
    model.add_argument("--transformer-layers", type=int, default=3)
    model.add_argument("--transformer-ff-dim", type=int, default=256)
    model.add_argument("--transformer-dropout", type=float, default=0.1)
    model.add_argument("--transformer-max-tokens", type=int, default=512)
    model.add_argument("--pretrained-model", help="Override the default Hugging Face model ID for an SSL architecture.")
    model.add_argument("--unfreeze-backbone", action="store_true", help="Fine-tune the pretrained transformer backbone.")
    return parser


def _split_paths(args, parser):
    explicit = (args.train_dir, args.val_dir, args.test_dir)
    if any(explicit):
        if not all(explicit):
            parser.error("--train-dir, --val-dir, and --test-dir must be provided together")
        if args.data_dir:
            parser.error("Use either --data-dir or the three explicit split directories")
        return explicit
    if not args.data_dir:
        parser.error("provide --data-dir or all of --train-dir, --val-dir, and --test-dir")
    root = Path(args.data_dir).expanduser()
    return str(root / "train"), str(root / "val"), str(root / "test")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    train_dir, val_dir, test_dir = _split_paths(args, parser)
    if args.epochs <= 0 or (args.batch_size is not None and args.batch_size <= 0):
        parser.error("--epochs and --batch-size must be positive")
    if args.num_workers < 0 or args.early_stopping_patience < 0:
        parser.error("--num-workers and --early-stopping-patience cannot be negative")
    if args.learning_rate <= 0 or args.backbone_learning_rate <= 0 or args.weight_decay < 0:
        parser.error("learning rates must be positive and weight decay cannot be negative")
    if args.gradient_clip < 0 or not 0 <= args.label_smoothing < 1:
        parser.error("gradient clip must be nonnegative and label smoothing must be in [0, 1)")

    spec = MODEL_SPECS[args.model]
    if spec.family == "ssl" and args.sample_rate != 16_000:
        parser.error("the pretrained Wav2Vec2, HuBERT, and WavLM models require --sample-rate 16000")
    if args.pretrained_model and spec.family != "ssl":
        parser.error("--pretrained-model is only used by wav2vec2, hubert, and wavlm architectures")
    if args.unfreeze_backbone and spec.family != "ssl":
        parser.error("--unfreeze-backbone is only available for pretrained speech architectures")
    batch_size = args.batch_size or (16 if spec.family == "ssl" else 32)
    output_dir = args.output_dir or str(Path("runs") / args.model)

    feature_config = FeatureConfig(
        sample_rate=args.sample_rate,
        n_mfcc=args.n_mfcc,
        n_mels=args.n_mels,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        f_min=args.f_min,
        f_max=args.f_max,
        top_db=args.top_db,
        mel_power=args.mel_power,
        spec_augment=not args.no_spec_augment,
    )
    model_config = ModelConfig(
        lstm_hidden=args.lstm_hidden,
        lstm_layers=args.lstm_layers,
        lstm_dropout=args.lstm_dropout,
        transformer_dim=args.transformer_dim,
        transformer_heads=args.transformer_heads,
        transformer_layers=args.transformer_layers,
        transformer_ff_dim=args.transformer_ff_dim,
        transformer_dropout=args.transformer_dropout,
        transformer_max_tokens=args.transformer_max_tokens,
        pretrained_model=args.pretrained_model,
        freeze_backbone=not args.unfreeze_backbone,
    )
    train_config = TrainConfig(
        epochs=args.epochs,
        batch_size=batch_size,
        learning_rate=args.learning_rate,
        backbone_learning_rate=args.backbone_learning_rate,
        weight_decay=args.weight_decay,
        gradient_clip=args.gradient_clip,
        label_smoothing=args.label_smoothing,
        early_stopping_patience=args.early_stopping_patience,
        class_weights=args.class_weights,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        duration=args.duration,
        waveform_augmentation=not args.no_waveform_augmentation,
    )
    train_and_evaluate(
        args.model, train_dir, val_dir, test_dir, output_dir,
        feature_config, model_config, train_config,
    )


if __name__ == "__main__":
    main()

