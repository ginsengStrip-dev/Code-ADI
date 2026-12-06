"""Reusable PyTorch speech classification models and training utilities."""

from .models import MODEL_SPECS, build_model, canonical_model_name

__all__ = ["MODEL_SPECS", "build_model", "canonical_model_name"]
