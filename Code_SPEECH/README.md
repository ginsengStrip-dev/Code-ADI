# Speech classification framework

The `speech_classifier` package provides one shared PyTorch training pipeline for the speech classifiers in this project. Select an architecture with `--model`; dataset loading, audio features, training, validation, checkpointing, and test reporting are shared.

## Dataset layout

The default layout is a folder per split and class:

```text
dataset/
  train/
    class_a/*.wav
    class_b/*.wav
  val/
    class_a/*.wav
    class_b/*.wav
  test/
    class_a/*.wav
    class_b/*.wav
```

The training split defines the class names and label IDs. Validation and test use the same sorted class mapping. Supported file extensions include WAV, FLAC, OGG, MP3, M4A, and AIFF; audio is converted to mono, resampled, and cropped or padded to the requested duration.

## Architectures

Pass one of these keys to `--model` (the descriptive names in the request are accepted too):

| Family | Models |
| --- | --- |
| CNN | `mfcc-cnn`, `mel-cnn`, `logmel-cnn` |
| CNN-LSTM (unidirectional) | `mfcc-cnn-lstm`, `mel-cnn-lstm`, `logmel-cnn-lstm` |
| CNN-BiLSTM | `mfcc-cnn-bilstm`, `mel-cnn-bilstm`, `logmel-cnn-bilstm` |
| LSTM | `mel-lstm`, `logmel-lstm` |
| Transformer | `logmel-cnn-transformer` |
| Pretrained speech encoders | `wav2vec2-bilstm`, `hubert-bilstm`, `wavlm-bilstm` |

## Run training

From this repository directory:

```powershell
python -m pip install -r requirements.txt
python -m speech_classifier --model logmel-cnn --data-dir .\dataset
```

To use separate split paths instead:

```powershell
!python3 -m speech_classifier --model logmel-cnn \
  --data-dir dataset \
  --output-dir logmel-cnn-results \
  --epochs 30 \
  --batch-size 32 \
  --learning-rate 0.001
```

Run `python -m speech_classifier --help` to see feature, optimization, model-size, and device options. Common options include `--duration`, `--sample-rate`, `--n-mels`, `--n-mfcc`, `--lstm-hidden`, `--lstm-layers`, `--class-weights`, `--num-workers`, `--no-spec-augment`, and `--no-waveform-augmentation`. Use `--device cpu` or `--device cuda` to select a device explicitly; `auto` chooses CUDA when available.

CNN-BiLSTM names select bidirectional recurrence, while CNN-LSTM names select unidirectional recurrence. MFCC CNN-LSTM variants use MFCC, delta, and delta-delta channels. Plain MFCC-CNN uses one MFCC channel. Mel and log-mel inputs use 64 bins by default.

Each run writes `best_model.pth`, `training_history.json`, and `test_metrics.json` to `runs/<model>/` by default. It also saves the test confusion matrix as `confusion_matrix.csv` and a labeled heatmap as `confusion_matrix.png`. Override the run location with `--output-dir`. The checkpoint stores the model name, class mapping, and configurations used to build the model.

## Pretrained encoders

The Wav2Vec2, HuBERT, and WavLM variants need Hugging Face Transformers and fetch pretrained weights on first use. Install the optional dependency with:

```powershell
python -m pip install transformers
```

The default checkpoints are `facebook/wav2vec2-base`, `facebook/hubert-base-ls960`, and `microsoft/wavlm-base`. Use `--pretrained-model MODEL_ID` to choose another compatible encoder. The backbone is frozen by default and trained with `--backbone-learning-rate` if enabled with `--unfreeze-backbone`.

## Python API

```python
from speech_classifier import build_model
from speech_classifier.config import FeatureConfig, ModelConfig

model = build_model(
    "logmel-cnn-transformer",
    num_classes=4,
    feature_config=FeatureConfig(sample_rate=16_000, n_mels=64),
    model_config=ModelConfig(transformer_dim=128, transformer_heads=4),
)
```

Models accept float waveforms shaped `[batch, samples]` and return unnormalized class logits shaped `[batch, classes]`.

