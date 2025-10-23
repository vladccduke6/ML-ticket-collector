# Ticket Collector AI

Offline ticket parsing pipeline combining TensorFlow Lite inference with a Flutter client. This repository currently focuses on the end-to-end Python workflow for training, evaluating, and exporting the ticket information extractor. Flutter scaffolding will be added after the model artifacts stabilize.

## Dataset Expectations

- Raw images live under `data/images/{train,flight,bus}/`.
- Labels are stored in `data/labels.csv` with the columns:
  `filename, dep_date, dep_time, arr_date, arr_time, seat, pnr`.
- Optional mask files can sit next to each image using the `_mask` suffix, e.g. `ticket_001.png` → `ticket_001_mask.png`.
- Images are resized to `320x320` and emitted as **4-channel tensors** `(RGB + mask)` normalized with:
  - mean `[0.485, 0.456, 0.406, 0.0]`
  - std `[0.229, 0.224, 0.225, 1.0]`

## Python Workflow

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r python/requirements.txt
```

Train the model (augments disabled by default):

```powershell
python -m python.train --data-dir data --output-dir artifacts --epochs 50 --batch-size 16
```

Enable augmentations when desired:

```powershell
python -m python.train --data-dir data --enable-augmentations
```

Evaluate the latest checkpoint:

```powershell
python -m python.evaluate --data-dir data --model artifacts/ticket_extractor.h5
```

Export TensorFlow Lite variants:

```powershell
python -m python.export_tflite --model artifacts/ticket_extractor.h5 --data-dir data
```

Artifacts are written to `artifacts/`:

- `checkpoints/best.h5` – best Keras checkpoint (val loss)
- `ticket_extractor.h5` – exported full-precision Keras model
- `config/model_meta.json` – preprocessing + label metadata shared with Flutter
- `logs/` – TensorBoard logs
- `metrics.json` – evaluation metrics
- `ticket_extractor{,_fp16}.tflite` – quantized models

## Flutter Roadmap

The Flutter client will consume `assets/models/ticket_extractor.tflite` and `assets/config/model_meta.json` via an isolate-backed inference service with Riverpod state management. Integration scaffolding is queued once the Python export stabilizes.

## Troubleshooting

- Ensure `data/labels.csv` references valid image paths relative to `data/images/`.
- The representative dataset used for quantization pulls from the training split; keep at least a few hundred labeled samples for accurate calibration.
- Pass `--resume-from artifacts/checkpoints/best.h5` to continue training from the best-known checkpoint.
