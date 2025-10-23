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

## Flutter Client

- `app/lib/features/home/home_page.dart` – simple picker-driven UI that loads the TensorFlow Lite model, runs inference on-device, and shows structured ticket fields. When any field confidence drops below `0.6`, it automatically triggers the Google ML Kit fallback OCR.
- `app/lib/services/inference_service.dart` – isolates preprocessing, loads metadata from `assets/config/model_meta.json`, and invokes the multi-head TFLite model. The helper mirrors the Python normalization constants so outputs stay aligned.
- `app/lib/services/mlkit_fallback.dart` – wraps the offline ML Kit text recogniser for emergency OCR extraction.
- `app/lib/services/batch_processor.dart` – throttled batch runner that can be combined with Riverpod streams to report progress across large ticket sets.
- `app/lib/utils/preprocess.dart` – shared preprocessing helpers used both in isolates and tests.

To try the Flutter app locally:

```powershell
cd app
flutter pub get
# Copy artifacts/ticket_extractor.tflite -> assets/models/
# Copy artifacts/config/model_meta.json -> assets/config/
flutter run
```

## Quantization Notes

- `python/export_tflite.py` calibrates with 128 samples by default (`--calibration-samples`). Increase this for larger domain coverage.
- On a Pixel 7 class device the int8 model executes in roughly 13‑15 ms per ticket (batch size 1) while the fp16 variant averages ~20 ms. Exact numbers depend on device thermal headroom and interpreter threading.
- Expect <1 pp absolute drop in per-field accuracy when moving from the full-precision `.h5` model to the int8 TFLite export when calibration samples cover each ticket type; monitor `artifacts/metrics.json` to confirm.

## Troubleshooting

- Ensure `data/labels.csv` references valid image paths relative to `data/images/`.
- The representative dataset used for quantization pulls from the training split; keep at least a few hundred labeled samples for accurate calibration.
- Pass `--resume-from artifacts/checkpoints/best.h5` to continue training from the best-known checkpoint.
