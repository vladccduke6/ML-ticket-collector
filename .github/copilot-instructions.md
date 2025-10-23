# Ticket Collector AI – Agent Guide
## Repo Snapshot
- Current tree: only .github/copilot-instructions.md. Everything else (python/, app/) must be created by the next agent following this guide.
- Align deliverables with the client ask: offline ticket parsing via TensorFlow Lite + Flutter UI with optional ML Kit fallback.
## Data & Preprocessing
- Expect raw images under data/images/{train,flight,bus}/ and labels in data/labels.csv with columns filename,dep_date,dep_time,arr_date,arr_time,seat,pnr.
- Implement python/dataset.py to load CSV, join image paths, and emit normalized 4-channel tensors (RGB + mask optional) resized to 320x320; keep augmentation settings in python/config.py so Flutter can mirror them.
- Provide augmentation toggles (--enable-augmentations) including rotation ±10°, random blur, and affine skew; log the exact transforms applied.
## Python Pipeline
- Add python/requirements.txt with tensorflow, tensorflow-addons, albumentations, pandas, scikit-image, tqdm.
- Create python/train.py orchestrating dataset split (e.g., 80/10/10) and training via ticket_model() defined in python/models.py (lightweight separable CNN or small ViT patch size 16).
- Surface CLI flags: --data-dir, --epochs, --batch-size, --lr, --seed, --output-dir; store checkpoints in artifacts/checkpoints/, best model as artifacts/ticket_extractor.h5.
- Mirror preprocessing constants in python/constants.py (IMAGE_SIZE, MEAN, STD) and emit a JSON metadata file consumed by Flutter.
## Training Expectations
- Use callbacks: EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True) and ModelCheckpoint saving best.h5; log metrics via TensorBoard in artifacts/logs/.
- Evaluate with python/evaluate.py producing per-field accuracy/F1 and confusion diagnostics; persist results to artifacts/metrics.json.
## TFLite Export
- Implement python/export_tflite.py converting artifacts/ticket_extractor.h5 to int8 TFLite using representative_dataset from holdout batch; write both ticket_extractor.tflite and ticket_extractor_fp16.tflite.
- Document quantization steps in README: calibration set size, expected latency on Pixel-class hardware, and accuracy deltas.
## Flutter Integration
- Scaffold app/ Flutter project; update app/pubspec.yaml to include tflite_flutter, tflite_flutter_helper, image, google_mlkit_text_recognition, hooks_riverpod (for state) and ensure assets/models/ticket_extractor.tflite + assets/config/model_meta.json are listed.
- Centralize inference in app/lib/services/inference_service.dart loading the model once and running on an isolate via compute(); expose Future<InferenceResult> run(Uint8List bytes).
- Maintain synchronized preprocessing by reusing constants from assets/config/model_meta.json and app/lib/utils/preprocess.dart (resize, normalize, float32/int8 handling).
## Fallback & Confidence
- InferenceResult should include per-field confidence; if any confidence <0.6, trigger app/lib/services/mlkit_fallback.dart using Google ML Kit offline text recognizer and rule-based field parsing.
- Log fallback usage (Firebase Analytics optional) and surface user-facing guidance when OCR also fails.
## Batch Processing
- Provide app/lib/services/batch_processor.dart iterating across multiple images with throttled isolate usage; update UI via Riverpod stream to show progress and results.
## Developer Workflow
- Python: python -m venv .venv; .venv\Scripts\activate; pip install -r python/requirements.txt; python python/train.py --data-dir data --output-dir artifacts.
- Flutter: cd app; flutter pub get; flutter run --release once the TFLite model is copied; ensure assets synced via flutter clean when regenerating models.
- Keep README.md up to date with dataset expectations, training command cheatsheet, and Flutter asset integration steps; update this guide whenever conventions shift.
