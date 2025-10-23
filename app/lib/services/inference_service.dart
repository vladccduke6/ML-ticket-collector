// Inference service that loads a TFLite model and runs inference on images.

import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:tflite_flutter_helper/tflite_flutter_helper.dart';

import '../utils/preprocess.dart';

class InferenceResult {
  final Map<String, String> fields;
  final Map<String, double> confidences;
  InferenceResult(this.fields, this.confidences);
}

/// Loads the TensorFlow Lite model, keeps shared metadata, and executes
/// multi-head inference on an isolate-friendly code path.
class InferenceService {
  static final InferenceService _instance = InferenceService._internal();
  factory InferenceService() => _instance;

  InferenceService._internal();

  Interpreter? _interpreter;
  ModelImageSpec? _imageSpec;
  Map<String, List<String>>? _labelClasses;
  List<String>? _labelOrder;

  bool get isReady => _interpreter != null && _imageSpec != null && _labelClasses != null;

  Future<void> loadModel(String assetPath) async {
    if (_interpreter != null) return;
    try {
      _interpreter = await Interpreter.fromAsset(assetPath);
    } catch (e) {
      rethrow;
    }
  }

  void dispose() {
    final interpreter = _interpreter;
    _interpreter = null;
    interpreter?.close();
  }

  /// Load label metadata from assets (model_meta.json) and cache class lists.
  Future<void> loadMetadata(String metadataAssetPath) async {
    final raw = await rootBundle.loadString(metadataAssetPath);
    final Map<String, dynamic> parsed = json.decode(raw);
    final specJson = Map<String, dynamic>.from(parsed['image_spec'] as Map);
    _imageSpec = ModelImageSpec.fromJson(specJson);

    final labels = Map<String, dynamic>.from(parsed['labels'] as Map);
    _labelClasses = labels.map(
      (key, value) => MapEntry(key, (value as List).map((entry) => entry.toString()).toList(growable: false)),
    );

    final order = parsed['label_order'];
    _labelOrder = order != null
        ? (order as List).map((entry) => entry.toString()).toList(growable: false)
        : _labelClasses!.keys.toList(growable: false);
  }

  Future<InferenceResult> run(Uint8List imageBytes) async {
    if (_interpreter == null) {
      throw StateError('Interpreter not loaded');
    }
    if (_imageSpec == null || _labelClasses == null) {
      throw StateError('Model metadata not loaded');
    }

    final spec = _imageSpec!;

    // Run preprocessing on isolate
    final Float32List processed = await compute<Map<String, dynamic>, Float32List>(
      preprocessOnIsolate,
      {
        'bytes': imageBytes,
        'spec': spec.toJson(),
      },
    );

    final inputTensor = _interpreter!.getInputTensor(0);
    final inputBuffer = TensorBuffer.createFixedSize(inputTensor.shape, inputTensor.type);
    inputBuffer.loadList(processed);

    final outputTensors = _interpreter!.getOutputTensors();
    final outputBuffers = <int, TensorBuffer>{};
    final outputs = <int, Object>{};
    for (var i = 0; i < outputTensors.length; i++) {
      final tensor = outputTensors[i];
      final buffer = TensorBuffer.createFixedSize(tensor.shape, tensor.type);
      outputBuffers[i] = buffer;
      outputs[i] = buffer.buffer;
    }

    // Run inference
    try {
      _interpreter!.runForMultipleInputsOutputs([inputBuffer.buffer], outputs);
    } catch (e) {
      rethrow;
    }

    final fieldOrder = _labelOrder ?? _labelClasses!.keys.toList(growable: false);

    // Postprocess: pick argmax per output and map to class label if available
    final fields = <String, String>{};
    final confidences = <String, double>{};
    for (var i = 0; i < fieldOrder.length && i < outputBuffers.length; i++) {
      final field = fieldOrder[i];
      final data = outputBuffers[i]!.getDoubleList();
      var maxIdx = 0;
      var maxVal = data[0];
      for (var i = 1; i < data.length; i++) {
        if (data[i] > maxVal) {
          maxVal = data[i];
          maxIdx = i;
        }
      }
      final labelList = _labelClasses?[field];
      fields[field] = labelList != null && maxIdx < labelList.length ? labelList[maxIdx] : maxIdx.toString();
      confidences[field] = maxVal;
    }

    return InferenceResult(fields, confidences);
  }
}
