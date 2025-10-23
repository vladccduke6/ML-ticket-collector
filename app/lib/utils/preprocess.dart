import 'dart:typed_data';

import 'package:image/image.dart' as img;

/// Shared image specification mirroring the Python preprocessing constants.
class ModelImageSpec {
  const ModelImageSpec({
    required this.width,
    required this.height,
    required this.channels,
    required this.mean,
    required this.std,
  });

  factory ModelImageSpec.fromJson(Map<String, dynamic> json) {
    final size = (json['size'] as List).map((value) => (value as num).toInt()).toList(growable: false);
    return ModelImageSpec(
      width: size[0],
      height: size[1],
      channels: (json['channels'] as num).toInt(),
      mean: (json['mean'] as List).map((value) => (value as num).toDouble()).toList(growable: false),
      std: (json['std'] as List).map((value) => (value as num).toDouble()).toList(growable: false),
    );
  }

  Map<String, dynamic> toJson() => {
        'size': [width, height],
        'channels': channels,
        'mean': mean,
        'std': std,
      };

  final int width;
  final int height;
  final int channels;
  final List<double> mean;
  final List<double> std;
}

/// Synchronously preprocess an image into a normalized Float32 tensor.
Float32List preprocessTicketImage(Uint8List bytes, ModelImageSpec spec) {
  final decoded = img.decodeImage(bytes);
  if (decoded == null) {
    throw StateError('Unable to decode image bytes');
  }

  final resized = img.copyResize(decoded, width: spec.width, height: spec.height, interpolation: img.Interpolation.average);
  final buffer = Float32List(spec.width * spec.height * spec.channels);

  var offset = 0;
  for (var y = 0; y < spec.height; y++) {
    for (var x = 0; x < spec.width; x++) {
      final pixel = resized.getPixel(x, y);
      final r = img.getRed(pixel) / 255.0;
      final g = img.getGreen(pixel) / 255.0;
      final b = img.getBlue(pixel) / 255.0;

      final rgb = [r, g, b];
      for (var c = 0; c < spec.channels; c++) {
        double value;
        if (c < rgb.length) {
          value = rgb[c];
        } else {
          // Use a mask of ones for absent channels, matching the Python pipeline fallback.
          value = 1.0;
        }

        final std = spec.std[c];
        final mean = spec.mean[c];
        buffer[offset++] = std != 0.0 ? (value - mean) / std : value - mean;
      }
    }
  }

  return buffer;
}

/// Entry point suitable for `compute` to run preprocessing off the UI thread.
Future<Float32List> preprocessOnIsolate(Map<String, dynamic> args) async {
  final bytes = args['bytes'] as Uint8List;
  final specJson = Map<String, dynamic>.from(args['spec'] as Map);
  final spec = ModelImageSpec.fromJson(specJson);
  return preprocessTicketImage(bytes, spec);
}
