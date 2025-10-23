import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'inference_service.dart';

class BatchItemResult {
  BatchItemResult({required this.index, required this.result});

  final int index;
  final InferenceResult result;
}

/// Helper for sequentially (and throttled) running the ticket extractor across
/// multiple images. Make sure `InferenceService` is initialised before use and
/// combine the emitted stream with Riverpod/stream builders to reflect
/// progress.
class BatchProcessor {
  BatchProcessor({this.concurrency = 2});

  final InferenceService _inference = InferenceService();
  final int concurrency;

  Stream<BatchItemResult> process(List<Uint8List> images) async* {
    if (images.isEmpty) return;

    for (var start = 0; start < images.length; start += concurrency) {
      final end = math.min(start + concurrency, images.length);
      final futures = <Future<BatchItemResult>>[];
      for (var index = start; index < end; index++) {
        futures.add(_runSingle(index, images[index]));
      }

      final chunkResults = await Future.wait(futures);
      for (final result in chunkResults) {
        yield result;
      }
    }
  }

  Future<BatchItemResult> _runSingle(int index, Uint8List bytes) async {
    final inference = await _inference.run(bytes);
    return BatchItemResult(index: index, result: inference);
  }
}
