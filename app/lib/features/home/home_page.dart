import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import '../../services/inference_service.dart';
import '../../services/mlkit_fallback.dart';

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final InferenceService _inference = InferenceService();
  final MlKitFallback _fallback = MlKitFallback();
  static const double _fallbackThreshold = 0.6;
  String _status = 'Idle';
  Map<String, String> _fields = {};
  Map<String, double> _confidences = {};

  @override
  void initState() {
    super.initState();
    _loadModel();
  }

  Future<void> _loadModel() async {
    setState(() => _status = 'Loading model...');
    try {
      await Future.wait([
        _inference.loadModel('assets/models/ticket_extractor.tflite'),
        _inference.loadMetadata('assets/config/model_meta.json'),
      ]);
      setState(() => _status = 'Model loaded');
    } catch (e) {
      setState(() => _status = 'Model load failed: $e');
    }
  }

  Future<void> _pickAndRun() async {
    setState(() => _status = 'Picking image...');
    final picker = ImagePicker();
    final picked = await picker.pickImage(source: ImageSource.gallery);
    if (picked == null) {
      setState(() => _status = 'No image selected');
      return;
    }

    setState(() => _status = 'Running inference...');
    try {
      final bytes = await picked.readAsBytes();
      final result = await _inference.run(bytes);
      // If any confidence below threshold, run fallback
  final lowConfidence = result.confidences.values.any((c) => c < _fallbackThreshold);
      if (lowConfidence) {
        setState(() => _status = 'Low confidence; running OCR fallback');
        final text = await _fallback.recognizeFromFile(File(picked.path));
        setState(() {
          _status = 'OCR fallback used';
          _fields = {'ocr_text': text};
          _confidences = {};
        });
        return;
      }

      setState(() {
        _status = 'Inference complete';
        _fields = result.fields;
        _confidences = result.confidences;
      });
    } catch (e) {
      setState(() => _status = 'Inference error: $e');
    }
  }

  @override
  void dispose() {
    _inference.dispose();
    _fallback.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Ticket Collector')),
      body: Padding(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Status: $_status'),
            const SizedBox(height: 12),
            ElevatedButton(
              onPressed: _pickAndRun,
              child: const Text('Pick ticket image'),
            ),
            const SizedBox(height: 12),
            const Text('Fields:'),
            Expanded(
              child: ListView(
                children: _fields.entries
                    .map((e) => ListTile(
                          title: Text(e.key),
                          subtitle: Text(e.value),
                          trailing: _confidences.containsKey(e.key)
                              ? Text(_confidences[e.key]!.toStringAsFixed(2))
                              : null,
                        ))
                    .toList(),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
