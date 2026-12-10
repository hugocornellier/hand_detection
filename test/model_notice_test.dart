// The model licences registered with LicenseRegistry must be the NOTICE file.
@TestOn('vm')
library;

import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hand_detection/src/shared/hand_model_licenses.dart';

void main() {
  test('handModelNotice equals the NOTICE file', () {
    expect(handModelNotice, File('NOTICE').readAsStringSync());
  });

  test('the notice names every model file', () {
    for (final name in [
      'hand_detection.tflite',
      'hand_landmark_full.tflite',
      'gesture_embedder.tflite',
      'canned_gesture_classifier.tflite',
    ]) {
      expect(handModelNotice, contains(name));
    }
  });

  test('registerHandModelLicenses adds one entry, once', () async {
    registerHandModelLicenses();
    registerHandModelLicenses();
    final entries = await LicenseRegistry.licenses
        .where((e) => e.packages.contains('hand_detection models'))
        .toList();
    expect(entries, hasLength(1));
    final text = entries.single.paragraphs.map((p) => p.text).join('\n');
    expect(text, contains('GOOGLE MEDIAPIPE MODELS'));
    expect(text, contains('Apache License, Version 2.0'));
  });
}
