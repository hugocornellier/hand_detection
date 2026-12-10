// The usage map that `download_models --auto` reads must pick the files each
// detector configuration loads (HandDetector.modelFilesFor).

import 'package:flutter_test/flutter_test.dart';
import 'package:hand_detection/src/model_loading/core/model_usage_scanner.dart';
import 'package:hand_detection/src/model_loading/hand_detection_model_manifest.dart';
import 'package:hand_detection/src/shared/hand_model_files.dart';
import 'package:hand_detection/src/shared/hand_types.dart';

List<String> _sorted(Iterable<String> files) => files.toList()..sort();

List<String> _scan(String source) {
  final scan = scanModelUsage(handDetectionModelManifest, {
    'lib/main.dart': source,
  });
  expect(scan.used, isTrue, reason: source);
  return _sorted(scan.files);
}

void main() {
  final calls = {
    'HandDetector.create': (String args) =>
        'final d = await HandDetector.create($args);',
    'initialize': (String args) =>
        'final d = HandDetector.new; await detector.initialize($args);',
  };

  for (final MapEntry(key: name, value: call) in calls.entries) {
    for (final mode in HandMode.values) {
      for (final enableGestures in [false, true]) {
        final source = call(
          'mode: HandMode.${mode.name}, enableGestures: $enableGestures',
        );
        final expected = _sorted(
          handModelFilesFor(mode: mode, enableGestures: enableGestures),
        );
        if (mode == HandMode.boxes && enableGestures) {
          // The usage map can only gate a file on a bool option, so it cannot
          // see that gestures are skipped in HandMode.boxes. It bundles the
          // two gesture models as well: a superset, never a missing file.
          test('$name: $source (superset)', () {
            expect(_scan(source), containsAll(expected));
            expect(
              _scan(source),
              _sorted([
                ...expected,
                HandModelFiles.gestureEmbedder,
                HandModelFiles.gestureClassifier,
              ]),
            );
          });
        } else {
          test('$name: $source', () {
            expect(_scan(source), expected);
          });
        }
      }
    }

    test('$name with the defaults', () {
      expect(_scan(call('')), _sorted(handModelFilesFor()));
    });
  }

  test('HandDetector() with no options takes the defaults', () {
    expect(_scan('final d = HandDetector();'), _sorted(handModelFilesFor()));
  });

  test('the enum shorthand is read as a constant', () {
    expect(
      _scan('final d = await HandDetector.create(mode: .boxes);'),
      _sorted(handModelFilesFor(mode: HandMode.boxes)),
    );
  });

  test('a non-constant choice takes every file it could need', () {
    final scan = scanModelUsage(handDetectionModelManifest, {
      'lib/main.dart':
          'final d = await HandDetector.create(mode: chosen, '
          'enableGestures: wanted);',
    });
    expect(
      _sorted(scan.files),
      _sorted(
        handModelFilesFor(
          mode: HandMode.boxesAndLandmarks,
          enableGestures: true,
        ),
      ),
    );
    expect(scan.reasons.join('\n'), contains('is not a constant'));
  });

  test('every model file of the manifest is reachable from the map', () {
    final all = _sorted({
      for (final mode in HandMode.values)
        for (final enableGestures in [false, true])
          ...handModelFilesFor(mode: mode, enableGestures: enableGestures),
    });
    expect(_sorted(handDetectionModelManifest.files.map((f) => f.name)), all);
  });

  test('HandModelFiles matches the manifest', () {
    expect(
      _sorted(handDetectionModelManifest.files.map((f) => f.name)),
      _sorted([
        HandModelFiles.palmDetection,
        HandModelFiles.handLandmark,
        HandModelFiles.gestureEmbedder,
        HandModelFiles.gestureClassifier,
      ]),
    );
  });
}
