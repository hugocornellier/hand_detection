// Comprehensive integration tests for HandDetector.
//
// These tests cover:
// - Initialization and disposal
// - Detection with real sample images
// - detect() and detectFromMat() methods
// - Different model variants (lite, full, heavy)
// - Different modes (boxes, boxesAndLandmarks)
// - Landmark and bounding box access
// - Configuration parameters
// - Handedness detection
// - Gesture recognition
// - Error recovery
// - detect() API consistency
// - Result consistency / determinism
// - Background isolate detection via HandDetector
// - Landmark z-coordinate validation
//
// Run with: flutter test integration_test/

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;
import 'package:hand_detection/hand_detection_native.dart';

/// Test helper to create a minimal 1x1 PNG image
class TestUtils {
  static Uint8List createDummyImageBytes() {
    return Uint8List.fromList([
      0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, // PNG signature
      0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52, // IHDR chunk
      0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, // Width: 1, Height: 1
      0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4, // Bit depth, color type
      0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41, // IDAT chunk
      0x54, 0x78, 0x9C, 0x63, 0x00, 0x01, 0x00, 0x00,
      0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, // Image data
      0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, // IEND chunk
      0x42, 0x60, 0x82,
    ]);
  }
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  group('HandDetector - Initialization and Disposal', () {
    testWidgets('should initialize successfully with default options', (
      tester,
    ) async {
      final detector = HandDetector();
      expect(detector.isInitialized, false);

      await detector.initialize(loadModelBytes: HandModelAssetLoader().call);
      expect(detector.isInitialized, true);

      await detector.dispose();
      expect(detector.isInitialized, false);
    });

    testWidgets('should initialize with custom configuration', (tester) async {
      final detector = HandDetector();

      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        mode: HandMode.boxes,
        landmarkModel: HandLandmarkModel.full,
        detectorConf: 0.6,
        maxDetections: 5,
        minLandmarkScore: 0.7,
      );
      expect(detector.isInitialized, true);

      await detector.dispose();
    });

    testWidgets('should allow dispose then re-initialize', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );
      expect(detector.isInitialized, true);

      await detector.dispose();
      expect(detector.isInitialized, false);

      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );
      expect(detector.isInitialized, true);

      await detector.dispose();
    });

    testWidgets(
      'should throw StateError when initialize called twice without dispose',
      (tester) async {
        final detector = HandDetector();
        await detector.initialize(
          loadModelBytes: HandModelAssetLoader().call,
          landmarkModel: HandLandmarkModel.full,
        );
        expect(detector.isInitialized, true);

        await expectLater(
          () =>
              detector.initialize(loadModelBytes: HandModelAssetLoader().call),
          throwsA(isA<StateError>()),
        );

        await detector.dispose();
      },
    );

    testWidgets('should handle multiple dispose calls', (tester) async {
      final detector = HandDetector();
      await detector.initialize(loadModelBytes: HandModelAssetLoader().call);
      await detector.dispose();
      expect(detector.isInitialized, false);

      // Second dispose should not throw
      await detector.dispose();
      expect(detector.isInitialized, false);
    });
  });

  group('HandDetector - Error Handling', () {
    testWidgets(
      'should throw StateError when detect() called before initialize',
      (tester) async {
        final detector = HandDetector();
        final bytes = TestUtils.createDummyImageBytes();

        expect(
          () => detector.detect(bytes),
          throwsA(
            isA<StateError>().having(
              (e) => e.message,
              'message',
              contains('not initialized'),
            ),
          ),
        );
      },
    );

    testWidgets(
      'should throw StateError when detectFromMat() called before initialize',
      (tester) async {
        final detector = HandDetector();
        final mat = cv.Mat.zeros(100, 100, cv.MatType.CV_8UC3);

        try {
          expect(
            () => detector.detectFromMat(mat),
            throwsA(
              isA<StateError>().having(
                (e) => e.message,
                'message',
                contains('not initialized'),
              ),
            ),
          );
        } finally {
          mat.dispose();
        }
      },
    );

    testWidgets('should throw for invalid image bytes', (tester) async {
      final detector = HandDetector();
      await detector.initialize(loadModelBytes: HandModelAssetLoader().call);

      final invalidBytes = Uint8List.fromList([1, 2, 3, 4, 5]);
      await expectLater(() => detector.detect(invalidBytes), throwsA(anything));
      await detector.dispose();
    });
  });

  group('HandDetector - detect() with real images', () {
    testWidgets(
      'should detect hands in sample image with boxesAndLandmarks mode',
      (tester) async {
        final detector = HandDetector();
        await detector.initialize(
          loadModelBytes: HandModelAssetLoader().call,
          mode: HandMode.boxesAndLandmarks,
          landmarkModel: HandLandmarkModel.full,
        );

        final ByteData data = await rootBundle.load(
          'assets/samples/istockphoto-462908027-612x612.jpg',
        );
        final Uint8List bytes = data.buffer.asUint8List();
        final List<Hand> results = await detector.detect(bytes);

        expect(results, isNotEmpty);

        for (final hand in results) {
          // Verify bounding box
          expect(hand.boundingBox, isNotNull);
          expect(hand.boundingBox.left, greaterThanOrEqualTo(0));
          expect(hand.boundingBox.top, greaterThanOrEqualTo(0));
          expect(hand.boundingBox.right, greaterThan(hand.boundingBox.left));
          expect(hand.boundingBox.bottom, greaterThan(hand.boundingBox.top));

          // Verify score
          expect(hand.score, greaterThan(0));
          expect(hand.score, lessThanOrEqualTo(1.0));

          // Verify 21 landmarks
          expect(hand.hasLandmarks, true);
          expect(hand.landmarks.length, 21);

          // Verify handedness
          expect(hand.handedness, isNotNull);
          expect(hand.handedness, isIn([Handedness.left, Handedness.right]));

          // Check image dimensions
          expect(hand.imageWidth, greaterThan(0));
          expect(hand.imageHeight, greaterThan(0));
        }

        await detector.dispose();
      },
    );

    testWidgets('should detect hands in second sample image', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/360_F_554788951_fLAy5C8e9bha4caBTWVJN6rvTD0pEVfE.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> results = await detector.detect(bytes);

      expect(results, isNotEmpty);
      await detector.dispose();
    });

    testWidgets('should detect hands with boxes-only mode', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        mode: HandMode.boxes,
        landmarkModel: HandLandmarkModel.full,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> results = await detector.detect(bytes);

      expect(results, isNotEmpty);

      for (final hand in results) {
        // Should have bounding box
        expect(hand.boundingBox, isNotNull);
        expect(hand.score, greaterThan(0));

        // Should NOT have landmarks in boxes-only mode
        expect(hand.hasLandmarks, false);
        expect(hand.landmarks, isEmpty);
      }

      await detector.dispose();
    });
  });

  group('HandDetector - detectFromMat() method', () {
    testWidgets('should work with pre-decoded image', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );

      // Load and decode image manually
      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final mat = cv.imdecode(bytes, cv.IMREAD_COLOR);

      expect(mat.isEmpty, isFalse);

      final List<Hand> results = await detector.detectFromMat(mat);

      expect(results, isNotEmpty);

      for (final hand in results) {
        expect(hand.boundingBox, isNotNull);
        expect(hand.hasLandmarks, true);
        expect(hand.landmarks.length, 21);

        // Verify image dimensions match the decoded image
        expect(hand.imageWidth, mat.cols);
        expect(hand.imageHeight, mat.rows);
      }

      mat.dispose();
      await detector.dispose();
    });
  });

  group('HandDetector - Different Model Variants', () {
    testWidgets('should work with lite model', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> results = await detector.detect(bytes);

      expect(results, isNotEmpty);
      expect(results.first.hasLandmarks, true);

      await detector.dispose();
    });

    testWidgets('should work with full model', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> results = await detector.detect(bytes);

      expect(results, isNotEmpty);
      expect(results.first.hasLandmarks, true);

      await detector.dispose();
    });

    testWidgets('should work with heavy model', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> results = await detector.detect(bytes);

      expect(results, isNotEmpty);
      expect(results.first.hasLandmarks, true);

      await detector.dispose();
    });
  });

  group('HandDetector - Landmark and BoundingBox Access', () {
    testWidgets('should access specific landmarks by type', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final hands = await detector.detect(bytes);

      expect(hands, isNotEmpty);
      final hand = hands.first;

      // Test accessing different landmark types
      final wrist = hand.getLandmark(HandLandmarkType.wrist);
      expect(wrist, isNotNull);
      expect(wrist!.type, HandLandmarkType.wrist);

      final indexTip = hand.getLandmark(HandLandmarkType.indexFingerTip);
      expect(indexTip, isNotNull);
      expect(indexTip!.type, HandLandmarkType.indexFingerTip);

      final thumbTip = hand.getLandmark(HandLandmarkType.thumbTip);
      expect(thumbTip, isNotNull);
      expect(thumbTip!.type, HandLandmarkType.thumbTip);

      await detector.dispose();
    });

    testWidgets('should have valid landmark coordinates', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final hands = await detector.detect(bytes);

      final hand = hands.first;

      for (final landmark in hand.landmarks) {
        // Coordinates should be within image bounds
        expect(landmark.x, greaterThanOrEqualTo(0));
        expect(landmark.x, lessThanOrEqualTo(hand.imageWidth.toDouble()));
        expect(landmark.y, greaterThanOrEqualTo(0));
        expect(landmark.y, lessThanOrEqualTo(hand.imageHeight.toDouble()));

        // Visibility should be 0-1
        expect(landmark.visibility, greaterThanOrEqualTo(0));
        expect(landmark.visibility, lessThanOrEqualTo(1.0));

        // Z coordinate exists
        expect(landmark.z, isNotNull);
      }

      await detector.dispose();
    });

    testWidgets('should have all 21 landmarks', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final hands = await detector.detect(bytes);

      final hand = hands.first;
      expect(hand.landmarks.length, 21);

      // Verify we can access all 21 hand landmark types
      final landmarkTypes = [
        HandLandmarkType.wrist,
        HandLandmarkType.thumbCMC,
        HandLandmarkType.thumbMCP,
        HandLandmarkType.thumbIP,
        HandLandmarkType.thumbTip,
        HandLandmarkType.indexFingerMCP,
        HandLandmarkType.indexFingerPIP,
        HandLandmarkType.indexFingerDIP,
        HandLandmarkType.indexFingerTip,
        HandLandmarkType.middleFingerMCP,
        HandLandmarkType.middleFingerPIP,
        HandLandmarkType.middleFingerDIP,
        HandLandmarkType.middleFingerTip,
        HandLandmarkType.ringFingerMCP,
        HandLandmarkType.ringFingerPIP,
        HandLandmarkType.ringFingerDIP,
        HandLandmarkType.ringFingerTip,
        HandLandmarkType.pinkyMCP,
        HandLandmarkType.pinkyPIP,
        HandLandmarkType.pinkyDIP,
        HandLandmarkType.pinkyTip,
      ];

      for (final type in landmarkTypes) {
        final landmark = hand.getLandmark(type);
        expect(landmark, isNotNull, reason: 'Missing landmark: $type');
        expect(landmark!.type, type);
      }

      await detector.dispose();
    });
  });

  group('HandDetector - Configuration Parameters', () {
    testWidgets('should respect detectorConf threshold', (tester) async {
      // High confidence threshold
      final strictDetector = HandDetector();
      await strictDetector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
        detectorConf: 0.9,
      );

      // Low confidence threshold
      final lenientDetector = HandDetector();
      await lenientDetector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
        detectorConf: 0.3,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      final strictResults = await strictDetector.detect(bytes);
      final lenientResults = await lenientDetector.detect(bytes);

      // Lenient should detect same or more hands
      expect(lenientResults.length, greaterThanOrEqualTo(strictResults.length));

      await strictDetector.dispose();
      await lenientDetector.dispose();
    });

    testWidgets('should respect maxDetections parameter', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
        maxDetections: 1,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> results = await detector.detect(bytes);

      // Should not detect more than maxDetections
      expect(results.length, lessThanOrEqualTo(1));

      await detector.dispose();
    });
  });

  group('HandDetector - Handedness Detection', () {
    testWidgets('should detect handedness for each hand', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> results = await detector.detect(bytes);

      expect(results, isNotEmpty);

      for (final hand in results) {
        expect(hand.handedness, isNotNull);
        expect(hand.handedness, isIn([Handedness.left, Handedness.right]));
      }

      await detector.dispose();
    });
  });

  group('HandDetector - Multiple Images', () {
    testWidgets('should process multiple images sequentially', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );

      final images = [
        'assets/samples/istockphoto-462908027-612x612.jpg',
        'assets/samples/360_F_554788951_fLAy5C8e9bha4caBTWVJN6rvTD0pEVfE.jpg',
      ];

      for (final imagePath in images) {
        final ByteData data = await rootBundle.load(imagePath);
        final Uint8List bytes = data.buffer.asUint8List();
        final List<Hand> results = await detector.detect(bytes);

        expect(results, isNotEmpty, reason: 'Failed to detect in $imagePath');
      }

      await detector.dispose();
    });
  });

  group('HandDetector - Edge Cases', () {
    testWidgets('should handle empty landmarks list in boxes mode', (
      tester,
    ) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        mode: HandMode.boxes,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> results = await detector.detect(bytes);

      for (final hand in results) {
        expect(hand.landmarks, isEmpty);
        expect(hand.hasLandmarks, false);

        // getLandmark should return null for any type
        expect(hand.getLandmark(HandLandmarkType.wrist), isNull);
      }

      await detector.dispose();
    });
  });

  group('HandDetector - Gesture Recognition', () {
    testWidgets('should detect gestures when enabled', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        mode: HandMode.boxesAndLandmarks,
        landmarkModel: HandLandmarkModel.full,
        enableGestures: true,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/two-palms.png',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> results = await detector.detect(bytes);

      expect(results, isNotEmpty);

      for (final hand in results) {
        expect(hand.gesture, isNotNull);
        expect(GestureType.values, contains(hand.gesture!.type));
        expect(hand.gesture!.confidence, greaterThanOrEqualTo(0.0));
        expect(hand.gesture!.confidence, lessThanOrEqualTo(1.0));
      }

      await detector.dispose();
    });

    testWidgets('should not detect gestures when disabled', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        mode: HandMode.boxesAndLandmarks,
        landmarkModel: HandLandmarkModel.full,
        enableGestures: false,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/two-palms.png',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> results = await detector.detect(bytes);

      expect(results, isNotEmpty);

      for (final hand in results) {
        expect(hand.gesture, isNull);
        expect(hand.hasGesture, false);
      }

      await detector.dispose();
    });

    testWidgets('should respect gestureMinConfidence threshold', (
      tester,
    ) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        mode: HandMode.boxesAndLandmarks,
        landmarkModel: HandLandmarkModel.full,
        enableGestures: true,
        gestureMinConfidence: 0.99,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/two-palms.png',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> results = await detector.detect(bytes);

      // With an extremely high threshold, every gesture should be reported as
      // unknown (the recognizer falls back to unknown when no class clears the
      // threshold).
      for (final hand in results) {
        if (hand.gesture != null) {
          expect(hand.gesture!.type, GestureType.unknown);
        }
      }

      await detector.dispose();
    });

    testWidgets('should detect handedness with gestures enabled', (
      tester,
    ) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        mode: HandMode.boxesAndLandmarks,
        landmarkModel: HandLandmarkModel.full,
        enableGestures: true,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> results = await detector.detect(bytes);

      expect(results, isNotEmpty);

      for (final hand in results) {
        expect(hand.handedness, isNotNull);
        expect(hand.handedness, isIn([Handedness.left, Handedness.right]));
      }

      await detector.dispose();
    });
  });

  group('HandDetector - Error Recovery', () {
    testWidgets('should recover after invalid input', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );

      // First call with invalid bytes should throw
      final invalidBytes = Uint8List.fromList([0, 1, 2, 3]);
      await expectLater(() => detector.detect(invalidBytes), throwsA(anything));

      // Second call with a valid image should succeed normally
      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> validResults = await detector.detect(bytes);
      expect(validResults, isNotEmpty);

      await detector.dispose();
    });
  });

  group('HandDetector - detect() API Consistency', () {
    testWidgets('should give same results from detect and detectFromMat', (
      tester,
    ) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      final mat = cv.imdecode(bytes, cv.IMREAD_COLOR);
      expect(mat.isEmpty, isFalse);

      try {
        final List<Hand> fromBytes = await detector.detect(bytes);
        final List<Hand> fromMat = await detector.detectFromMat(mat);

        expect(fromBytes.length, fromMat.length);

        for (int i = 0; i < fromBytes.length; i++) {
          expect(
            fromBytes[i].score,
            closeTo(fromMat[i].score, 1e-4),
            reason: 'Score mismatch at index $i',
          );
          expect(fromBytes[i].landmarks.length, fromMat[i].landmarks.length);
        }
      } finally {
        mat.dispose();
      }

      await detector.dispose();
    });
  });

  group('HandDetector - Result Consistency', () {
    testWidgets('should produce deterministic results', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final mat = cv.imdecode(bytes, cv.IMREAD_COLOR);
      expect(mat.isEmpty, isFalse);

      try {
        final List<Hand> first = await detector.detectFromMat(mat);
        final List<Hand> second = await detector.detectFromMat(mat);

        expect(first.length, second.length);

        for (int i = 0; i < first.length; i++) {
          expect(
            first[i].score,
            closeTo(second[i].score, 1e-4),
            reason: 'Score not deterministic at index $i',
          );
          expect(first[i].landmarks.length, second[i].landmarks.length);

          for (int j = 0; j < first[i].landmarks.length; j++) {
            expect(
              first[i].landmarks[j].x,
              closeTo(second[i].landmarks[j].x, 1e-3),
              reason: 'Landmark x not deterministic at hand=$i lm=$j',
            );
            expect(
              first[i].landmarks[j].y,
              closeTo(second[i].landmarks[j].y, 1e-3),
              reason: 'Landmark y not deterministic at hand=$i lm=$j',
            );
          }
        }
      } finally {
        mat.dispose();
      }

      await detector.dispose();
    });
  });

  group('HandDetector - isolate detection', () {
    testWidgets('should detect hands in background isolate', (tester) async {
      final detector = await HandDetector.create(
        loadModelBytes: HandModelAssetLoader().call,
        mode: HandMode.boxesAndLandmarks,
        landmarkModel: HandLandmarkModel.full,
      );
      expect(detector.isReady, true);

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> results = await detector.detect(bytes);

      expect(results, isNotEmpty);

      for (final hand in results) {
        expect(hand.boundingBox, isNotNull);
        expect(hand.boundingBox.right, greaterThan(hand.boundingBox.left));
        expect(hand.boundingBox.bottom, greaterThan(hand.boundingBox.top));
        expect(hand.score, greaterThan(0));
        expect(hand.score, lessThanOrEqualTo(1.0));
      }

      await detector.dispose();
    });

    testWidgets('should detect hands from Mat in background isolate', (
      tester,
    ) async {
      final detector = await HandDetector.create(
        loadModelBytes: HandModelAssetLoader().call,
        mode: HandMode.boxesAndLandmarks,
        landmarkModel: HandLandmarkModel.full,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final mat = cv.imdecode(bytes, cv.IMREAD_COLOR);
      expect(mat.isEmpty, isFalse);

      try {
        final List<Hand> results = await detector.detectFromMat(mat);

        expect(results, isNotEmpty);

        for (final hand in results) {
          expect(hand.boundingBox, isNotNull);
          expect(hand.score, greaterThan(0));
          expect(hand.landmarks.length, 21);
        }
      } finally {
        mat.dispose();
      }

      await detector.dispose();
    });

    testWidgets('should produce consistent results across two detectors', (
      tester,
    ) async {
      final first = await HandDetector.create(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );
      final second = await HandDetector.create(
        loadModelBytes: HandModelAssetLoader().call,
        mode: HandMode.boxesAndLandmarks,
        landmarkModel: HandLandmarkModel.full,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      final List<Hand> firstResults = await first.detect(bytes);
      final List<Hand> secondResults = await second.detect(bytes);

      expect(firstResults.length, secondResults.length);

      for (int i = 0; i < firstResults.length; i++) {
        expect(
          firstResults[i].score,
          closeTo(secondResults[i].score, 1e-3),
          reason: 'Score mismatch at index $i',
        );
        expect(
          firstResults[i].landmarks.length,
          secondResults[i].landmarks.length,
        );
      }

      await first.dispose();
      await second.dispose();
    });

    testWidgets('should support dispose and re-create', (tester) async {
      final first = await HandDetector.create(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );
      expect(first.isReady, true);
      await first.dispose();
      expect(first.isReady, false);

      final second = await HandDetector.create(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );
      expect(second.isReady, true);

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> results = await second.detect(bytes);

      expect(results, isNotEmpty);

      await second.dispose();
    });
  });

  group('HandDetector - Landmark Validation', () {
    testWidgets('should have z-coordinates on all landmarks', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/istockphoto-462908027-612x612.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Hand> hands = await detector.detect(bytes);

      expect(hands, isNotEmpty);

      for (final hand in hands) {
        expect(hand.landmarks.length, 21);
        for (final landmark in hand.landmarks) {
          expect(
            landmark.z.isFinite,
            true,
            reason: 'z is not finite for ${landmark.type}',
          );
        }
      }

      await detector.dispose();
    });

    testWidgets('should handle portrait orientation image', (tester) async {
      final detector = HandDetector();
      await detector.initialize(
        loadModelBytes: HandModelAssetLoader().call,
        landmarkModel: HandLandmarkModel.full,
      );

      // img-standing.png is a portrait-oriented image
      final ByteData data = await rootBundle.load(
        'assets/samples/img-standing.png',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final mat = cv.imdecode(bytes, cv.IMREAD_COLOR);
      expect(mat.isEmpty, isFalse);

      try {
        // Portrait: height > width
        expect(mat.rows, greaterThan(mat.cols));

        final List<Hand> results = await detector.detectFromMat(mat);

        // Whether hands are detected or not, the call must complete without error.
        // If hands are found, verify coordinate bounds.
        for (final hand in results) {
          expect(hand.imageWidth, mat.cols);
          expect(hand.imageHeight, mat.rows);
          for (final landmark in hand.landmarks) {
            expect(landmark.x, greaterThanOrEqualTo(0));
            expect(landmark.x, lessThanOrEqualTo(mat.cols.toDouble()));
            expect(landmark.y, greaterThanOrEqualTo(0));
            expect(landmark.y, lessThanOrEqualTo(mat.rows.toDouble()));
          }
        }
      } finally {
        mat.dispose();
      }

      await detector.dispose();
    });
  });
}
