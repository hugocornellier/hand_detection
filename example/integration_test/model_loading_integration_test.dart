// Model loading on a device and in a browser: every HandModels mode, every
// error reason an app can meet, host fallback, lazy loading (boxes mode and
// gestures) and detection equivalence across modes.
//
// The example app must first bundle its models with
// `dart run hand_detection:download_models` (no flags: --auto, which scans
// lib/ and finds every file the app uses; the example's gesture switch is not
// a constant, so that is all four) and list the folder
// `assets/hand_detection/models/` under `flutter: assets:`. CI does both.
//
//   flutter test integration_test/model_loading_integration_test.dart -d macos
//
// On the web, with a chromedriver matching Chrome on port 4444:
//
//   flutter drive --driver=test_driver/integration_test.dart \
//     --target=integration_test/model_loading_integration_test.dart \
//     -d web-server --browser-name=chrome

import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hand_detection/hand_detection.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:integration_test/integration_test.dart';

/// The palm detector: every configuration loads it.
const String palmFile = 'hand_detection.tflite';

/// The landmark model: `HandMode.boxesAndLandmarks` loads it.
const String landmarkFile = 'hand_landmark_full.tflite';

/// The two gesture models: only `enableGestures: true` loads them.
const String embedderFile = 'gesture_embedder.tflite';
const String classifierFile = 'canned_gesture_classifier.tflite';

/// The models the standard detection (boxes, landmarks, no gestures) loads;
/// mode B bundles exactly these.
final Set<String> detectionModels = HandDetector.modelFilesFor().toSet();

/// The models detection with gestures loads.
final Set<String> gestureModels = HandDetector.modelFilesFor(
  enableGestures: true,
).toSet();

/// A host nothing listens on (connection refused at once).
const String unreachableHost = 'http://127.0.0.1:9/models';

/// A real host that answers 404 for every model file.
const String missingFolderHost =
    'https://raw.githubusercontent.com/hugocornellier/hand_detection/'
    'models-v1/no-such-folder';

/// The Hugging Face default host of this package.
final String huggingFaceHost = HandModels.defaultHosts.firstWhere(
  (host) => host.contains('huggingface.co'),
);

/// The standard sample image of the package's other integration tests.
const String _sampleImage = 'assets/samples/istockphoto-462908027-612x612.jpg';
const Duration _noHang = Duration(minutes: 3);

/// Runs the standard detection (boxes, landmarks and handedness on the
/// sample image; gestures too when [enableGestures]) with [models] (null:
/// the default, [HandModels.bundled]).
Future<List<Hand>> runDetection(
  HandModels? models, {
  HandMode mode = HandMode.boxesAndLandmarks,
  bool enableGestures = false,
}) async {
  final detector = await HandDetector.create(
    models: models,
    mode: mode,
    enableGestures: enableGestures,
  );
  try {
    final data = await rootBundle.load(_sampleImage);
    return await detector.detect(data.buffer.asUint8List());
  } finally {
    await detector.dispose();
  }
}

/// Fails unless [actual] and [expected] are the same detection result.
///
/// The same model bytes on the same backend give the same result, so the
/// tolerances only absorb float rounding: 0.5 px for boxes and landmarks,
/// 0.01 for scores.
void expectEquivalent(List<Hand> actual, List<Hand>? expected, String mode) {
  expect(expected, isNotNull, reason: '$mode: no mode A result');
  final e = expected!;
  expect(actual.length, e.length, reason: '$mode: hand count');
  for (var i = 0; i < actual.length; i++) {
    final why = '$mode: hand $i';
    final a = actual[i];
    expect(a.handedness, e[i].handedness, reason: '$why handedness');
    expect(a.score, closeTo(e[i].score, 0.01), reason: '$why score');
    final ab = a.boundingBox;
    final eb = e[i].boundingBox;
    expect(ab.left, closeTo(eb.left, 0.5), reason: '$why left');
    expect(ab.top, closeTo(eb.top, 0.5), reason: '$why top');
    expect(ab.right, closeTo(eb.right, 0.5), reason: '$why right');
    expect(ab.bottom, closeTo(eb.bottom, 0.5), reason: '$why bottom');
    expect(a.landmarks.length, e[i].landmarks.length, reason: why);
    for (var k = 0; k < a.landmarks.length; k++) {
      final al = a.landmarks[k];
      final el = e[i].landmarks[k];
      expect(al.x, closeTo(el.x, 0.5), reason: '$why landmark $k x');
      expect(al.y, closeTo(el.y, 0.5), reason: '$why landmark $k y');
    }
  }
}

/// The expectations the package's sample-image test holds: at least one
/// hand, each with a valid box, 21 landmarks and a handedness.
void expectBaseline(List<Hand> hands) {
  expect(hands, isNotEmpty, reason: 'sample image: at least one hand');
  for (final hand in hands) {
    final box = hand.boundingBox;
    expect(box.left, greaterThanOrEqualTo(0));
    expect(box.top, greaterThanOrEqualTo(0));
    expect(box.right, greaterThan(box.left));
    expect(box.bottom, greaterThan(box.top));
    expect(hand.score, greaterThan(0));
    expect(hand.score, lessThanOrEqualTo(1.0));
    expect(hand.landmarks, hasLength(21));
    expect(hand.handedness, isIn([Handedness.left, Handedness.right]));
  }
}

/// Fails unless [bytes] are exactly the published [name].
void expectVerified(String name, Uint8List bytes) {
  final entry = HandModels.files.firstWhere((f) => f.name == name);
  expect(bytes.length, entry.sizeBytes, reason: name);
  expect(sha256.convert(bytes).toString(), entry.sha256, reason: name);
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  List<Hand>? bundledResult;

  Future<void> clearDownloads() => HandModels.download().clearCache();

  group('A: models bundled by download_models --auto', () {
    test('every file the app uses is bundled and verified', () async {
      final models = HandModels.bundled();
      final names = HandModels.files.map((f) => f.name).toList();
      // The example's gesture switch is not a constant, so --auto bundles
      // all four files.
      expect(await models.missing(names), isEmpty);
      for (final name in names) {
        expectVerified(name, await models.load(name).timeout(_noHang));
      }
    });

    test('detection works with the bundled models', () async {
      bundledResult = await runDetection(HandModels.bundled()).timeout(_noHang);
      expectBaseline(bundledResult!);
    });

    test('the default (no models argument) is the bundled mode', () async {
      final result = await runDetection(null).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'default');
    });
  });

  group('B: only the chosen models bundled (--models)', () {
    test('detection works with only its own models bundled', () async {
      final bundle = _SubsetBundle(detectionModels);
      final result = await runDetection(
        HandModels.bundled(bundle: bundle),
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'B');
      expect(bundle.served.toSet(), detectionModels);
    });

    test('an unbundled model fails with notBundled and the fix', () async {
      final models = HandModels.bundled(bundle: _SubsetBundle(detectionModels));
      expect(await models.missing([embedderFile, palmFile]), [embedderFile]);
      final error = await _failure(models.load(embedderFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(error.file, embedderFile);
      expect(
        error.message,
        contains('dart run hand_detection:download_models --models '),
      );
      expect(error.message, contains('- assets/hand_detection/models/'));
    });

    test('gestures need their own models: notBundled without them', () async {
      final models = HandModels.bundled(bundle: _SubsetBundle(detectionModels));
      final error = await _failure(runDetection(models, enableGestures: true));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(error.file, isIn([embedderFile, classifierFile]));
    });

    test('the real asset bundle reports a missing folder clearly', () async {
      final models = HandModels.bundled(
        directory: 'assets/hand_detection/not_bundled',
      );
      expect(await models.isAvailable(palmFile), isFalse);
      final error = await _failure(models.load(palmFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(
        error.message,
        contains('--out assets/hand_detection/not_bundled'),
      );
    });
  });

  group('lazy loading: only what the configuration uses', () {
    Future<Set<String>> requestedBy({
      HandMode mode = HandMode.boxesAndLandmarks,
      bool enableGestures = false,
    }) async {
      final requested = <String>{};
      final bundled = HandModels.bundled();
      final models = HandModels.custom((name) {
        requested.add(name);
        return bundled.load(name);
      });
      final hands = await runDetection(
        models,
        mode: mode,
        enableGestures: enableGestures,
      ).timeout(_noHang);
      expect(hands, isNotEmpty);
      return requested;
    }

    test('boxes mode loads only the palm detector', () async {
      expect(await requestedBy(mode: HandMode.boxes), {palmFile});
      expect(HandDetector.modelFilesFor(mode: HandMode.boxes), [palmFile]);
    });

    test('landmarks without gestures load no gesture model', () async {
      expect(await requestedBy(), detectionModels);
      expect(detectionModels, {palmFile, landmarkFile});
    });

    test('gestures load the two gesture models', () async {
      expect(await requestedBy(enableGestures: true), gestureModels);
      expect(gestureModels, {
        palmFile,
        landmarkFile,
        embedderFile,
        classifierFile,
      });
    });

    test('gestures with boxes mode load no gesture model', () async {
      expect(await requestedBy(mode: HandMode.boxes, enableGestures: true), {
        palmFile,
      });
    });
  });

  group('C: models downloaded at runtime', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('download with progress, cache, remove and clearCache', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = HandModels.download(httpClient: client);
      final names = [classifierFile, embedderFile];
      expect(await models.missing(names), names);

      final events = <ModelDownloadProgress>[];
      await models.download(names, onProgress: events.add).timeout(_noHang);
      expect(events, isNotEmpty);
      expect(events.last.fraction, 1.0);
      expect(events.last.bytes, events.last.totalBytes);
      for (var i = 1; i < events.length; i++) {
        expect(
          events[i].fraction,
          greaterThanOrEqualTo(events[i - 1].fraction),
          reason: 'progress never goes back',
        );
      }
      expect(events.map((e) => e.file).toSet(), names.toSet());
      expect(await models.missing(names), isEmpty);
      final requests = client.requests;
      expect(requests, 2);

      // Served from the cache: a client that throws is never used.
      final offline = HandModels.download(httpClient: _ThrowingClient());
      expectVerified(classifierFile, await offline.load(classifierFile));
      expectVerified(embedderFile, await offline.load(embedderFile));

      // Nothing left to download: one final event at 1.0, no request.
      final again = <ModelDownloadProgress>[];
      await models.download(names, onProgress: again.add);
      expect(again.single.fraction, 1.0);
      expect(client.requests, requests);

      await models.remove(classifierFile);
      expect(await models.isAvailable(classifierFile), isFalse);
      expect(await models.isAvailable(embedderFile), isTrue);
      await models.clearCache();
      expect(await models.isAvailable(embedderFile), isFalse);
    });

    test('concurrent loads of one file share one download', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = HandModels.download(httpClient: client);
      final results = await Future.wait([
        models.load(classifierFile),
        models.load(classifierFile),
        models.load(classifierFile),
      ]).timeout(_noHang);
      expect(client.requests, 1);
      for (final bytes in results) {
        expectVerified(classifierFile, bytes);
      }
    });

    test('detection works with downloads into a fresh cache', () async {
      final result = await runDetection(HandModels.download()).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'C');
    });
  });

  group('D: bundled, downloaded and excluded together', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('one bundled, one downloaded, one excluded (notAllowed)', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = HandModels.bundledThenDownload(
        bundle: _SubsetBundle({palmFile}),
        allowedModels: {classifierFile},
        httpClient: client,
      );

      expectVerified(palmFile, await models.load(palmFile));
      expect(client.requests, 0, reason: 'bundled: no download');

      expectVerified(
        classifierFile,
        await models.load(classifierFile).timeout(_noHang),
      );
      expect(client.requests, 1, reason: 'downloaded');

      final error = await _failure(models.load(landmarkFile));
      expect(error.reason, ModelErrorReason.notAllowed);
      expect(error.file, landmarkFile);
      expect(error.message, contains('excluded'));
      expect(client.requests, 1, reason: 'excluded: no network');

      // The detector needs the excluded landmark model, so it fails the
      // same way.
      final detection = await _failure(runDetection(models));
      expect(detection.reason, ModelErrorReason.notAllowed);
      expect(client.requests, 1, reason: 'excluded: still no network');
    });

    test('gesture models downloaded on top of bundled detection', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final bundle = _SubsetBundle(detectionModels);
      final models = HandModels.bundledThenDownload(
        bundle: bundle,
        allowedModels: {embedderFile, classifierFile},
        httpClient: client,
      );
      final result = await runDetection(
        models,
        enableGestures: true,
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'D gestures');
      expect(bundle.served.toSet(), detectionModels);
      expect(client.urls.map((u) => u.pathSegments.last).toSet(), {
        embedderFile,
        classifierFile,
      });
    });
  });

  group('custom loader', () {
    test('detection uses exactly the bytes the app supplies', () async {
      final requested = <String>[];
      final bundled = HandModels.bundled();
      final models = HandModels.custom((name) {
        requested.add(name);
        return bundled.load(name);
      });
      final result = await runDetection(models).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'custom');
      expect(requested.toSet(), detectionModels);
    });

    test('a failing custom loader surfaces its own error', () async {
      final models = HandModels.custom(
        (name) => Future.error(StateError('custom loader failed for $name')),
      );
      await expectLater(
        runDetection(models).timeout(_noHang),
        throwsA(predicate((Object e) => '$e'.contains('custom loader failed'))),
      );
    });
  });

  group('errors and host fallback', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('wrong bytes from a custom host fail with checksumMismatch', () async {
      final wrong = MockClient(
        (request) async => http.Response.bytes(List.filled(1000, 7), 200),
      );
      final models = HandModels.download(
        hosts: const ['https://models.example.com/hand'],
        attemptsPerHost: 2,
        httpClient: wrong,
      );
      final error = await _failure(models.load(classifierFile));
      expect(error.reason, ModelErrorReason.checksumMismatch);
      expect(error.file, classifierFile);
      expect(error.attempts, hasLength(2));
      expect(
        error.attempts.map((a) => a.reason),
        everyElement(ModelErrorReason.checksumMismatch),
      );
      expect(error.message, contains('models.example.com'));
      expect(
        await models.isAvailable(classifierFile),
        isFalse,
        reason: 'not cached',
      );
    });

    test('Hugging Face alone serves every file', () async {
      final models = HandModels.download(hosts: [huggingFaceHost]);
      for (final name in [classifierFile, embedderFile]) {
        expectVerified(name, await models.load(name).timeout(_noHang));
      }
    });

    test('an unreachable first host falls back to Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = HandModels.download(
        hosts: [unreachableHost, huggingFaceHost],
        attemptsPerHost: 1,
        httpClient: client,
      );
      expectVerified(
        classifierFile,
        await models.load(classifierFile).timeout(_noHang),
      );
      expect(client.urls, hasLength(2));
      expect(client.urls.first.host, '127.0.0.1');
      expect(client.urls.last.host, 'huggingface.co');
    });

    test('a 404 on the first host falls back to Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = HandModels.download(
        hosts: [missingFolderHost, huggingFaceHost],
        httpClient: client,
      );
      expectVerified(
        classifierFile,
        await models.load(classifierFile).timeout(_noHang),
      );
      // A 404 is not retried: one request per host.
      expect(client.urls, hasLength(2));
      expect(client.urls.first.host, 'raw.githubusercontent.com');
      expect(client.urls.last.host, 'huggingface.co');
    });

    test('a file no configured host carries fails with notFound', () async {
      final models = HandModels.download(hosts: const [missingFolderHost]);
      final error = await _failure(models.load(classifierFile));
      expect(error.reason, ModelErrorReason.notFound);
      expect(error.file, classifierFile);
    });

    test('an unreachable host alone fails with offline', () async {
      final models = HandModels.download(
        hosts: const [unreachableHost],
        attemptsPerHost: 1,
      );
      final error = await _failure(models.load(classifierFile));
      expect(error.reason, ModelErrorReason.offline);
      expect(error.file, classifierFile);
    });
  });
}

/// The [HandModelException] [future] fails with, without hanging.
Future<HandModelException> _failure(Future<Object?> future) async {
  final Object? error = await future
      .timeout(_noHang)
      .then<Object?>((_) => null, onError: (Object e) => e);
  expect(error, isA<HandModelException>());
  return error! as HandModelException;
}

/// The app's real asset bundle, limited to [models] of the default asset
/// folder: other model files behave as if they were not bundled. It has no
/// asset manifest, so the provider checks each file by loading it.
class _SubsetBundle extends CachingAssetBundle {
  _SubsetBundle(this.models);

  static const String _folder = 'assets/hand_detection/models/';

  final Set<String> models;
  final List<String> served = [];

  @override
  Future<ByteData> load(String key) async {
    if (key.startsWith(_folder)) {
      final name = key.substring(_folder.length);
      if (models.contains(name)) {
        served.add(name);
        return rootBundle.load(key);
      }
    }
    throw FlutterError('Unable to load asset: "$key".');
  }
}

/// A real HTTP client that records the URLs it requests.
class _CountingClient extends http.BaseClient {
  final http.Client _inner = http.Client();
  final List<Uri> urls = [];

  int get requests => urls.length;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) {
    urls.add(request.url);
    return _inner.send(request);
  }

  @override
  void close() => _inner.close();
}

/// A client that fails every request, to prove a load used no network.
class _ThrowingClient extends http.BaseClient {
  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) =>
      throw StateError('network used for ${request.url}');
}
