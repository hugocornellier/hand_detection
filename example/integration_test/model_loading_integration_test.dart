// Generated from the shared model-loading core's integration_test_template.dart
// by gen_wrapper.py --integration-test, then adapted by hand: fill in the
// three HOOK functions below with the package's real detection call.
//
// Run it like the package's other integration tests, for example
//   flutter test integration_test/model_loading_integration_test.dart -d macos
// and on the web with flutter drive and a chromedriver matching Chrome (or,
// without one, `flutter run -d chrome --web-browser-flag=--headless=new
// --target integration_test/model_loading_integration_test.dart`, which
// prints the results). The example app must first run
// `dart run hand_detection:download_models --all` and list the folder
// `assets/hand_detection/models/` under `flutter: assets:` (mode A).

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:integration_test/integration_test.dart';
import 'package:hand_detection/hand_detection.dart';

/// The type of every `loadModelBytes` parameter of the package.
typedef LoadModelBytes = Future<Uint8List> Function(String modelFileName);

/// A small model file (the gesture classifier, 7.6 KB) for the download,
/// cache and mixed-mode tests. Downloaded at runtime in modes C and D, so it
/// must be in the repository (served on the web).
const String testFile = 'canned_gesture_classifier.tflite';

/// A second model file, also in the repository.
const String otherFile = 'gesture_embedder.tflite';

/// A file published only as a release asset ('' when there is none). On the
/// web the default downloader must refuse it with a clear message.
/// hand_detection has none: all four model files are in the repository, so
/// the web test below is skipped.
const String releaseOnlyFile = '';

/// The standard sample image of the package's existing integration tests.
const String sampleImage = 'assets/samples/istockphoto-462908027-612x612.jpg';

/// HOOK: the model files the example app bundles in mode A. Keep it equal
/// to what the CI step `download_models --all` writes.
final List<String> bundledModels = HandModelDownloader.modelFiles;

/// HOOK: runs the package's standard detection on its standard sample
/// image with [loadModelBytes] (null: the package's default, the shared
/// runtime downloader) and returns a result [expectEquivalent] can compare.
///
/// The same call as the existing sample-image test: boxes and landmarks with
/// the full landmark model and no gestures, so it loads exactly
/// [detectionModels].
Future<Object?> runDetection(LoadModelBytes? loadModelBytes) async {
  final detector = HandDetector();
  try {
    await detector.initialize(
      mode: HandMode.boxesAndLandmarks,
      landmarkModel: HandLandmarkModel.full,
      loadModelBytes: loadModelBytes,
    );
    final ByteData data = await rootBundle.load(sampleImage);
    final List<Hand> hands = await detector.detect(data.buffer.asUint8List());
    return hands;
  } finally {
    await detector.dispose();
  }
}

/// HOOK: the models [runDetection] loads; mode B bundles exactly these.
const Set<String> detectionModels = {
  'hand_detection.tflite',
  'hand_landmark_full.tflite',
};

/// Landmark and box coordinates are image pixels (612 x 612 sample); the
/// same model bytes on the same device give the same result, so half a
/// pixel and 0.01 of score leave room only for thread scheduling noise.
const double _pixelTolerance = 0.5;
const double _scoreTolerance = 0.01;

/// HOOK: fails unless [actual] and [expected] are the same detection
/// result, within the tolerances of the package's existing tests.
void expectEquivalent(Object? actual, Object? expected, String mode) {
  expect(expected, isA<List<Hand>>(), reason: '$mode: mode A result');
  expect(actual, isA<List<Hand>>(), reason: mode);
  final a = actual! as List<Hand>;
  final e = expected! as List<Hand>;
  expect(a.length, e.length, reason: '$mode: hand count');
  for (var i = 0; i < a.length; i++) {
    final why = '$mode: hand $i';
    expect(a[i].handedness, e[i].handedness, reason: why);
    expect(a[i].score, closeTo(e[i].score, _scoreTolerance), reason: why);
    final ab = a[i].boundingBox;
    final eb = e[i].boundingBox;
    expect(ab.left, closeTo(eb.left, _pixelTolerance), reason: why);
    expect(ab.top, closeTo(eb.top, _pixelTolerance), reason: why);
    expect(ab.right, closeTo(eb.right, _pixelTolerance), reason: why);
    expect(ab.bottom, closeTo(eb.bottom, _pixelTolerance), reason: why);
    expect(a[i].landmarks.length, e[i].landmarks.length, reason: why);
    for (var k = 0; k < a[i].landmarks.length; k++) {
      final al = a[i].landmarks[k];
      final el = e[i].landmarks[k];
      expect(al.x, closeTo(el.x, _pixelTolerance), reason: '$why lm $k');
      expect(al.y, closeTo(el.y, _pixelTolerance), reason: '$why lm $k');
    }
  }
}

/// HOOK: fails unless [result] matches the expectations the package's
/// existing integration tests hold for the standard sample image (face
/// count, box positions, landmark tolerances, ...).
void expectBaseline(Object? result) {
  expect(result, isA<List<Hand>>());
  final hands = result! as List<Hand>;
  expect(hands, isNotEmpty);
  for (final hand in hands) {
    expect(hand.boundingBox.left, greaterThanOrEqualTo(0));
    expect(hand.boundingBox.top, greaterThanOrEqualTo(0));
    expect(hand.boundingBox.right, greaterThan(hand.boundingBox.left));
    expect(hand.boundingBox.bottom, greaterThan(hand.boundingBox.top));
    expect(hand.score, inInclusiveRange(0.0, 1.0));
    expect(hand.score, greaterThan(0));
    expect(hand.landmarks.length, 21);
    expect(hand.handedness, isIn([Handedness.left, Handedness.right]));
    expect(hand.imageWidth, 612);
    expect(hand.imageHeight, 612);
  }
}

const Duration _noHang = Duration(minutes: 3);

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  Object? bundledResult;

  group('A: every model bundled at build time', () {
    test('each bundled file loads and matches its SHA-256', () async {
      final loader = HandModelAssetLoader(verifyChecksum: true);
      for (final name in bundledModels) {
        final bytes = await loader(name).timeout(_noHang);
        expect(bytes, isNotEmpty, reason: name);
      }
    });

    test('detection works with the asset loader', () async {
      bundledResult = await runDetection(
        HandModelAssetLoader().call,
      ).timeout(_noHang);
      expectBaseline(bundledResult);
    });
  });

  group('B: chosen models bundled, the others absent', () {
    test('detection works with only its own models bundled', () async {
      final bundle = _SubsetBundle(detectionModels);
      final result = await runDetection(
        HandModelAssetLoader(bundle: bundle).call,
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'B');
      expect(bundle.served, isNotEmpty);
    });

    test('an absent model throws the clear exception, no hang', () async {
      final loader = HandModelAssetLoader(
        bundle: _SubsetBundle(detectionModels),
      );
      final absent = HandModelDownloader.modelFiles.firstWhere(
        (name) => !detectionModels.contains(name),
      );
      await _expectMessage(loader(absent), [
        'dart run hand_detection:download_models --models $absent',
        '- assets/hand_detection/models/$absent',
      ]);
    });

    test('the real asset bundle reports a missing file clearly', () async {
      final loader = HandModelAssetLoader(
        directory: 'assets/hand_detection/not_bundled',
      );
      await _expectMessage(loader(testFile), [
        'no asset "assets/hand_detection/not_bundled/$testFile"',
        '--out assets/hand_detection/not_bundled',
      ]);
    });
  });

  group('C: chosen models downloaded at runtime', () {
    setUp(() => HandModelDownloader().clearCache());
    tearDown(() => HandModelDownloader().clearCache());

    test('lazy first use, prefetch, cache, remove and clearCache', () async {
      final events = <String, int>{};
      final client = _CountingClient();
      addTearDown(client.close);
      final downloader = HandModelDownloader(
        httpClient: client,
        onProgress: (name, received, total) =>
            events[name] = (events[name] ?? 0) + 1,
      );
      expect(await downloader.isCached(testFile), isFalse);
      expect(await downloader.isCached(otherFile), isFalse);

      // Lazily, at first use.
      final first = await downloader(testFile).timeout(_noHang);
      expect(first, isNotEmpty);
      expect(events[testFile], greaterThan(0));
      expect(await downloader.isCached(testFile), isTrue);

      // Whenever the app decides.
      await downloader.prefetch([otherFile]).timeout(_noHang);
      expect(events[otherFile], greaterThan(0));
      expect(await downloader.isCached(otherFile), isTrue);
      final requests = client.requests;

      // Served from the cache: a client that throws is never used.
      final offline = HandModelDownloader(httpClient: _ThrowingClient());
      expect(await offline(testFile), first);
      expect(await offline(otherFile), isNotEmpty);
      expect(client.requests, requests);

      await downloader.remove(testFile);
      expect(await downloader.isCached(testFile), isFalse);
      expect(await downloader.isCached(otherFile), isTrue);
      await downloader.clearCache();
      expect(await downloader.isCached(otherFile), isFalse);
    });

    test('detection works with the downloader into a fresh cache', () async {
      final result = await runDetection(
        HandModelDownloader().call,
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'C');
    });

    test('detection works with the default (no loadModelBytes)', () async {
      final result = await runDetection(null).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'default');
    });
  });

  group('D: bundled, downloaded and excluded together', () {
    setUp(() => HandModelDownloader().clearCache());
    tearDown(() => HandModelDownloader().clearCache());

    test('one bundled, one downloaded, one excluded', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final excluded = HandModelDownloader.modelFiles
          .where((name) => name != testFile && name != otherFile)
          .firstOrNull;
      final bundle = _SubsetBundle({testFile});
      final loader = HandModelAssetLoader(
        bundle: bundle,
        fallback: HandModelDownloader(
          httpClient: client,
          allowedModels: {otherFile},
        ).call,
      );

      expect(await loader(testFile), isNotEmpty);
      expect(client.requests, 0, reason: 'bundled: no download');

      expect(await loader(otherFile).timeout(_noHang), isNotEmpty);
      expect(client.requests, greaterThan(0), reason: 'downloaded');

      final before = client.requests;
      if (excluded != null) {
        await _expectMessage(loader(excluded), [
          'excluded by this app\'s configuration',
        ]);
      } else {
        // Only two model files: exclude the first one in a second setup.
        final strict = HandModelAssetLoader(
          bundle: _SubsetBundle(const {}),
          fallback: HandModelDownloader(
            httpClient: client,
            allowedModels: {otherFile},
          ).call,
        );
        await _expectMessage(strict(testFile), [
          'excluded by this app\'s configuration',
        ]);
      }
      expect(client.requests, before, reason: 'excluded: no network');
    });
  });

  group('custom loadModelBytes', () {
    test('detection uses exactly the bytes the app supplies', () async {
      final requested = <String>[];
      final assets = HandModelAssetLoader();
      Future<Uint8List> custom(String name) {
        requested.add(name);
        return assets(name);
      }

      final result = await runDetection(custom).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'custom');
      expect(requested.toSet(), containsAll(detectionModels));
    });

    test('a failing custom loader surfaces its error', () async {
      Future<Uint8List> broken(String name) =>
          Future.error(StateError('custom loader failed for $name'));
      await expectLater(
        runDetection(broken).timeout(_noHang),
        throwsA(predicate((Object e) => '$e'.contains('custom loader failed'))),
      );
    });
  });

  group('web', () {
    test('a release-only file fails with the clear web message', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      await _expectMessage(
        HandModelDownloader(httpClient: client)(releaseOnlyFile),
        ['CORS', '--models $releaseOnlyFile'],
      );
      expect(client.requests, 0);
    }, skip: !kIsWeb || releaseOnlyFile.isEmpty);
  });
}

/// Expects [future] to throw a [HandModelDownloadException] whose
/// text contains every string in [fragments], without hanging.
Future<void> _expectMessage(
  Future<Object?> future,
  List<String> fragments,
) async {
  final Object? error = await future
      .timeout(_noHang)
      .then<Object?>((_) => null, onError: (Object e) => e);
  expect(error, isA<HandModelDownloadException>());
  for (final fragment in fragments) {
    expect('$error', contains(fragment));
  }
}

/// The app's real asset bundle, limited to [models] of the default asset
/// folder: other model files behave as if they were not bundled.
class _SubsetBundle extends CachingAssetBundle {
  _SubsetBundle(this.models);

  final Set<String> models;
  final List<String> served = [];

  @override
  Future<ByteData> load(String key) {
    const folder = 'assets/hand_detection/models/';
    final name = key.startsWith(folder) ? key.substring(folder.length) : '';
    if (!models.contains(name)) {
      return Future.error(FlutterError('Unable to load asset: "$key".'));
    }
    served.add(name);
    return rootBundle.load(key);
  }
}

/// A real HTTP client that counts the requests it sends.
class _CountingClient extends http.BaseClient {
  final http.Client _inner = http.Client();
  int requests = 0;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) {
    requests++;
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
