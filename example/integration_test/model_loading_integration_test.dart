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

// sha256Hex is the package's own SHA-256, not part of its public API.
// ignore_for_file: implementation_imports

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_litert/model_loading.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hand_detection/hand_detection.dart';
import 'package:integration_test/integration_test.dart';
import 'package:path_provider/path_provider.dart';

import 'model_loading_files.dart';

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

/// Skips a test that needs a file system (the web keeps downloads in Cache
/// Storage).
const Object _nativeOnly = kIsWeb ? 'native platforms only' : false;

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
  expect(sha256Hex(bytes), entry.sha256, reason: name);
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
      final fetcher = _CountingFetcher();
      final models = HandModels.download(fetcher: fetcher);
      final names = [classifierFile, landmarkFile];
      expect(await models.missing(names), names);

      final events = <ModelDownloadProgress>[];
      await models.download(names, onProgress: events.add).timeout(_noHang);
      expect(events, isNotEmpty);
      expect(events.last.fraction, 1.0);
      // The body is streamed: progress moves while the 5.5 MB landmark model
      // arrives (the 8 KB classifier can come in a single chunk).
      final partial = events.where(
        (e) => e.file == landmarkFile && e.fileBytes < e.fileTotal,
      );
      expect(partial.length, greaterThan(1), reason: '$landmarkFile progress');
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
      final folder = await models.debugCacheDirectory(classifierFile);
      if (kIsWeb) {
        expect(folder, isNull, reason: 'the web uses Cache Storage');
      } else {
        for (final name in names) {
          expect(
            fileLength('$folder$pathSeparator$name'),
            HandModels.files.firstWhere((f) => f.name == name).sizeBytes,
            reason: '$name stored in the default folder',
          );
        }
      }
      final requests = fetcher.requests;
      expect(requests, 2);

      // Served from the cache: a fetcher that throws is never used.
      final offline = HandModels.download(fetcher: _ThrowingFetcher());
      expectVerified(classifierFile, await offline.load(classifierFile));
      expectVerified(landmarkFile, await offline.load(landmarkFile));

      // Nothing left to download: one final event at 1.0, no request.
      final again = <ModelDownloadProgress>[];
      await models.download(names, onProgress: again.add);
      expect(again.single.fraction, 1.0);
      expect(fetcher.requests, requests);

      await models.remove(classifierFile);
      expect(await models.isAvailable(classifierFile), isFalse);
      expect(await models.isAvailable(landmarkFile), isTrue);
      if (kIsWeb) {
        await models.clearCache();
        expect(await models.isAvailable(landmarkFile), isFalse);
        return;
      }
      // clearCache removes the package's model files and partial downloads
      // of them, and nothing else in the folder.
      final foreign = '$folder${pathSeparator}app_file.txt';
      writeBytes(foreign, 'kept'.codeUnits);
      final part = '$folder$pathSeparator$classifierFile.4242.9f3a.part';
      writeBytes(part, [0]);
      await models.clearCache();
      expect(await models.isAvailable(landmarkFile), isFalse);
      expect(fileExists('$folder$pathSeparator$landmarkFile'), isFalse);
      expect(fileExists(part), isFalse, reason: 'partial download removed');
      expect(readBytes(foreign), 'kept'.codeUnits, reason: 'other file kept');
      deleteFile(foreign);
    });

    test('clearCache keeps the app files of a cacheDirectory folder', () async {
      // An app folder passed as is, with the app's own files in it.
      final appFolder = createTempFolder('app_folder_');
      addTearDown(() => deleteFolder(appFolder));
      String inFolder(String name) => '$appFolder$pathSeparator$name';
      writeBytes(inFolder('notes.txt'), 'the app own file'.codeUnits);
      createFolder(inFolder('photos'));
      final photo = '${inFolder('photos')}$pathSeparator$classifierFile';
      writeBytes(photo, [7]);

      final fetcher = _CountingFetcher();
      final models = HandModels.download(
        cacheDirectory: appFolder,
        fetcher: fetcher,
      );
      await models.download([classifierFile]).timeout(_noHang);
      expect(fileExists(inFolder(classifierFile)), isTrue);
      await models.clearCache();
      expect(await models.isAvailable(classifierFile), isFalse);
      expect(fileExists(inFolder(classifierFile)), isFalse);
      expect(readBytes(inFolder('notes.txt')), 'the app own file'.codeUnits);
      expect(readBytes(photo), [7]);
      // Downloads work again after clearCache.
      expectVerified(
        classifierFile,
        await models.load(classifierFile).timeout(_noHang),
      );
      expect(fetcher.requests, 2);
    }, skip: _nativeOnly);

    test('concurrent loads of one file share one download', () async {
      final fetcher = _CountingFetcher();
      final models = HandModels.download(fetcher: fetcher);
      final results = await Future.wait([
        models.load(classifierFile),
        models.load(classifierFile),
        models.load(classifierFile),
      ]).timeout(_noHang);
      expect(fetcher.requests, 1);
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
      final fetcher = _CountingFetcher();
      final models = HandModels.bundledThenDownload(
        bundle: _SubsetBundle({palmFile}),
        allowedModels: {classifierFile},
        fetcher: fetcher,
      );

      expectVerified(palmFile, await models.load(palmFile));
      expect(fetcher.requests, 0, reason: 'bundled: no download');

      expectVerified(
        classifierFile,
        await models.load(classifierFile).timeout(_noHang),
      );
      expect(fetcher.requests, 1, reason: 'downloaded');

      final error = await _failure(models.load(landmarkFile));
      expect(error.reason, ModelErrorReason.notAllowed);
      expect(error.file, landmarkFile);
      expect(error.message, contains('excluded'));
      expect(fetcher.requests, 1, reason: 'excluded: no network');

      // The detector needs the excluded landmark model, so it fails the
      // same way.
      final detection = await _failure(runDetection(models));
      expect(detection.reason, ModelErrorReason.notAllowed);
      expect(fetcher.requests, 1, reason: 'excluded: still no network');
    });

    test('gesture models downloaded on top of bundled detection', () async {
      final fetcher = _CountingFetcher();
      final bundle = _SubsetBundle(detectionModels);
      final models = HandModels.bundledThenDownload(
        bundle: bundle,
        allowedModels: {embedderFile, classifierFile},
        fetcher: fetcher,
      );
      final result = await runDetection(
        models,
        enableGestures: true,
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'D gestures');
      expect(bundle.served.toSet(), detectionModels);
      expect(fetcher.urls.map((u) => u.pathSegments.last).toSet(), {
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

  group('app folder', () {
    test('the default cache folder of this platform', () async {
      final sep = pathSeparator;
      final tail = '${sep}hand_detection${sep}models-v1';
      final support = (await getApplicationSupportDirectory()).path;
      // Printed first, so a failing folder lookup still shows the inputs.
      // ignore: avoid_print
      print(
        'APP FOLDER ${defaultTargetPlatform.name} inputs: '
        'path_provider=$support systemTemp=$systemTempPath '
        'exe=$resolvedExecutable '
        'environment=${environment.length} variables',
      );
      final folder = await HandModels.download().debugCacheDirectory(palmFile);
      final again = await HandModels.bundledThenDownload().debugCacheDirectory(
        classifierFile,
      );
      // ignore: avoid_print
      print(
        'APP FOLDER ${defaultTargetPlatform.name}: core=$folder '
        'path_provider=$support systemTemp=$systemTempPath '
        'exe=$resolvedExecutable',
      );
      expect(folder, isNotNull);
      expect(again, folder, reason: 'the same in two providers');
      expect(await HandModels.bundled().debugCacheDirectory(palmFile), isNull);
      final env = environment;
      final String expected;
      switch (defaultTargetPlatform) {
        case TargetPlatform.android:
        case TargetPlatform.iOS:
        case TargetPlatform.macOS:
          // On macOS this is ~/Library/Application Support/<bundle id>, the
          // id read from the app's Info.plist.
          expected = support;
        case TargetPlatform.windows:
          expected = '${env['LOCALAPPDATA']}\\hand_detection_example';
        default:
          final xdg = env['XDG_DATA_HOME'];
          final base = xdg != null && xdg.startsWith('/')
              ? xdg
              : '${env['HOME']}/.local/share';
          expected = '$base/hand_detection_example';
      }
      expect(folder, '$expected$tail');
      if (defaultTargetPlatform == TargetPlatform.macOS) {
        expect(support, endsWith('/com.example.handDetectionExample'));
      }

      // Writable: the cache can create the folder and a file in it.
      final probe = '$folder${sep}write_probe.txt';
      writeBytes(probe, 'ok'.codeUnits);
      expect(readBytes(probe), 'ok'.codeUnits);
      deleteFile(probe);
    }, skip: _nativeOnly);
  });

  group('errors and host fallback', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('wrong bytes from a custom host fail with checksumMismatch', () async {
      final models = HandModels.download(
        hosts: const ['https://models.example.com/hand'],
        attemptsPerHost: 2,
        fetcher: _WrongBytesFetcher(),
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
      final fetcher = _CountingFetcher();
      final models = HandModels.download(
        hosts: [unreachableHost, huggingFaceHost],
        attemptsPerHost: 1,
        fetcher: fetcher,
      );
      expectVerified(
        classifierFile,
        await models.load(classifierFile).timeout(_noHang),
      );
      expect(fetcher.urls, hasLength(2));
      expect(fetcher.urls.first.host, '127.0.0.1');
      expect(fetcher.urls.last.host, 'huggingface.co');
    });

    test('a 404 on the first host falls back to Hugging Face', () async {
      final fetcher = _CountingFetcher();
      final models = HandModels.download(
        hosts: [missingFolderHost, huggingFaceHost],
        fetcher: fetcher,
      );
      expectVerified(
        classifierFile,
        await models.load(classifierFile).timeout(_noHang),
      );
      // A 404 is not retried: one request per host.
      expect(fetcher.urls, hasLength(2));
      expect(fetcher.urls.first.host, 'raw.githubusercontent.com');
      expect(fetcher.urls.last.host, 'huggingface.co');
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

/// The built-in fetcher, recording the URL of each download.
///
/// The loader asks a host again after a failure that may go away (a network
/// error, a timeout, HTTP 408, 429 or 5xx), and the real hosts have those now
/// and then. Such a retry is still the same download, so it is not recorded
/// again. Any other repeated request is, a second one after a 404 included.
class _CountingFetcher extends ModelFetcher {
  final ModelFetcher _inner = ModelFetcher.platform();
  final List<Uri> urls = [];
  final Set<Uri> _mayRetry = {};

  int get requests => urls.length;

  @override
  Future<ModelFetchResponse> get(Uri uri) async {
    if (!_mayRetry.remove(uri)) urls.add(uri);
    final ModelFetchResponse response;
    try {
      response = await _inner.get(uri);
    } catch (_) {
      _mayRetry.add(uri);
      rethrow;
    }
    final status = response.statusCode;
    if (status == 408 || status == 429 || status >= 500) _mayRetry.add(uri);
    return ModelFetchResponse(
      statusCode: status,
      contentLength: response.contentLength,
      body: response.body.handleError((Object error, StackTrace stack) {
        _mayRetry.add(uri);
        Error.throwWithStackTrace(error, stack);
      }),
    );
  }
}

/// A fetcher that fails every request, to prove a load used no network.
class _ThrowingFetcher extends ModelFetcher {
  @override
  Future<ModelFetchResponse> get(Uri uri) =>
      throw StateError('network used for $uri');
}

/// A fetcher that answers every request with 1000 wrong bytes.
class _WrongBytesFetcher extends ModelFetcher {
  @override
  Future<ModelFetchResponse> get(Uri uri) async => ModelFetchResponse(
    statusCode: 200,
    contentLength: 1000,
    body: Stream.value(List.filled(1000, 7)),
  );
}
