## 5.0.3

* Requires dartcv4 2.3.3 or newer, which fixes a rare random crash in OpenCV
  calls such as resize (memory freed too early, opencv_dart issue #464).
* Apps whose `pubspec.lock` holds an older dartcv4 get the fix with
  `flutter pub upgrade`. No API change.

## 5.0.2

* Uses the model loading core in flutter_litert 4.5.0; the package's own copy
  is removed. No breaking change.
* Depends on `flutter_litert` ^4.5.0. What apps gain from it: on Android, iOS,
  macOS, Linux and Windows a download streams to disk instead of memory, and a
  cut download resumes where it stopped, also after an app restart. The
  `download()` and `bundledThenDownload()` constructors take two new optional
  parameters, `headerTimeout` and `onCacheWriteFailed` (web).
* The model loading types (`ModelException`, `ModelFile`, ...) are now the same
  in every detection package on flutter_litert 4.5.0, so an app that imports
  two of them no longer needs an import prefix for these names.
* Example: camera_desktop 3.0.0. Windows camera overlays are no longer
  mirrored a second time, since 3.0.0 mirrors Windows frames like macOS and
  Linux. The live camera keeps asking for BGRA frames on desktop.

## 5.0.1

* No more `crypto`, `http` or `path_provider` dependency. The SHA-256 check
  is built in, downloads use `dart:io`'s `HttpClient` on native platforms and
  the browser's `fetch` on the web, and the cache folder is found without a
  plugin.
* Breaking for code that passed `httpClient:` to `HandModels.download()`
  or `HandModels.bundledThenDownload()`: it is replaced by `fetcher:`, a
  `ModelFetcher` (one GET returning the status code, the content length and
  the body as a byte stream). Wrap your own HTTP client in a `ModelFetcher`
  to keep using it; see "fetcher" in the README.
* The download cache moved on Windows and Linux (on Android, iOS and macOS
  it is the same folder as before): Windows
  `%LOCALAPPDATA%\<executable name>`, Linux `$XDG_DATA_HOME` or
  `~/.local/share` plus the executable name, each followed by
  `hand_detection/models-v1`. Files cached by 5.0.0 there are downloaded
  once more; the old folder is left on disk.
* Download progress now updates while each file arrives on the web too.
* `clearCache()` now removes only the package's own model files (before, it
  removed every file in the cache folder, including a folder passed as
  `cacheDirectory`).
* The README documents every model loading option: the `download_models`
  flags and how `--auto` decides, every `HandModels.download()` option, the cache
  folder on each platform, every error reason with what to do, and the
  platform notes.
* Depends on `flutter_litert` ^4.4.0.

## 5.0.0

The package no longer ships its model files (the pub archive drops 8.4 MB).
By default an app bundles the models its code uses at build time with one
command, and `initialize()` reads them with no network at runtime. Runtime
downloads, mixes and custom sources are opt-in. See "Getting the models" in
the README.

### Breaking

* The `.tflite` files are no longer package assets. Run
  `dart run hand_detection:download_models` in your app: it finds the models
  your code uses, downloads them into `assets/hand_detection/models/`
  (SHA-256 checked) and adds that folder to your `pubspec.yaml`. Without it,
  `initialize()` throws a `HandModelException` (`notBundled`) that gives the
  exact command.
* `HandDetector.create()` and `HandDetector.initialize()` take a new
  `HandModels? models` parameter (default `HandModels.bundled()`). Existing
  calls compile unchanged.
* `initialize()` now loads only the models the configuration uses:
  `HandMode.boxes` loads only the palm detector (it used to load the landmark
  model too), and the two gesture models load only when `enableGestures` is
  true, as before.
* `PalmDetector`, `HandLandmarkModel`, `GestureRecognizer` and their web
  counterparts (internal classes under `lib/src/`) lost their asset-path
  `initialize()`; use `initializeFromBuffer()` / `initializeFromBuffers()`
  (the web classes' `initialize` now takes the model bytes).

### Added

* `HandModels`, the one way the detector gets its model files:
  * `HandModels.bundled({directory, bundle})` (default): app assets only,
    never the network.
  * `HandModels.download({hosts, allowedModels, cacheDirectory,
    attemptsPerHost, timeout, httpClient})`: downloads, verifies and caches
    files, trying each host in order with retries (1 s, 2 s, 4 s backoff).
    Default hosts: the GitHub `models-v1` release, then the Hugging Face
    mirror (on the web: `raw.githubusercontent.com`, then Hugging Face, both
    with CORS).
  * `HandModels.bundledThenDownload({...})`: bundled files first, then the
    files in `allowedModels` downloaded; anything else fails with
    `notAllowed`, without network.
  * `HandModels.custom(load)`: bytes from your own source.
  * Instance methods `load`, `missing`, `download(files, onProgress:)`
    (overall progress, its last event always reaches a fraction of 1.0),
    `isAvailable`, `remove`, `clearCache`; statics `HandModels.files` (name,
    size, SHA-256, description) and `HandModels.defaultHosts`.
* `HandModelException` with `reason` (`ModelErrorReason`: `notBundled`,
  `notAllowed`, `offline`, `timeout`, `notFound`, `httpError`,
  `checksumMismatch`, `cacheWriteFailed`), `file`, `attempts` and a message
  whose first line sums up every attempt and then says what to fix.
* `ModelDownloadProgress` (file, file index and count, file and total bytes,
  `fraction`).
* `dart run hand_detection:download_models`: with no flags it scans your
  `lib/` for the hand_detection API you use and bundles only those models,
  printing why (a non-constant choice bundles every model it could need).
  Flags: `--models a,b`, `--all`, `--list`, `--out`, `--force`, `--host <url>`
  (repeatable), `--no-pubspec`.
* `HandDetector.modelFilesFor(mode:, enableGestures:)`: the files a
  configuration loads.
* `HandDetector.initializeFromBuffers()` takes `handLandmarkBytes` as
  optional; it is required only in `HandMode.boxesAndLandmarks`.
* The detector registers the models' `NOTICE` with Flutter's
  `LicenseRegistry` ("hand_detection models") the first time it loads
  models, so `showLicensePage` lists it.

### Licences

* **Model sources and licences are now documented.** The README has a new
  "Model sources and licences" table (exact upstream file, licence, our
  changes, SHA-256) and the package has a `NOTICE` file. All four models are
  Google MediaPipe models under Apache 2.0, as before; nothing about their
  licence changed. `hand_detection.tflite` is MediaPipe's
  `palm_detection_full.tflite`, renamed. Apps that bundle or download the
  models should show the `NOTICE` in their licences screen.

### Migration from 4.x

* Run `dart run hand_detection:download_models` once in your app (again
  whenever you change which models your code uses), then keep calling
  `HandDetector.create()` or `initialize()` as before. That is all most apps
  need.
* To skip the build step and download the models at runtime instead:

  ```dart
  final models = HandModels.download();
  await models.download(
    HandDetector.modelFilesFor(enableGestures: true),
    onProgress: (p) => print(p.fraction),
  );
  final detector = await HandDetector.create(
    models: models,
    enableGestures: true,
  );
  ```

  Runtime downloads need the `INTERNET` permission in Android release builds
  and the `com.apple.security.network.client` entitlement on sandboxed macOS.
* You called `initialize()` on `PalmDetector`, `HandLandmarkModel` or
  `GestureRecognizer` directly: load the bytes with `HandModels` and call
  `initializeFromBuffer()` / `initializeFromBuffers()`.

## 4.3.2

* Ready for Flutter 3.50: the package analyzes clean again now that
  Flutter deprecates `package:flutter/material.dart`, so pub.dev keeps its
  static analysis points.
* Removed the plugin's unused Android Gradle project. Android has always
  used the Dart plugin class, so the Gradle project was never built. This
  clears pub.dev's "Legacy Kotlin configuration" note.
* The example app builds on Flutter 3.50 (Gradle 9.5.0, AGP 9.3.1,
  Kotlin 2.4.20).
* The example app's Linux build configures with CMake 4 again: its plugin
  tests use googletest 1.14.0.
* Depend on `flutter_litert ^4.1.1` (was `^3.9.2`). This package's API is
  unchanged, but flutter_litert 4.x needs Android `minSdk` 24 and iOS 15.0,
  Flutter's defaults for new apps.
* Android: flutter_litert 4.0.0 removed the Interpreter GPU delegate, so
  `PerformanceConfig.gpu()` runs XNNPACK there. Use `useCompiledModel: true`
  for the GPU on Android. The README's acceleration notes now say so.
* No API changes.

## 4.3.1

* `detectFromCameraImage` now reads a desktop frame's byte order from
  `CameraImage.format.raw` instead of assuming BGRA only on macOS, so camera
  streams decode correctly on camera_desktop 2.0.0 (BGRA on every desktop
  platform) as well as 1.x (RGBA on Linux and Windows). Linux and Windows
  frames from camera_desktop 2.0.0 were previously decoded with red and blue
  swapped. Other `format.raw` values keep the old default, and an explicit
  `isBgra` still wins, so drop any `isBgra: Platform.isMacOS` you pass.
* Depend on `flutter_litert ^3.9.2`, which provides the frame-based default.
* The example app depends on `camera_desktop ^2.0.0`.
* No API changes.

## 4.3.0

* Depend on `flutter_litert ^3.9.1`, which updates Android's CompiledModel
  runtime to LiteRT Next 2.2.0 and the web runtime to LiteRT.js 2.5.3.
* The example app depends on `camera_desktop ^1.2.2`.
* No API changes.

## 4.2.0

* Depend on `flutter_litert ^3.9.0`, `opencv_dart ^2.2.2`, `dartcv4 ^2.3.1`, and
  `meta ^1.19.0`. The direct `dartcv4` constraint exists only so resolution can
  never keep a `dartcv4` release whose iOS CMake hook hardcodes a 12.0
  deployment target, which Xcode 27 rejects; no Dart source imports it.
* Also require `hooks ^2.0.0`. The `dartcv4 2.3.1` link hook uses the hooks 2.x
  `LinkInput` API but still accepts hooks 1.x, so a lockfile that kept hooks
  1.x failed every profile and release build with a `recordedUses` compile
  error. The floor makes `pub get` move `hooks` forward (and with it
  `code_assets` and `objective_c`). No Dart source imports it either.
* Raise the floors to Dart 3.10 and Flutter 3.47.5. Earlier Flutter releases
  pin `meta 1.18.0` through `flutter_test`, which cannot coexist with
  `dartcv4 2.3.1`.
* Building for iOS with Xcode 27 needs an iOS 15 deployment target. Set the
  Runner target (and `platform :ios` in the Podfile) to 15.0 or newer and add
  this to the app's `pubspec.yaml`; hook user-defines are only honoured from
  the root package, so a dependency cannot supply it for you:

  ```yaml
  hooks:
    user_defines:
      dartcv4:
        ios:
          deployment_target: '15.0'
  ```

  Run `flutter clean` afterwards so the cached OpenCV build is regenerated.
* No API changes. Verified with the hosted `flutter_litert 3.9.0` on macOS 27,
  Xcode 27, and the iOS 27 simulator.

## 4.1.0

* **Default precision is now `Precision.fp32` instead of `fp16`.** This changes
  numeric output. `flutter_litert` 3.8.0 changed its own default for the same
  reason: across 29 published detection models measured on five GPUs, fp16
  matched a plain-CPU reference for only about a fifth of them, while fp32
  matched every model that compiled. These graphs emit pixel-space coordinates
  and landmark positions, and fp16 carries about three decimal digits of
  mantissa, so the error lands directly on output geometry. The cost is real and
  worth stating plainly: fp32 is a median 29.9% slower on GPU across those five
  GPUs, with Apple M4 the lone exception at 6.5% faster. Pass
  `precision: Precision.fp16` explicitly to restore the previous behaviour,
  ideally per model and validated on your target GPU.
* Pin `flutter_litert` to `^3.8.0`.
* Rename the example app's engine badge from `CM` / `XNN` to
  `CM` / `Interpreter`. `XNNPACK` is only the delegate the `Interpreter` path
  uses on desktop and Android; on iOS that path runs the Metal delegate, so an
  `XNN` label was wrong there. The badge switches between the two
  `flutter_litert` engine classes, `CompiledModel` and `Interpreter`, so it now
  names those. The button is fixed-width so swapping labels does not shift the
  surrounding controls. Example-only change; no library code is affected.

## 4.0.0

**Breaking:** removes `HandDetectorIsolate`, deprecated since 3.0.0.

* Remove `HandDetectorIsolate`. `HandDetector` is the single unified class and
  has run all inference in a background isolate since 3.0.0, so the wrapper only
  forwarded calls. Migration is mechanical:
  * `HandDetectorIsolate.spawn(...)` becomes `HandDetector()` plus
    `await detector.initialize(...)`, which takes the same named arguments.
  * `detectHands(bytes)` becomes `detect(bytes)`. It takes a `Uint8List` rather
    than a `List<int>`; wrap with `Uint8List.fromList` if needed.
  * `detectHandsFromMat` becomes `detectFromMat`.
  * `detectHandsFromMatBytes` becomes `detectFromMatBytes`.
  * `isReady` and `dispose()` are unchanged.
  * `HandDetector` also exposes APIs the wrapper never surfaced, including
    `detectFromCameraFrame` and `initializeFromBuffers`.

## 3.5.0

* Fix (web): `activeAccelerator` chained the model runners with `??`, but every
  runner reports a non-null backend once initialized, so the chain always
  short-circuited on the palm detector and ignored the landmark and gesture
  runners. Runners compile independently and can fall back from WebGPU to WASM
  on their own, so when the palm model is the one that falls back the aggregate
  reported `wasm` while another runner was still on the GPU. Both the runtime
  GPU-error fallback and the slow-WebGPU warmup are gated on that value, so
  neither would fire for the runner still on WebGPU. Now uses
  `aggregateActiveAccelerator` from `flutter_litert`, which reports `webgpu` if
  any runner is on it.
* Adopt the shared `flutter_litert` 3.6.0 helpers in place of local copies:
  `compiledModelFromBufferAuto` for the `{gpu, cpu}` accelerator branch at all
  three CompiledModel call sites, and `iouLTRB` for track matching in the
  example.
* Update flutter_litert -> 3.6.0.
* Expand the README live camera section with the full production pipeline
  (frame throttling, orientation handling, cover-fit overlay mapping).

## 3.4.3

* Update flutter_litert -> 3.5.1.

## 3.4.2

* Fix hand-landmark presence confidence on native and web. The bundled model
  already emits a logistic probability, but the package applied sigmoid a
  second time, compressing scores into 0.5-0.731 and allowing non-hand palm
  proposals to pass the default `minLandmarkScore: 0.5` gate. Presence scores
  now preserve the model's 0-1 output, restoring landmark-stage rejection of
  false-positive palms.

## 3.4.1

* Update flutter_litert -> 3.5.0

## 3.4.0

* Palm detection defaults now match MediaPipe upstream: `detectorConf` 0.45 to
  0.5, `palmNmsIou` 0.45 to 0.3, applied consistently across native, isolate,
  and web paths. The looser NMS threshold let overlapping candidates of a
  single hand survive weighted suppression and surface as duplicate "ghost"
  hands in live camera feeds; suppressing at 0.3 merges them the way
  MediaPipe's own palm graph does. Both remain per-call parameters on
  `HandDetector.create` / `initialize` / `initializeFromBuffers`, so callers
  that pass explicit values are unaffected.
* Web: the `auto` accelerator now resolves through flutter_litert's capability
  probe (`resolveWebAccelerator`): WebGPU is selected only on Chromium with a
  real hardware adapter, and everything else starts on WASM. Fixes Firefox,
  whose WebGPU compiles and runs cleanly but far slower than WASM SIMD, so the
  error-driven fallback could never catch it.
* Web: all three runners (palm, hand landmark, gesture embedder/classifier)
  report the backend LiteRT.js actually compiled on instead of the requested
  one, and silent compile-time fallbacks are logged. After an `auto` init lands
  on WebGPU, a timed warmup on the palm stage
  (`WebGpuFallback.maybeSwapIfWebGpuSlow`) swaps all runners to WASM when the
  median run exceeds the budget.
* Web: Safari initializes again; flutter_litert now serves LiteRT.js from its
  wasm directory default, so Safari receives the compat build instead of
  failing to parse the relaxed-SIMD build.
* Depends on flutter_litert 3.4.1 (SwiftPM App Store fix, ARM64-deterministic
  detection decode, and the web `CompiledModel` WebGPU compile watchdog: a
  compile attempt that never settles falls back to WASM instead of hanging).

## 3.3.0

* Add MediaPipe-style detection + tracking: pass `enableTracking: true` to `HandDetector.create` / `initialize` / `initializeFromBuffers`. Each detected hand is followed frame-to-frame via a rotated region of interest derived from its own landmarks (wrist to middle-finger-MCP orientation, tight landmark box expanded 2x), and the palm detector only runs to acquire new hands or re-acquire lost ones. This removes the per-frame palm re-detection drop-outs on video and live camera (a sample origami clip went from 90% to 100% of frames with a hand at the same 0.5 thresholds). Off by default; existing behavior is unchanged.
* Add `HandDetector.resetTracking()` to clear the cross-frame tracking state between unrelated inputs (a new video, or independent still images). Safe to call when tracking is disabled; no-op on web.
* Tracking ROIs are gated by `minLandmarkScore` (keep it near 0.5 with tracking; permissive thresholds let garbage frames perpetuate) and guarded against degenerate or runaway regions, so a bad frame falls back to palm re-detection instead of drifting.
* Web: `enableTracking` is accepted for cross-platform API parity (the web implementation still runs palm detection every frame).
* Example app: the Live Camera and Video File screens expose a tracking toggle in their settings, off by default.
* Expose palm post-processing tuning on `HandDetector.create` / `initialize` / `initializeFromBuffers`: `palmNmsIou` (palm non-maximum-suppression IoU) and `palmRoiScale` (how much the palm box is expanded before it is cropped for the landmark model). Both were previously hardcoded (0.45 / 2.6); the defaults are unchanged.
* Add `TrackingConfig` to tune the cross-frame tracked ROI (`roiScale`, `roiShiftY`, `associationIou`, `minRoiSize`, `maxRoiSize`), passed via `trackingConfig:`. These were previously hardcoded constants; the defaults port MediaPipe's hand tracking graph and are unchanged. Only takes effect when `enableTracking` is true.
* Web: `palmNmsIou` / `palmRoiScale` are honored (they feed the shared palm post-processing), and the web palm detector now applies `detectorConf` (previously accepted but ignored). `trackingConfig` is accepted for API parity but ignored (web has no ROI tracking yet).

## 3.2.0

* Update flutter_litert -> 3.2.0
* Import native-only flutter_litert APIs via `package:flutter_litert/native.dart` so they resolve under static analysis (flutter_litert 3.2.0 moved `InterpreterPool`, `IsolateWorkerBase`, and `TensorFloat32Views` behind the native conditional export). No runtime or API change.
* Default the public entry's conditional export to the web implementation, gating native behind `dart.library.io`, restoring WASM compatibility (pub.dev WASM-ready). No behavior change on any platform.
* Add `package:hand_detection/hand_detection_native.dart`, a native-only entry point that re-exports the native implementation for code that runs only on native platforms.

## 3.1.2

* Update flutter_litert -> 3.1.1

## 3.1.1

* Update flutter_litert -> 2.8.3

## 3.1.0

* Update flutter_litert -> 2.8.0
* Complete Swift Package Manager migration: example apps build via SPM without CocoaPods

## 3.0.7

* Remove unused Darwin podspecs for Dart-only iOS/macOS plugin registration.

## 3.0.6

* Update flutter_litert -> 2.5.8

## 3.0.5

* Update flutter_litert -> 2.5.5

## 3.0.4

* Update flutter_litert to 2.5.3 and camera_desktop to 1.1.4

## 3.0.3

* Update flutter_litert -> 2.5.2

## 3.0.2

* Update flutter_litert -> 2.5.0

## 3.0.1

* Update flutter_litert -> 2.4.1

## 3.0.0

**Breaking:**
* `HandDetector` configuration moves from the constructor to `initialize()`. `HandDetector({mode: ..., landmarkModel: ..., ...})` → `HandDetector()` + `await detector.initialize(mode: ..., landmarkModel: ..., ...)`. Matches `FaceDetector`'s shape. `HandDetector.create({...})` continues to accept the same named params unchanged.
* `HandDetector.detect` now takes `Uint8List` instead of `List<int>`. Callers passing a plain `List<int>` must convert (`Uint8List.fromList(...)`); callers already passing `Uint8List` (including `File.readAsBytes()` and `camera` plugin bytes) are unaffected.
* `detect(...)` no longer swallows exceptions. Previously, malformed image bytes resolved to an empty list; now they surface as an exception. Genuine errors (`StateError`, isolate failures, dispose races) also propagate. Wrap `detect(...)` in a `try/catch` if your callsite depended on the previous silent-failure behavior.

* `HandDetector` now runs all TFLite inference in a dedicated background isolate automatically, keeping the UI thread free.
* Deprecate `HandDetectorIsolate`: use `HandDetector` directly. `HandDetectorIsolate` is kept as a thin wrapper for backward compatibility and will be removed in a future release.
* Add `HandDetector.create({...})` static factory for one-step construction and initialization (mirrors `FaceDetector.create`).
* Add `detectFromFilepath(String path)` convenience method.
* Add `detectFromMatBytes(Uint8List, {required int width, required int height, int matType})` fast path: transfers raw pixel bytes to the background isolate via zero-copy `TransferableTypedData`, avoiding `cv.Mat` construction on the calling thread.
* Rename `detectOnMat` to `detectFromMat` and `detectOnMatBytes` to `detectFromMatBytes` for naming parity with `face_detection_tflite`; old names kept as deprecated aliases.
* Expand `flutter_litert` re-exports through the `hand_detection` barrel to match `face_detection_tflite`: tensor helpers (`createNHWCTensor4D`, `fillNHWC4D`, `allocTensorShape`, `flattenDynamicTensor`), math helpers (`sigmoid`, `sigmoidClipped`, `clamp01`, `clip`), letterbox helpers (`computeLetterboxParams`, `LetterboxParams`), BGR→RGB byte helpers (`bgrBytesToRgbFloat32`, `bgrBytesToSignedFloat32`), and `PerformanceMode`. Consumers no longer need a direct `flutter_litert` import for these.
* Update example app to use `HandDetector.create()` instead of `HandDetectorIsolate.spawn()`.
* Rewrite README's Live Camera Detection section around the shared `packYuv420` + native `cv.cvtColor` pattern, and drop the "Background Isolate Detection" / "OpenCV Mat Support" sections that pointed users at the deprecated `HandDetectorIsolate`.

## 2.1.2

* Add public `HandDetector.modelVersion` and `HandDetector.modelVersionFor(...)` APIs for downstream cache invalidation.

## 2.1.1

* Fix iOS camera preview lifecycle in example

## 2.1.0

* Fix Android live camera in the example app:
  * Replace the per-pixel Dart YUV→BGR loop with `flutter_litert`'s shared `packYuv420` helper + native `cv.cvtColor`, matching `face_detection_tflite`.
  * `_rotationFlagForFrame` now handles all four device orientations (portrait up/down, landscape left/right) via a combined `sensorOrientation` + `DeviceOrientation` formula. Previously only one of the two landscape directions rendered correctly; the other was 180° off.
  * Mirror the detection overlay on Android front camera to match `CameraPreview`'s auto-mirrored preview texture.
* Align example app live-camera layout with `face_detection_tflite`: Material+Row top bar (replaces AppBar), flip-camera button, FPS + detection-time display, rotating top bar in landscape with safe-area padding, and a settings popup housing hand-specific controls (Max Hands slider, gesture toggle).
* Re-export `packYuv420`, `YuvPlane`, `YuvLayout`, and `PackedYuv` from `flutter_litert` through the `hand_detection` barrel.
* Update `flutter_litert` to `^2.2.0`.

## 2.0.9

* Update flutter_litert -> 2.1.0

## 2.0.8

* Update flutter_litert to 2.0.13

## 2.0.7

* Update flutter_litert -> 2.0.12

## 2.0.6

* Update flutter_litert 2.0.10 -> 2.0.11

## 2.0.5

* Update documentation

## 2.0.4

* Update flutter_litert 2.0.8 -> 2.0.10

## 2.0.3

* Enable auto hardware acceleration by default (XNNPACK on all native platforms, Metal GPU on iOS)
* Update flutter_litert 2.0.6 -> 2.0.8

## 2.0.2

* Update flutter_litert 2.0.5 -> 2.0.6

## 2.0.1
 
* Fix Xcode build warnings by declaring PrivacyInfo.xcprivacy as a resource bundle in iOS and macOS podspecs 

## 2.0.0

**Breaking:** `Point` now uses `double` coordinates. `BoundingBox.toMap()` format changed to corner-based.

* Use shared `Point` and `BoundingBox` from `flutter_litert` 2.0.0
* `toPixel()` now returns full-precision `double` coordinates (was truncating to `int`)
* Remove duplicate NMS implementation, use shared `nms()` from `flutter_litert`
* Refactor isolate worker to use `IsolateWorkerBase` from flutter_litert
* Simplify model classes (PalmDetector, HandLandmarkModel, GestureRecognizer)
* Remove integration tests from unit test suite
* Remove dead test helpers (`test_config.dart`)

## 1.0.3

* Update `camera_desktop` 1.0.1 -> 1.0.3

## 1.0.2

* Update `flutter_litert` -> 1.2.0
* Refactor to use `flutter_litert` shared utilities (`InterpreterFactory`, `InterpreterPool`, `PerformanceConfig`, `generateAnchors`)

## 1.0.1

* Update `opencv_dart` 2.1.0 -> 2.2.1
* Update `flutter_litert` 1.0.2 -> 1.0.3

## 1.0.0

First stable release of `hand_detection`

### Pipeline

* **Palm detection**, SSD model with rotation-aware bounding boxes
* **Hand landmarks**, 21-point 3D landmarks with visibility scores
* **Gesture recognition**, 7 gestures (fist, open palm, pointing up, thumbs down/up, victory, I love you)
* **Handedness**, Left/right classification

### Features

* Two modes: `HandMode.boxes` (bounding boxes only) and `HandMode.boxesAndLandmarks` (full landmarks)
* `HandDetectorIsolate` for background-thread inference with zero-copy transfer
* Direct `cv.Mat` input for live camera processing
* XNNPACK hardware acceleration with configurable thread count
* Configurable confidence thresholds and detection limits

### Platforms

* iOS, Android, macOS, Windows, Linux

## 0.0.4

* Update documentation

## 0.0.3

* Update `flutter_litert` to 1.0.1, `camera` to 0.12.0

## 0.0.2

* Update `flutter_litert` to 0.2.2

## 0.0.1

* Initial release
