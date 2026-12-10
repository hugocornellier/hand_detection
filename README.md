<h1 align="center">hand_detection</h1>

<p align="center">
<a href="https://flutter.dev"><img src="https://img.shields.io/badge/Platform-Flutter-02569B?logo=flutter" alt="Platform"></a>
<a href="https://dart.dev"><img src="https://img.shields.io/badge/language-Dart-blue" alt="Language: Dart"></a>
<br>
<a href="https://pub.dev/packages/hand_detection"><img src="https://img.shields.io/pub/v/hand_detection?label=pub.dev&labelColor=333940&logo=dart" alt="Pub Version"></a>
<a href="https://pub.dev/packages/hand_detection/score"><img src="https://img.shields.io/pub/points/hand_detection?color=2E8B57&label=pub%20points" alt="pub points"></a>
<a href="https://github.com/hugocornellier/hand_detection/actions/workflows/build.yml"><img src="https://github.com/hugocornellier/hand_detection/actions/workflows/build.yml/badge.svg" alt="CI"></a>
<a href="https://github.com/hugocornellier/hand_detection/actions/workflows/integration.yml"><img src="https://github.com/hugocornellier/hand_detection/actions/workflows/integration.yml/badge.svg" alt="Tests"></a>
<a href="https://github.com/hugocornellier/hand_detection/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-007A88.svg?logo=apache" alt="License"></a>
</p>

Flutter implementation of Google's MediaPipe hand detection and landmark models using TensorFlow Lite.
Completely local: no remote API, just pure on-device, offline detection.
 
<p align="center">
  <img src="assets/screenshots/hand-detection-demo.webp" alt="Hand detection example" width="640">
</p>

## Features

- On-device hand detection, runs fully offline
- 21-point hand landmarks with **3D depth information** (x, y, z coordinates)
- Handedness detection (left/right hand)
- **Gesture recognition**: closed fist, open palm, pointing up, thumbs down, thumbs up, victory, I love you
- Truly cross-platform: compatible with Android, iOS, macOS, Windows, and Linux
- The [example](https://pub.dev/packages/hand_detection/example) app illustrates how to detect and render results on images

## Quick Start

The package ships no model files. Bundle the ones your code uses first, from
your app's root folder (see [Getting the models](#getting-the-models) for
runtime downloads and the other options):

```bash
dart run hand_detection:download_models
```

```dart
import 'dart:io';
import 'package:hand_detection/hand_detection.dart';

Future main() async {
  final detector = await HandDetector.create();

  final imageBytes = await File('path/to/image.jpg').readAsBytes();
  List<Hand> hands = await detector.detect(imageBytes);

  for (final hand in hands) {
    final boundingBox = hand.boundingBox;
    final handedness = hand.handedness;

    if (hand.hasLandmarks) {
      final wrist = hand.getLandmark(HandLandmarkType.wrist);
      final indexTip = hand.getLandmark(HandLandmarkType.indexFingerTip);
      print('Wrist: (${wrist?.x}, ${wrist?.y})');
    }
  }

  await detector.dispose();
}
```

## Getting the models

The package ships no model files. By default your app bundles the models it
uses at build time, and `initialize()` reads them from the app's assets with no
network at runtime. Runtime downloads are opt-in.

| File | Size | Needed for | Licence |
|------|------|------------|---------|
| `hand_detection.tflite` | 2.3 MB | palm detector, every mode | Apache 2.0 (Google MediaPipe) |
| `hand_landmark_full.tflite` | 5.5 MB | `HandMode.boxesAndLandmarks` (the default) | Apache 2.0 (Google MediaPipe) |
| `gesture_embedder.tflite` | 0.5 MB | `enableGestures: true` | Apache 2.0 (Google MediaPipe) |
| `canned_gesture_classifier.tflite` | 8 KB | `enableGestures: true` | Apache 2.0 (Google MediaPipe) |

`initialize()` loads only what the detector's configuration needs: the palm
detector, plus the landmark model in `HandMode.boxesAndLandmarks`, plus the two
gesture models when `enableGestures` is true (gestures need landmarks, so
`HandMode.boxes` loads neither). `HandDetector.modelFilesFor(mode: ...,
enableGestures: ...)` returns that list, and
`dart run hand_detection:download_models --list` prints the table with SHA-256
sums. See [Model sources and licences](#model-sources-and-licences).

The files come from the
[`models-v1` release](https://github.com/hugocornellier/hand_detection/releases/tag/models-v1),
with [Hugging Face](https://huggingface.co/hugocornellier/hand_detection-models)
as a backup host. Every file is checked against its SHA-256, whichever host
served it.

**A. Bundled, chosen for you (the default)**

From your app's root folder:

```bash
dart run hand_detection:download_models
```

The command scans your `lib/` for the hand_detection API you use
(`HandDetector`, `mode: HandMode.boxes`, `enableGestures: true`, ...), prints
what it found and why, downloads only those files into
`assets/hand_detection/models/` and adds that folder to your `pubspec.yaml`
assets (`--no-pubspec` to skip). When a choice is not a constant (for example
`enableGestures: userChoice`), it bundles every model that choice could need.
Then:

```dart
final detector = await HandDetector.create(); // = models: HandModels.bundled()
```

Run the command again whenever you change which models your code uses.

**B. Bundled, chosen by you**

```bash
dart run hand_detection:download_models --models hand_detection.tflite,hand_landmark_full.tflite
# or every file:
dart run hand_detection:download_models --all
```

The runtime code is the same as A. Asking for a model that was not bundled
throws a `HandModelException` with reason `notBundled`, whose message gives
the exact command and `pubspec.yaml` line that add it.

**C. Downloaded at runtime**

No build step. The files are downloaded on first use (or when you call
`download`), checked and cached in the app's support folder (browser storage
on the web):

```dart
final models = HandModels.download();
final files = HandDetector.modelFilesFor(enableGestures: true);
if ((await models.missing(files)).isNotEmpty) {
  await models.download(files, onProgress: (p) {
    print('${p.file}: ${(p.fraction * 100).round()}%'); // reaches 1.0
  });
}
final detector = await HandDetector.create(
  models: models,
  enableGestures: true,
);
// models.isAvailable(file), models.remove(file), models.clearCache()
```

Each host gets 3 attempts (backoff 1 s, 2 s, 4 s) for network errors,
timeouts, HTTP 408, 429 and 5xx and wrong bytes; a 403 or 404 moves to the
next host at once. `hosts:` replaces the default hosts; spread
`HandModels.defaultHosts` to keep them as fallbacks:

```dart
HandModels.download(
  hosts: ['https://models.example.com/hand', ...HandModels.defaultHosts],
  attemptsPerHost: 3,
  timeout: const Duration(seconds: 30),
);
```

A host is a base URL; the file name is appended to it. Your own host can serve
any subset of the files: the SHA-256 check makes every host safe.

**D. Some bundled, some downloaded, the rest excluded**

Bundle the palm detector and the landmark model (the `--models` line of B, or
A with gestures off in your code), download the gesture models only when the
user turns gestures on, and never fetch anything else:

```dart
final models = HandModels.bundledThenDownload(
  allowedModels: {'gesture_embedder.tflite', 'canned_gesture_classifier.tflite'},
);
final detector = await HandDetector.create(
  models: models,
  enableGestures: true,
);
```

Bundled files are read from the assets; files in `allowedModels` are
downloaded as in C. Anything else fails at once with reason `notAllowed`,
without touching the network.

**Your own source**

```dart
final models = HandModels.custom((file) => myStorage.read(file));
final detector = await HandDetector.create(models: models);
```

The function gets a file name from the table above and returns its bytes
(your own server with authentication, an expansion file, ...).

### Network notes for runtime downloads (C and D)

- **Android:** release builds need
  `<uses-permission android:name="android.permission.INTERNET"/>` in
  `android/app/src/main/AndroidManifest.xml` (debug builds have it already).
- **macOS:** a sandboxed app needs
  `<key>com.apple.security.network.client</key><true/>` in both
  `macos/Runner/DebugProfile.entitlements` and `Release.entitlements`.
- **iOS, Linux, Windows:** nothing to add.
- **Web:** hosts must send CORS headers. The web default hosts
  (`raw.githubusercontent.com` and Hugging Face) do; GitHub release downloads
  do not.

Without network access the download fails with a `HandModelException` whose
first line sums up every attempt (for example `GitHub 3x offline; Hugging Face
3x offline`) and then says what to fix. Bundle the models (A or B) for apps
that must work offline.

## Requirements

- Dart 3.10+ and Flutter 3.47.5+ (`dartcv4 2.3.1` needs `meta 1.19.0`, which
  older `flutter_test` pins rule out).
- Android `minSdk` 24 and iOS 15.0 or newer, which `flutter_litert` 4.x needs.
  Both are Flutter's defaults for new apps.
- iOS builds on Xcode 27 need an iOS 15 deployment target. Set the Runner
  target (and `platform :ios` in `ios/Podfile`) to 15.0 or newer, add the block
  below to your app's `pubspec.yaml`, then run `flutter clean`:

  ```yaml
  hooks:
    user_defines:
      dartcv4:
        ios:
          deployment_target: '15.0'
  ```

  This has to live in the app: Dart only reads hook user-defines from the root
  package, so `hand_detection` cannot set it for you.

## Performance

### Hardware Acceleration

`HandDetector` runs on one of two inference engines, selected at init:

- **Interpreter** (default). Classic TFLite. CPU via XNNPACK on every platform. GPU only via the platform delegates below, which are deprecated and platform-limited.
- **CompiledModel** (opt-in: `useCompiledModel: true`). LiteRT Next. Auto-selects GPU/NPU with automatic CPU fallback on every platform, and it is faster on CPU too (parity-checked: roughly 1.4x to 3.5x vs the plain Interpreter, at or above XNNPACK on most models).

| Platform | Interpreter GPU (default engine) | CompiledModel GPU (`useCompiledModel: true`) |
|----------|:---:|:---:|
| Android | ❌ CPU only (XNNPACK)* | ✅ |
| iOS / macOS | ✅ Metal* | ✅ |
| **Windows / Linux** | ❌ CPU only (XNNPACK) | ✅ |
| Web | WebGPU via `liteRtAccelerator` | (n/a) |

> \*flutter_litert 4.0.0 removed the Android Interpreter GPU delegate (`GpuDelegateV2`), because LiteRT 2.x has none, so on Android `PerformanceConfig.gpu()` runs XNNPACK and the GPU is reached through CompiledModel. The Metal delegate on iOS and macOS is unchanged. **On Windows and Linux, GPU is available only through CompiledModel**, because the Interpreter has no desktop GPU delegate.

```dart
// Default (Interpreter): CPU everywhere; GPU on Apple only.
final detector = await HandDetector.create();

// CompiledModel: GPU/NPU where available, automatic CPU fallback.
// This is the only GPU path on Windows and Linux.
final detector = await HandDetector.create(useCompiledModel: true);
```

### Accelerator selection (CompiledModel)

When `useCompiledModel: true`, two optional parameters control the LiteRT Next backend. They have no effect on the default Interpreter engine.

- `accelerators` (`Set<Accelerator>`, default `{Accelerator.gpu, Accelerator.cpu}`). The accelerators the backend may use. The runtime picks the fastest available and falls back through the set. If none initialize it throws, so include `Accelerator.cpu` to guarantee a fallback. The default requests GPU with CPU fallback.
- `precision` (`Precision`, default `Precision.fp16`). Numeric precision for the compiled graph. `Precision.fp32` trades speed for accuracy.

```dart
// GPU with automatic CPU fallback (the default).
await HandDetector.create(useCompiledModel: true);

// CPU only, using CompiledModel's fast CPU runtime.
await HandDetector.create(
  useCompiledModel: true,
  accelerators: {Accelerator.cpu},
);

// GPU only. Throws if the GPU backend cannot initialize.
await HandDetector.create(
  useCompiledModel: true,
  accelerators: {Accelerator.gpu},
);

// NPU first, CPU fallback.
await HandDetector.create(
  useCompiledModel: true,
  accelerators: {Accelerator.npu, Accelerator.cpu},
);

// Full fp32 precision.
await HandDetector.create(
  useCompiledModel: true,
  precision: Precision.fp32,
);
```

`Accelerator` and `Precision` are exported from the package.

### Advanced Performance Configuration

`performanceConfig` tunes the **Interpreter** engine only. It has no effect when `useCompiledModel: true`.

```dart
// Auto mode (default), optimal for each platform
final detector = await HandDetector.create();

// Force XNNPACK (all native platforms)
final detector = await HandDetector.create(
  performanceConfig: PerformanceConfig.xnnpack(numThreads: 4),
);

// Force the Interpreter GPU delegate (Metal on Apple; XNNPACK on Android since flutter_litert 4.0.0; prefer CompiledModel)
final detector = await HandDetector.create(
  performanceConfig: PerformanceConfig.gpu(),
);

// CPU-only (maximum compatibility)
final detector = await HandDetector.create(
  performanceConfig: PerformanceConfig.disabled,
);
```

### Advanced: Direct Mat Input

If you already have a decoded `cv.Mat` from another OpenCV pipeline, pass it directly:

```dart
import 'package:hand_detection/hand_detection.dart';

Future<void> processFrame(Mat frame) async {
  final detector = await HandDetector.create();

  final hands = await detector.detectFromMat(frame);

  frame.dispose(); // always dispose Mats after use
  await detector.dispose();
}
```

For live camera streams, prefer `prepareCameraFrame` + `detectFromCameraFrame` (see below): it keeps `cvtColor` / `rotate` / downscale off the UI thread.

## Bounding Boxes

The boundingBox property returns a BoundingBox object representing the hand bounding box in
absolute pixel coordinates. The BoundingBox provides convenient access to corner points,
dimensions (width and height), and the center point.

### Accessing Corners

```dart
final BoundingBox boundingBox = hand.boundingBox;

// Access individual corners by name (each is a Point with x and y)
final Point topLeft     = boundingBox.topLeft;       // Top-left corner
final Point topRight    = boundingBox.topRight;      // Top-right corner
final Point bottomRight = boundingBox.bottomRight;   // Bottom-right corner
final Point bottomLeft  = boundingBox.bottomLeft;    // Bottom-left corner

// Access coordinates
print('Top-left: (${topLeft.x}, ${topLeft.y})');
```

### Additional Bounding Box Parameters

```dart
final BoundingBox boundingBox = hand.boundingBox;

// Access dimensions and center
final double width  = boundingBox.width;     // Width in pixels
final double height = boundingBox.height;    // Height in pixels
final Point center = boundingBox.center;  // Center point

// Access coordinates
print('Size: ${width} x ${height}');
print('Center: (${center.x}, ${center.y})');

// Access all corners as a list (order: top-left, top-right, bottom-right, bottom-left)
final List<Point> allCorners = boundingBox.corners;
```

## Hand Landmarks (21-Point)

The `landmarks` property returns a list of 21 `HandLandmark` objects representing key points
on the detected hand. Each landmark has 3D coordinates (x, y, z) and a visibility score.

### 21 Hand Landmarks

| Index | Landmark | Description |
|-------|----------|-------------|
| 0 | wrist | Wrist |
| 1-4 | thumbCMC, thumbMCP, thumbIP, thumbTip | Thumb joints and tip |
| 5-8 | indexFingerMCP, indexFingerPIP, indexFingerDIP, indexFingerTip | Index finger |
| 9-12 | middleFingerMCP, middleFingerPIP, middleFingerDIP, middleFingerTip | Middle finger |
| 13-16 | ringFingerMCP, ringFingerPIP, ringFingerDIP, ringFingerTip | Ring finger |
| 17-20 | pinkyMCP, pinkyPIP, pinkyDIP, pinkyTip | Pinky finger |

### Accessing Landmarks

```dart
final Hand hand = hands.first;

// Access specific landmarks by type
final wrist = hand.getLandmark(HandLandmarkType.wrist);
final indexTip = hand.getLandmark(HandLandmarkType.indexFingerTip);
final thumbTip = hand.getLandmark(HandLandmarkType.thumbTip);

if (wrist != null) {
  print('Wrist: (${wrist.x}, ${wrist.y}, ${wrist.z})');
  print('Visibility: ${wrist.visibility}');
}

// Iterate through all landmarks
for (final landmark in hand.landmarks) {
  print('${landmark.type.name}: (${landmark.x}, ${landmark.y})');
}
```

### Drawing Hand Skeleton

Use the `handLandmarkConnections` constant to draw the hand skeleton:

```dart
import 'package:hand_detection/hand_detection.dart';

// Draw skeleton connections
for (final connection in handLandmarkConnections) {
  final start = hand.getLandmark(connection[0]);
  final end = hand.getLandmark(connection[1]);

  if (start != null && end != null) {
    canvas.drawLine(
      Offset(start.x, start.y),
      Offset(end.x, end.y),
      paint,
    );
  }
}
```

## Handedness

The `handedness` property indicates whether the detected hand is a left or right hand:

```dart
final Hand hand = hands.first;

if (hand.handedness == Handedness.left) {
  print('Left hand detected');
} else if (hand.handedness == Handedness.right) {
  print('Right hand detected');
}
```

## Gesture Recognition

Enable gesture recognition to classify hand poses into 7 gestures:

<!--
  Size these with width= (NOT height=). pub.dev's README stylesheet forces
  img{height:auto}, discarding height=, so height-sized side-by-side images
  render at natural width and stack. Percentage width= is honored by both
  pub.dev and GitHub; 24% + 61% is the pair's aspect-matched ratio and fits
  pub.dev's ~620px README column.
-->
<p align="center">
  <img src="assets/screenshots/gesture-thumbs-up.webp" alt="Thumbs-up gesture detection" width="24%">
  &nbsp;
  <img src="assets/screenshots/gesture-victory.webp" alt="Closed-fist and victory gesture detection" width="61%">
</p>

| Gesture | Description |
|---------|-------------|
| closedFist | Closed fist |
| openPalm | Open palm |
| pointingUp | Index finger pointing up |
| thumbDown | Thumbs down |
| thumbUp | Thumbs up |
| victory | Victory / peace sign |
| iLoveYou | "I love you" sign |

### Enabling Gestures

```dart
final detector = await HandDetector.create(
  enableGestures: true,
  gestureMinConfidence: 0.5, // optional, default 0.5
);

final hands = await detector.detect(imageBytes);
for (final hand in hands) {
  if (hand.hasGesture) {
    print('Gesture: ${hand.gesture!.type.name}');
    print('Confidence: ${hand.gesture!.confidence}');
  }
}
```

Gesture recognition uses a two-stage pipeline (gesture embedder + classifier) and requires `HandMode.boxesAndLandmarks` (the default mode). The two gesture models are loaded only when `enableGestures` is true.

Uses Google MediaPipe's gesture embedder and canned gesture classifier (Apache 2.0); see [Model sources and licences](#model-sources-and-licences).

## Detection Modes

This package supports two detection modes:

| Mode | Features | Speed |
|------|----------|-------|
| **boxesAndLandmarks** (default) | Bounding boxes + 21 landmarks + handedness | Standard |
| **boxes** | Bounding boxes only (loads only the palm detector model) | Faster |

### Code Examples

```dart
// Full mode (default): bounding boxes + 21 landmarks + handedness
final detector = await HandDetector.create(
  mode: HandMode.boxesAndLandmarks,
);

// Fast mode: bounding boxes only
final detector = await HandDetector.create(
  mode: HandMode.boxes,
);
```

## Configuration Options

`HandDetector.create` (and the equivalent `initialize`) accept several configuration options:

```dart
final detector = await HandDetector.create(
  mode: HandMode.boxesAndLandmarks,       // Detection mode
  landmarkModel: HandLandmarkModel.full,  // Landmark model variant
  detectorConf: 0.5,                      // Palm detection confidence (0.0-1.0)
  palmNmsIou: 0.3,                        // Palm NMS IoU threshold (0.0-1.0)
  palmRoiScale: 2.6,                      // Palm ROI expansion fed to the landmark model
  maxDetections: 10,                      // Maximum hands to detect
  minLandmarkScore: 0.5,                  // Minimum landmark confidence (0.0-1.0)
  enableTracking: false,                  // MediaPipe-style cross-frame tracking
  trackingConfig: const TrackingConfig(), // ROI tuning used when tracking is on
  interpreterPoolSize: 1,                 // TFLite interpreter pool size
  performanceConfig: const PerformanceConfig(), // Performance config (default: auto)
  enableGestures: false,                  // Enable gesture recognition
  gestureMinConfidence: 0.5,              // Minimum gesture confidence (0.0-1.0)
);
```

### Detection tuning

These control the two model stages directly. The defaults match MediaPipe's shipped hand pipeline, so change them only if you need different behavior:

| Option | Default | Effect |
| --- | --- | --- |
| `detectorConf` | 0.5 | Palm detector score threshold. Raise to reject low-confidence palms, lower to catch more hands. |
| `palmNmsIou` | 0.3 | IoU threshold for palm non-maximum suppression. Higher keeps more overlapping detections; lower merges them harder. |
| `palmRoiScale` | 2.6 | How much the palm box is expanded before it is cropped for the landmark model. Larger includes more context around the palm (can help large/rotated hands); smaller crops tighter. |
| `minLandmarkScore` | 0.5 | Landmark-stage confidence gate. Hands whose landmark score falls below this are dropped. |
| `maxDetections` | 10 | Maximum number of hands returned per frame. |

### Tracking (`enableTracking` + `TrackingConfig`)

With `enableTracking: true`, the detector follows each hand frame-to-frame using a landmark-derived region of interest, and only runs the palm detector to discover new hands. This greatly reduces overlay drop-outs on video. Call `resetTracking()` between unrelated inputs (a new video, or independent still images) so a stale ROI is not reused.

`TrackingConfig` tunes the tracked ROI. It only takes effect when `enableTracking` is true, and its defaults port MediaPipe's hand tracking graph:

```dart
final detector = await HandDetector.create(
  enableTracking: true,
  trackingConfig: const TrackingConfig(
    roiScale: 2.0,        // ROI expansion for inter-frame motion margin
    roiShiftY: -0.1,      // shift toward the fingertips (negative = toward tips)
    associationIou: 0.5,  // IoU above which a fresh palm counts as an already-tracked hand
    minRoiSize: 0.03,     // drop tracking below this ROI size (normalized to the long image side)
    maxRoiSize: 1.2,      // drop tracking above this ROI size (normalized to the long image side)
  ),
);
```

> Tracking is implemented on native platforms. On web, `enableTracking` and `trackingConfig` are accepted for API parity but currently ignored (palm detection runs every frame).

## Live Camera Detection

For real-time hand detection from a camera feed, use `detectFromCameraImage`. All processing runs off the UI thread.

> **Desktop (Windows / macOS / Linux):** The default `camera` package does not include a streaming implementation for desktop platforms. You must also add [`camera_desktop`](https://pub.dev/packages/camera_desktop) to your `pubspec.yaml`, otherwise `startImageStream` throws `UnimplementedError: onStreamedFrameAvailable() is not implemented`.
> ```yaml
> dependencies:
>   camera: ^0.12.0
>   camera_desktop: ^2.0.0   # required for Windows, macOS, and Linux streaming
> ```
>
> The frame's byte order (BGRA or RGBA) is read from `CameraImage.format.raw`, so camera_desktop 1.x and 2.x both work without an `isBgra` argument.

```dart
import 'package:camera/camera.dart';
import 'package:hand_detection/hand_detection.dart';

final detector = await HandDetector.create();

final cameras = await availableCameras();
final camera = CameraController(
  cameras.first,
  ResolutionPreset.medium,
  enableAudio: false,
  imageFormatGroup: ImageFormatGroup.yuv420, // prevents JPEG fallback on Android; ignored on desktop
);
await camera.initialize();

camera.startImageStream((CameraImage image) async {
  final hands = await detector.detectFromCameraImage(
    image,
    // rotation: rotationForFrame(...), // recommended on Android/iOS
    maxDim: 640,
  );
  // Process hands...
});
```

Tips:
- Pass `rotation:` on Android/iOS so the detector sees upright frames. Use `rotationForFrame(...)` to compute the correct value from sensor orientation and device orientation. On desktop frames are always upright so omit it.
- Pass `maxDim: 640` to downscale frames before inference. Recommended: full-res frames waste bandwidth since the model input is much smaller.
- Mirror the overlay on the front camera to match `CameraPreview`'s auto-mirrored texture.
- For advanced use, `prepareCameraFrame(...)` + `detectFromCameraFrame(...)` is the lower-level two-step API.

### Production pipeline

The snippet above is the minimum. A real live-camera screen also needs to drop
frames it cannot keep up with, track orientation as the device rotates, and map
results onto a preview that is cropped and possibly mirrored. `flutter_litert`
ships all of that, and this package's example app wires it together:

```dart
import 'package:flutter_litert/flutter_litert.dart';

final _throttle = FrameThrottle();   // drop frames while one is in flight
final _fps = FpsCounter();

void _onFrame(CameraImage image) {
  _throttle.run(() async {
    final rotation = rotationForFrame(
      width: image.width,
      height: image.height,
      sensorOrientation: camera.sensorOrientation,
      isFrontCamera: camera.lensDirection == CameraLensDirection.front,
      deviceOrientation: controller.value.deviceOrientation,
    );

    // The coordinate space results come back in. Map the overlay against
    // THIS, not the raw CameraImage size.
    final size = detectionSize(
      width: image.width, height: image.height,
      rotation: rotation, maxDim: 640,
    );

    final hands = await detector.detectFromCameraImage(
      image,
      rotation: rotation,
      maxDim: 640,
    );

    if (_fps.tick() && mounted) setState(() => fps = _fps.fps);
    if (mounted) setState(() { this.hands = hands; imageSize = size; });
  });
}
```

And in the overlay painter, one transform handles cover-fit cropping and
front-camera mirroring:

```dart
final t = CoverFitTransform.cover(
  sourceWidth: imageSize.width,
  sourceHeight: imageSize.height,
  viewWidth: size.width,
  viewHeight: size.height,
  mirror: isFrontCamera,
);
canvas.drawCircle(t.map(p.x, p.y), t.scaleLength(3), paint);
```

Without `FrameThrottle`, inference queues behind the stream and the overlay
drifts steadily further behind reality while the frame rate still looks healthy.

### The example app is the reference implementation

The [example app](https://pub.dev/packages/hand_detection/example) ships a complete, working live-camera screen
and is the best place to see these pieces used together in real code:

- frame throttling and FPS reporting
- orientation handling across all four device orientations
- front/back camera switching with correct mirroring
- cover-fit overlay mapping via `CoverFitTransform`
- running inference off the UI thread in a detection isolate

`face_detection_tflite`, `pose_detection`, `hand_detection`, and
`object_detection` all follow the same structure, so the pattern transfers
directly between them. See the
[Live camera](https://pub.dev/packages/flutter_litert#live-camera) section of
`flutter_litert` for the underlying helpers.

## Background Processing

All inference runs automatically in a background isolate: the UI thread is never blocked during detection or gesture recognition. No special configuration is needed; `HandDetector` handles isolate management internally.

## Example

The [sample code](https://pub.dev/packages/hand_detection/example) from the pub.dev example tab includes a
Flutter app that paints detections onto an image: bounding boxes and 21-point hand landmarks with skeleton connections.

## Model sources and licences

The Dart code in this package is Apache 2.0 (see [`LICENSE`](LICENSE)). All four model files are Google MediaPipe models, also under Apache 2.0, and may be used commercially under its conditions.

| File | What it does | Original source (exact version) | Maker | Code licence | Weights licence | Training data and its terms | Commercial use | Our modifications | SHA-256 (first 16) |
|---|---|---|---|---|---|---|---|---|---|
| `hand_detection.tflite` | Palm detector (full) | https://storage.googleapis.com/mediapipe-assets/palm_detection_full.tflite | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 ([Hand Tracking (Lite/Full) model card, Oct 2021](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Hand%20Tracking%20(Lite_Full)%20with%20Fairness%20Oct%202021.pdf)) | Described in Google's model card | Yes (Apache-2.0 conditions) | Renamed from `palm_detection_full.tflite`; bytes unchanged | `1b14e9422c6ad006` |
| `hand_landmark_full.tflite` | 21 hand landmarks and handedness (full) | https://storage.googleapis.com/mediapipe-assets/hand_landmark_full.tflite | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 (same card) | Described in Google's model card | Yes (Apache-2.0 conditions) | None | `11c272b891e1a99a` |
| `gesture_embedder.tflite` | Gesture embedding from hand landmarks | https://storage.googleapis.com/mediapipe-assets/gesture_recognizer/gesture_embedder.tflite | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 (MediaPipe repository licence; the [gesture model card](https://storage.googleapis.com/mediapipe-assets/gesture_recognizer/model_card_hand_gesture_classification_with_faireness_2022.pdf) has no licence line of its own) | Described in Google's model card | Yes (Apache-2.0 conditions) | None | `54abe78de1d1cd5e` |
| `canned_gesture_classifier.tflite` | Classifies the built-in gestures | Member `hand_gesture_recognizer.task/canned_gesture_classifier.tflite` of https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task (float16, version 1) | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 (as for the embedder) | Described in Google's model card | Yes (Apache-2.0 conditions) | Extracted from the nested `.task` zip as stored; bytes unchanged | `62a87ded76da0515` |

### What your app must do

- Give your users a copy of the Apache License 2.0 and keep the attribution to Google LLC / MediaPipe. Reproducing this package's [`NOTICE`](NOTICE) in your app's licences screen does both. Flutter's built-in licence page collects each package's `LICENSE` file but not a file named `NOTICE`, so this package adds it for you: the first time a detector loads its models, it registers the `NOTICE` text with `LicenseRegistry` under "hand_detection models", and `showLicensePage` lists it. If your app shows licences some other way, include the `NOTICE` there.
- If you modify a model file and redistribute it, Apache-2.0 section 4(b) requires a prominent notice that you changed it.

### Where the files are hosted

This package ships no model files on pub.dev. Each file is published unchanged as an asset of the [`models-v1` GitHub release](https://github.com/hugocornellier/hand_detection/releases/tag/models-v1), and mirrored on Hugging Face at [hugocornellier/hand_detection-models](https://huggingface.co/hugocornellier/hand_detection-models), pinned to commit `169159798e8c789dff235246597ce188b806504f`. Whichever host a file comes from, the downloader and `dart run hand_detection:download_models` check it against the SHA-256 in this package's built-in table.

### Only the models you use

An app gets only the models its code uses. `dart run hand_detection:download_models` with no flags (`--auto`) scans your app's `lib/` code and bundles only those files; `--models a,b` and `--all` choose explicitly. At runtime, `initialize()` loads only what your configuration needs: `HandMode.boxes` loads only the palm detector, and the two gesture models load only when gesture recognition is turned on (`enableGestures: true`).
