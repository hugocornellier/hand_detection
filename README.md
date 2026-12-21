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
`download`), checked and cached in the app's data folder (browser storage on the web;
see [Where downloads are stored](#where-downloads-are-stored)):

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

Every option of `HandModels.download()` (your own hosts, retries, timeout, cache
folder, your own HTTP client) is in
[Runtime download options](#runtime-download-options).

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
(your own server with authentication, an expansion file, ...). The bytes
are used as returned: there is no SHA-256 check and no cache, `missing()`
is always empty and `download()` downloads nothing.

### The `download_models` command

`dart run hand_detection:download_models` puts model files into your app's assets, so the
app bundles them and needs no network for them. Run it in your app's root
folder (the one with `pubspec.yaml` and `lib/`). It is plain Dart: it runs on
your computer, never inside the app.

| Flag | What it does |
|------|--------------|
| (none) | The same as `--auto`. |
| `--auto` | Scans `lib/` for the hand_detection API your code uses and bundles only the files that code needs. Prints every decision and the reason for it. |
| `--models <file>,<file>` | Bundles exactly these files (names from `--list`). Can be repeated. |
| `--all` | Bundles every model file. |
| `--list` | Prints every file with its size, what it is for, its SHA-256 and its hosts. Downloads nothing. |
| `--out <dir>` | Puts the files in `<dir>` instead of `assets/hand_detection/models/`. `<dir>` must be inside the app. Load the files with `HandModels.bundled(directory: '<dir>')`. |
| `--host <url>` | Downloads from this host instead of the default hosts. Repeat it for more hosts; they are tried in order. A default host's URL keeps its meaning (see [`hosts`](#hosts)). |
| `--force` | Downloads again even when a verified copy is already there. |
| `--no-pubspec` | Leaves `pubspec.yaml` alone and prints the lines to add. |
| `-h`, `--help` | Prints the help. |

Pass only one of `--auto`, `--models` and `--all`.

**How `--auto` decides.** The command reads every `.dart` file under `lib/`.
Comments and the text inside strings do not count. It is a text scan, not a
compiler, and when it cannot tell which value an argument has, it bundles
every file that argument could need and says so:

1. If neither `HandDetector` nor `initialize` appears anywhere, it bundles nothing and exits with code 1.
2. For each call of it (`HandDetector(...)`, `HandDetector.create(...)`,
   `HandDetector.modelFilesFor(...)`, ...), it reads the named arguments in the
   table below. A missing argument means its default. A constant (`true`,
   `false`, `EnumType.value` or `.value`) bundles that value's files. Any
   other expression (a variable, a condition) bundles the files of every
   value. If the class is only mentioned and never called, the defaults are
   used once.
3. The names in the last rows add their files wherever they appear outside
   those arguments (for example a model passed through a variable).

| Code in your `lib/` | Files it bundles |
|---|---|
| Any use of `HandDetector` or `initialize` | `hand_detection.tflite` |
| `mode: HandMode.boxes` | no extra file |
| `mode: HandMode.boxesAndLandmarks` (also when the argument is left out) | `hand_landmark_full.tflite` |
| `enableGestures: true` | `gesture_embedder.tflite`, `canned_gesture_classifier.tflite` |
| `enableGestures: false` (also when the argument is left out) | no extra file |
| `HandMode.boxesAndLandmarks` anywhere else in `lib/` | `hand_landmark_full.tflite` |
| `HandMode.values` anywhere else in `lib/` | `hand_landmark_full.tflite` |

`initialize` is a trigger because `HandDetector()` is often followed by
`detector.initialize(mode: ..., enableGestures: ...)`. The scanner matches
the name only, so a call to any other `initialize(...)` in your `lib/`
(another package's, or your own) also counts as a use of hand_detection,
with the defaults. If that bundles files you do not need, use `--models`.

After downloading, `--auto` names the files in the package's folder (or the
`--out` folder) that your code no longer needs, so you can delete them to make
the app smaller. It never deletes anything itself. To bundle less than
`--auto` chooses, use `--models`.

**Checks and retries.** Every download is checked against its SHA-256. A file
that is already in the folder with the right SHA-256 is skipped (`--force`
downloads it again); a file with a wrong SHA-256 is downloaded again. Each
host gets 3 attempts, with waits of 1 s and then 2 s, for network errors,
timeouts (30 s), HTTP 408, 429 and 5xx, and wrong bytes. Any other HTTP status
(for example 403 or 404) moves to the next host at once. The command has no
flags for the attempts or the timeout.

**Exit codes.** `0` when every file is ready; `1` when a file failed, when
there is no `lib/` folder, or when `--auto` found no use; `64` for invalid
arguments (an unknown flag or file name, more than one of `--auto`, `--models`
and `--all`, or an `--out` that names the app's root folder).

**`pubspec.yaml`.** The command adds each folder it wrote to under
`flutter:` `assets:`, unless it is already listed:

```yaml
flutter:
  assets:
    - assets/hand_detection/models/
```

Flutter does not include subfolders of a listed folder, so the folder itself
must be listed. Rebuild the app after running the command: a hot reload does
not add assets. If `--out` names a folder outside the current folder, the
command prints a note and does not edit `pubspec.yaml`.

### Runtime download options

`HandModels.download()` and `HandModels.bundledThenDownload()` take the same options.
Every one is optional:

```dart
final models = HandModels.download(
  hosts: ['https://models.example.com/hand_detection', ...HandModels.defaultHosts],
  allowedModels: {'gesture_embedder.tflite'},
  cacheDirectory: '/path/to/a/folder/of/its/own',
  attemptsPerHost: 3,
  timeout: const Duration(seconds: 30),
  fetcher: ModelFetcher.platform(),
);
```

| Option | Default | What it does |
|--------|---------|--------------|
| `hosts` | `HandModels.defaultHosts` | The hosts to download from, in order. Replaces the default hosts. |
| `allowedModels` | every file | The only files this provider ever downloads. Any other file fails with reason `notAllowed`, without touching the network. A name that is not a file of the package throws `ArgumentError` at once. |
| `cacheDirectory` | the app's data folder | Where downloaded files are stored (see [Where downloads are stored](#where-downloads-are-stored)). Ignored on the web. |
| `attemptsPerHost` | `3` | Attempts at each host before the next one. Must be at least 1. |
| `timeout` | 30 seconds | How long to wait for a host to answer, and for the next part of a file once it is arriving. Must be more than zero. |
| `fetcher` | `ModelFetcher.platform(timeout: timeout)` | Performs every HTTP GET. Replaces the `httpClient` option of earlier versions. |
| `headerTimeout` | `timeout` | How long to wait for a host's response headers. Must be more than zero. |
| `onCacheWriteFailed` | a line in the app's log | Web only: called with a file the browser refused to store (quota). The file is then kept in memory for this page only. |
| `directory`, `bundle` | each file's asset folder, `rootBundle` | `bundledThenDownload` only: where the bundled files are, as in `HandModels.bundled()`. |

A bad `attemptsPerHost` or `timeout` throws `ArgumentError` when the provider
is created.

#### hosts

A host is a base URL: the file name is added to it, so
`https://models.example.com/hand_detection` serves
`https://models.example.com/hand_detection/gesture_embedder.tflite`. Your own host can carry any
subset of the files: every file is checked against its SHA-256, whichever host
served it. Spread `HandModels.defaultHosts` after your own to keep the defaults as
fallbacks.

The default hosts are the package's GitHub release and its Hugging Face mirror.
On the web, GitHub release downloads send no CORS headers, so the web default is
the same files on `raw.githubusercontent.com` at the release tag:

| Platform | `defaultHosts`, in order |
|---|---|
| Android, iOS, macOS, Windows, Linux | `https://github.com/hugocornellier/hand_detection/releases/download/models-v1`<br>`https://huggingface.co/hugocornellier/hand_detection-models/resolve/169159798e8c789dff235246597ce188b806504f` |
| Web | `https://raw.githubusercontent.com/hugocornellier/hand_detection/models-v1/assets/models`<br>`https://huggingface.co/hugocornellier/hand_detection-models/resolve/169159798e8c789dff235246597ce188b806504f` |

Every file is on both hosts.

A default host's URL in `hosts` stands for its kind (GitHub or Hugging Face),
not for that exact URL: for each file it means that file's own host of that
kind, and on the web the GitHub release URL means the `raw.githubusercontent.com`
one. A file the kind does not carry skips it. Trailing slashes
are ignored and the same URL is tried only once. With `hosts: []` nothing is
downloaded and every file fails with reason `notFound`.

#### Retries

Each host gets `attemptsPerHost` attempts (by default 3, with waits of 1 s and
then 2 s) for network errors, timeouts, HTTP 408, 429 and 5xx, and wrong bytes
(a SHA-256 that does not match, including a file cut short). Any other HTTP
status (for example 403 or 404) moves to the next host at once. When every
host has failed, loading throws a `HandModelException` (see [Errors](#errors)).

#### fetcher

On Android, iOS, macOS, Windows and Linux, downloads use `dart:io`'s
`HttpClient`, which follows redirects and uses the `http_proxy`,
`https_proxy` and `no_proxy` environment variables but not the system's proxy
settings. On the web they use the browser's `fetch`. To use your own HTTP stack
(a proxy, authentication headers, a test double), pass a `fetcher:`, a
`ModelFetcher` whose `get(uri)` returns a `ModelFetchResponse` (the status
code, the content length if known, and the body as a byte stream):

```dart
class MyFetcher extends ModelFetcher {
  @override
  Future<ModelFetchResponse> get(Uri uri) async {
    final response = await myHttp.get(uri); // your client
    return ModelFetchResponse(
      statusCode: response.statusCode,
      contentLength: response.contentLength,
      body: response.byteStream,
    );
  }
}

final models = HandModels.download(fetcher: MyFetcher());
```

`get` must follow redirects itself and return every status code as it is. It
throws only when there is no answer at all (no network, a DNS or TLS error, a
refused connection). The provider does the retries, the timeout and the
SHA-256 check. To add something to the default fetcher, wrap it:

```dart
class LoggingFetcher extends ModelFetcher {
  final ModelFetcher _inner = ModelFetcher.platform();

  @override
  Future<ModelFetchResponse> get(Uri uri) {
    print('GET $uri');
    return _inner.get(uri);
  }
}
```

### Checking, downloading and removing files

```dart
final models = HandModels.download();
final files = HandDetector.modelFilesFor(enableGestures: true);

final missing = await models.missing(files); // never uses the network
if (missing.isNotEmpty) {
  await models.download(files, onProgress: (p) {
    print('${p.file} (${p.fileIndex + 1} of ${p.fileCount}): '
        '${(p.fraction * 100).round()}% of all files');
  });
}
final detector = await HandDetector.create(models: models, enableGestures: true);

final cached = await models.isAvailable('gesture_embedder.tflite');
await models.remove('gesture_embedder.tflite'); // one cached file
await models.clearCache(); // this package's own cached model files only
```

| Member | What it does |
|--------|--------------|
| `HandDetector.modelFilesFor(...)` | The files a detector configuration needs. Takes the same configuration arguments as the detector. |
| `models.missing(files)` | The files among `files` that are neither bundled nor cached, so loading them would download them (or fail, with `HandModels.bundled()`). Never uses the network. Always empty for `HandModels.custom()`. |
| `models.download(files, onProgress: ...)` | Downloads and caches the missing files, without loading them into a detector. Every file is checked first: with `HandModels.bundled()` a missing file fails with `notBundled`, and a file not in `allowedModels` fails with `notAllowed`, before anything is downloaded. |
| `models.isAvailable(file)` | Whether `file` can be loaded without the network: bundled, or cached with the right SHA-256 (a cached copy with a wrong SHA-256 is deleted). Always true for `HandModels.custom()`. |
| `models.remove(file)` | Deletes the cached copy of `file`. Does nothing for `HandModels.bundled()` and `HandModels.custom()`; bundled files are never removed. |
| `models.clearCache()` | Deletes the cached copies of this package's own model files, and partial downloads of them. Nothing else is ever deleted (another file in a `cacheDirectory:` folder stays). Does nothing for `HandModels.bundled()` and `HandModels.custom()`. |
| `models.load(file)` | The bytes of `file`, from wherever this provider gets them. Detectors call it; you rarely need to. |
| `HandModels.files` | Every model file of the package (`ModelFile`: `name`, `sizeBytes`, `sha256`, `description`, ...). |
| `HandModels.defaultHosts` | The default hosts for the current platform (see [hosts](#hosts)). |

Every method throws `ArgumentError` for a name that is not a file of the
package.

`onProgress` receives a `ModelDownloadProgress` while each file arrives:

| Field | Meaning |
|-------|---------|
| `file` | The file being downloaded. |
| `fileIndex` | Its position among the files being downloaded, from 0. |
| `fileCount` | How many files are being downloaded (files already available are not counted). |
| `fileBytes`, `fileTotal` | Bytes of this file received so far, and its size. |
| `bytes`, `totalBytes` | Bytes of all files received so far, and their total size. |
| `fraction` | `bytes / totalBytes`, from 0.0 to 1.0, over all files. |

The last event always has a `fraction` of 1.0 when the download succeeds. When
nothing is missing there is a single event, with `fileCount` 0 and a `fraction`
of 1.0.

### Where downloads are stored

Downloaded files are stored in `<app folder>/<package>/<release tag>/`, here
`<app folder>/hand_detection/models-v1/`, where the app folder is:

| Platform | App folder |
|----------|------------|
| Android | The app's `files` folder (`/data/user/<user>/<application id>/files`), the folder `path_provider`'s `getApplicationSupportDirectory()` returns. |
| iOS | `Library/Application Support` in the app's container, as `getApplicationSupportDirectory()`. |
| macOS | `~/Library/Application Support/<bundle id>` (inside the app's container when it is sandboxed), as `getApplicationSupportDirectory()`. |
| Windows | `%LOCALAPPDATA%\<executable name>` |
| Linux | `$XDG_DATA_HOME/<executable name>`, or `~/.local/share/<executable name>` when `XDG_DATA_HOME` is not set to an absolute path. |
| Web | No folder: the browser's Cache Storage, in a cache named `hand_detection-models-v1`. |

- `cacheDirectory:` wins over all of these on native platforms: every
  downloaded file then goes straight into that folder, with no subfolders.
  It can be any folder of the app: `clearCache()` deletes only this package's
  own model files there (and partial downloads of them), never another file.
- On Android, if the app's folder cannot be found, files go to a folder under
  the temporary folder, and the app's log says so once.
- On the web, if Cache Storage is not available (an insecure origin, some
  private modes) or is full, files are kept in memory until the page is closed.
- If the folder cannot be found or written (for example `LOCALAPPDATA` or
  `HOME` is not set), loading fails with reason `cacheWriteFailed`; pass a
  writable `cacheDirectory:`.
- A file is written to a temporary name and then renamed, so a crash never
  leaves half a file. A cached file is checked against its SHA-256 each time it
  is read; a bad copy is deleted and downloaded again.
- Bundled files are never copied into the cache.

### Errors

Every model loading failure is a `HandModelException` (a subclass of
`ModelException`) with:

- `file`: the file that could not be loaded;
- `reason`: a `ModelErrorReason` (table below);
- `attempts`: every attempt in order (the bundle check, the `allowedModels`
  check, then each download), each a `ModelAttempt` with `host` (`GitHub`,
  `Hugging Face`, a host name, `bundle` or `cache`), `uri`, `reason`,
  `statusCode` and `detail`;
- `message`: a first line that sums up every attempt (for example
  `GitHub 3x offline; Hugging Face 3x offline`), then what to do.

```dart
try {
  final detector = await HandDetector.create(models: HandModels.download());
} on HandModelException catch (e) {
  print('${e.file}: ${e.reason}');
  for (final attempt in e.attempts) {
    print(attempt); // host (url): what went wrong
  }
  print(e.message);
}
```

`HandModelException` extends `ModelException`, which this package also exports.
`ModelException`, `ModelErrorReason`, `ModelFile` and the other shared names
come from flutter_litert's [model loading](https://pub.dev/packages/flutter_litert#model-loading-types-for-packages), so every detection
package built on it (flutter_litert 4.5.0 or later) exports the same types,
and an app that imports two of them needs no import prefix for these names.

| `reason` | When | What to do |
|----------|------|------------|
| `notBundled` | `HandModels.bundled()` and the file is not in the app's assets. | Run the command the message gives (`dart run hand_detection:download_models --models <file>`), check that `pubspec.yaml` lists the folder, and rebuild the app. Or download the file at run time (C or D). |
| `notAllowed` | The file is not in `allowedModels`. Nothing was downloaded. | Add it to `allowedModels`, bundle it, or use a configuration that does not need it. |
| `offline` | No host could be reached at all. | Check that the device is online. Android release builds need the `INTERNET` permission and sandboxed macOS apps the `network.client` entitlement (see [Platform notes](#platform-notes-for-runtime-downloads)). On the web, check that every host sends CORS headers. |
| `timeout` | No host answered in time, or a download stalled for longer than `timeout` (some hosts may have been unreachable). | Check the connection, or pass a longer `timeout:`. |
| `notFound` | Every host answered 404 (or `hosts` had none that carries the file). | Check that each of your hosts serves `<host>/<file>`, or spread `HandModels.defaultHosts` into `hosts`. |
| `httpError` | The hosts answered with other errors (such as 403 or 503, or a mix of errors). | Try again later; `attempts` shows each answer. |
| `checksumMismatch` | A host sent bytes that do not match the SHA-256 (a wrong or stale mirror, a captive portal, a file cut short). | Check your own hosts' files; on a public network, sign in to it first. |
| `cacheWriteFailed` | The file was downloaded and verified but could not be stored. | Free some storage, or pass a writable `cacheDirectory:`. |

Other errors:

| Exception | When |
|-----------|------|
| `ArgumentError` | A name that is not a file of the package (in `allowedModels`, `load`, `missing`, `download`, `isAvailable` or `remove`), or `attemptsPerHost` below 1 or a `timeout` that is not positive. |
| `StateError` | A detection call before `initialize()` (or `create()`), or `initialize()` called twice without `dispose()`. |

### Platform notes for runtime downloads

These apply to C and D only; bundled models need nothing.

- **Android:** release builds need
  `<uses-permission android:name="android.permission.INTERNET"/>` in
  `android/app/src/main/AndroidManifest.xml` (debug builds have it already).
- **macOS:** a sandboxed app needs
  `<key>com.apple.security.network.client</key><true/>` in both
  `macos/Runner/DebugProfile.entitlements` and `macos/Runner/Release.entitlements`.
- **iOS, Linux, Windows:** nothing to add.
- **Web:** hosts must send CORS headers. The web default hosts
  (`raw.githubusercontent.com` and Hugging Face) do; GitHub release downloads
  (`github.com/.../releases/download/...`) do not, so a GitHub release URL in
  `hosts` is turned into its `raw.githubusercontent.com` form for the package's
  own files. Downloads are cached in the browser's Cache Storage.

Without network access a download fails with reason `offline` (or `timeout`).
Bundle the models (A or B) for apps that must work offline.

### No extra dependencies

Model loading is flutter_litert's [model loading](https://pub.dev/packages/flutter_litert#model-loading-types-for-packages), which this package
already depends on. On Android, iOS, macOS, Linux and Windows a download
streams to disk (a large file is never held whole in memory) and a cut
download resumes where it stopped, also after an app restart; its docs cover
this and `loadFile` and `importFile`.

Model loading adds no packages to your app: no `http`, no `crypto` and no
`path_provider`. The SHA-256 check is built in, downloads use `dart:io`'s
`HttpClient` (the browser's `fetch` on the web), and the cache folder is found
without a plugin. `download_models` is plain Dart and runs with the Flutter SDK
alone.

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
>   camera_desktop: ^3.0.0   # required for Windows, macOS, and Linux streaming
> ```
>
> The frame's byte order (BGRA or RGBA) is read from `CameraImage.format.raw`, so camera_desktop 1.x, 2.x and 3.x all work without an `isBgra` argument.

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
