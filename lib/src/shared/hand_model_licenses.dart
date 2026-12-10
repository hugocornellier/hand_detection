import 'package:flutter/foundation.dart';

/// The NOTICE file of this package: the licences of the model files it loads.
///
/// A unit test checks that it equals the NOTICE file at the package root.
@visibleForTesting
const String handModelNotice = r'''hand_detection
Copyright 2026 Hugo Cornellier

The Dart source code of this package is licensed under the Apache License,
Version 2.0. See LICENSE.

The model files this package uses are not part of the pub.dev package. They are
published as assets of the models-v1 release
(https://github.com/hugocornellier/hand_detection/releases/tag/models-v1)
and mirrored at https://huggingface.co/hugocornellier/hand_detection-models
(commit 169159798e8c789dff235246597ce188b806504f). Apps that bundle or
download them must keep the notice below.

--------------------------------------------------------------------------------
GOOGLE MEDIAPIPE MODELS (Apache License, Version 2.0)
--------------------------------------------------------------------------------

The following files were created by Google LLC as part of MediaPipe
(https://github.com/google-ai-edge/mediapipe) and are redistributed unmodified
under the Apache License, Version 2.0
(https://www.apache.org/licenses/LICENSE-2.0). Where a file was taken out of a
MediaPipe .task bundle (a zip archive), the member was extracted as stored, so
its bytes are exactly Google's. Some files carry a different file name than
upstream; their contents are unchanged.

    hand_detection.tflite
        from https://storage.googleapis.com/mediapipe-assets/palm_detection_full.tflite
    hand_landmark_full.tflite
        from https://storage.googleapis.com/mediapipe-assets/hand_landmark_full.tflite
    gesture_embedder.tflite
        from https://storage.googleapis.com/mediapipe-assets/gesture_recognizer/gesture_embedder.tflite
    canned_gesture_classifier.tflite
        member hand_gesture_recognizer.task/canned_gesture_classifier.tflite of
        https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task

Google's model cards for these models are linked from README.md. The MediaPipe
source repository carries no NOTICE file of its own.
''';

bool _handModelLicensesRegistered = false;

/// Adds [handModelNotice] to the app's licence page ([LicenseRegistry]), once.
///
/// Called when a detector first loads its models, so an app that shows
/// `showLicensePage` lists the model licences next to the package licence.
void registerHandModelLicenses() {
  if (_handModelLicensesRegistered) return;
  _handModelLicensesRegistered = true;
  LicenseRegistry.addLicense(
    () => Stream<LicenseEntry>.value(
      const LicenseEntryWithLineBreaks([
        'hand_detection models',
      ], handModelNotice),
    ),
  );
}
