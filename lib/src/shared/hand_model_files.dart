import 'hand_types.dart';

/// File names of the model files hand_detection loads.
///
/// They match [HandModels.files] (the model manifest) and the files of the
/// models-v1 release.
abstract final class HandModelFiles {
  /// MediaPipe palm detector (stage 1, every mode).
  static const String palmDetection = 'hand_detection.tflite';

  /// MediaPipe hand landmark model, full variant
  /// ([HandMode.boxesAndLandmarks]).
  static const String handLandmark = 'hand_landmark_full.tflite';

  /// MediaPipe gesture embedder (gesture recognition).
  static const String gestureEmbedder = 'gesture_embedder.tflite';

  /// MediaPipe canned gesture classifier (gesture recognition).
  static const String gestureClassifier = 'canned_gesture_classifier.tflite';
}

/// Model files a detector with these settings loads, in load order: the palm
/// detector, then the landmark model in [HandMode.boxesAndLandmarks], then
/// the two gesture models when [enableGestures] is true in that mode.
///
/// Gestures run on landmarks, so [HandMode.boxes] loads neither the landmark
/// model nor the gesture models.
List<String> handModelFilesFor({
  HandMode mode = HandMode.boxesAndLandmarks,
  bool enableGestures = false,
}) => [
  HandModelFiles.palmDetection,
  if (mode == HandMode.boxesAndLandmarks) HandModelFiles.handLandmark,
  if (mode == HandMode.boxesAndLandmarks && enableGestures) ...[
    HandModelFiles.gestureEmbedder,
    HandModelFiles.gestureClassifier,
  ],
];
