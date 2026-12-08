/// Bare file names of the model files this package loads through
/// `loadModelBytes` (see `HandModelDownloader.modelFiles`). Internal; not
/// exported.
abstract final class HandModelFiles {
  /// Palm detector (stage 1).
  static const String palmDetection = 'hand_detection.tflite';

  /// Hand landmark model, 21 keypoints per hand (stage 2).
  static const String handLandmark = 'hand_landmark_full.tflite';

  /// Gesture embedder (only with `enableGestures`).
  static const String gestureEmbedder = 'gesture_embedder.tflite';

  /// Canned gesture classifier (only with `enableGestures`).
  static const String gestureClassifier = 'canned_gesture_classifier.tflite';
}
