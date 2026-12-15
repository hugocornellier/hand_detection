// File-system helpers for model_loading_integration_test.dart. The test runs
// natively and in a browser, so it cannot import dart:io itself: the native
// side is model_loading_files_io.dart, and the web side (where the tests that
// use these are skipped) throws.
export 'model_loading_files_web.dart'
    if (dart.library.io) 'model_loading_files_io.dart';
