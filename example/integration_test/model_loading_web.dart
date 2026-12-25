import 'model_loading_integration_test.dart' as tests;
import 'web_test_reporting.dart';

/// The model loading tests for `flutter drive` on the web, which cannot see
/// how a plain `test()` ended. Not named `_test.dart`, so that
/// `flutter test integration_test` does not run them a second time.
void main() {
  reportTestsToDriver();
  tests.main();
}
