// The web has no file system: the tests that use these are skipped there.

Never _native() => throw UnsupportedError('native platforms only');

String get pathSeparator => _native();
String get systemTempPath => _native();
String get resolvedExecutable => _native();
Map<String, String> get environment => _native();
int fileLength(String path) => _native();
bool fileExists(String path) => _native();
void writeBytes(String path, List<int> bytes) => _native();
List<int> readBytes(String path) => _native();
void deleteFile(String path) => _native();
void createFolder(String path) => _native();
String createTempFolder(String prefix) => _native();
void deleteFolder(String path) => _native();
