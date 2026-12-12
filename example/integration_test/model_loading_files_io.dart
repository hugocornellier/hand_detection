import 'dart:io';

/// The path separator of this platform.
String get pathSeparator => Platform.pathSeparator;

/// The app's `Directory.systemTemp`.
String get systemTempPath => Directory.systemTemp.path;

/// The running executable.
String get resolvedExecutable => Platform.resolvedExecutable;

/// The process environment (empty on iOS).
Map<String, String> get environment => Platform.environment;

/// The size of the file at [path].
int fileLength(String path) => File(path).lengthSync();

/// Whether a file exists at [path].
bool fileExists(String path) => File(path).existsSync();

/// Writes [bytes] to [path], creating its folder.
void writeBytes(String path, List<int> bytes) => File(path)
  ..parent.createSync(recursive: true)
  ..writeAsBytesSync(bytes, flush: true);

/// The bytes of the file at [path].
List<int> readBytes(String path) => File(path).readAsBytesSync();

/// Deletes the file at [path].
void deleteFile(String path) => File(path).deleteSync();

/// Creates a folder at [path] (and its parents).
void createFolder(String path) => Directory(path).createSync(recursive: true);

/// A new empty folder under the system temp folder.
String createTempFolder(String prefix) =>
    Directory.systemTemp.createTempSync(prefix).path;

/// Deletes the folder at [path] with everything in it.
void deleteFolder(String path) => Directory(path).deleteSync(recursive: true);
