#!/usr/bin/env bash
# Build an isolated Flutter app from a staged path dependency without installing it.
set -euo pipefail
package=$(cd "${1:?usage: flutter.sh path/to/staged/gen2}" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
flutter create --empty --platforms=android --project-name gen2_consumer "$work/app"
cd "$work/app"
flutter pub add gen2 --path="$package"
cat >lib/main.dart <<'DART'
import 'dart:ffi';
import 'package:flutter/widgets.dart';
import 'package:gen2/gen2.dart';

void main() {
  final api = Native(DynamicLibrary.open('libgen2_ffi.so'));
  final schema = api.gen2_v1_schema_version();
  if (api.gen2_abi_version() != 1 || schema != 1) {
    throw UnsupportedError('Expected Gen2 v1');
  }
  runApp(Text('Gen2 v$schema', textDirection: TextDirection.ltr));
}
DART
python3 - <<'PY'
from pathlib import Path
import os
import re

path = Path("android/app/build.gradle.kts")
source = re.sub(r"minSdk\s*=\s*flutter.minSdkVersion", "minSdk = 28", path.read_text())
if ndk := os.environ.get("ANDROID_NDK"):
    properties = (Path(ndk) / "source.properties").read_text()
    version = re.search(r"^Pkg\.Revision\s*=\s*([0-9.]+)\s*$", properties, re.M)[1]
    source = source.replace("ndkVersion = flutter.ndkVersion", f'ndkVersion = "{version}"')
path.write_text(source)
PY
flutter build apk --debug --target-platform android-arm64
apk=build/app/outputs/flutter-apk/app-debug.apk
python3 - "$apk" "$package" <<'PYTHON'
import hashlib
from pathlib import Path
import sys
import zipfile

native = Path(sys.argv[2]) / "android/src/main/jniLibs/arm64-v8a"
with zipfile.ZipFile(sys.argv[1]) as apk:
    if "classes.dex" not in apk.namelist() or not any(
            name.startswith("assets/flutter_assets/") for name in apk.namelist()):
        raise SystemExit("Missing app code or Flutter assets")
    for name in ("libflutter.so", "libgen2_ffi.so", "libc++_shared.so"):
        data = apk.read("lib/arm64-v8a/" + name)
        if data[:5] != b"\x7fELF\x02" or int.from_bytes(data[18:20], "little") != 183:
            raise SystemExit(f"Expected a 64-bit AArch64 library for {name}")
        if name != "libflutter.so" and data != (native / name).read_bytes():
            raise SystemExit(f"APK contains a different {name} than the staged plug-in")
        print(name, len(data), hashlib.sha256(data).hexdigest())
PYTHON
