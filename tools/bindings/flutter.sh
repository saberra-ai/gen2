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
import re

path = Path("android/app/build.gradle.kts")
source = re.sub(r"minSdk\s*=\s*flutter.minSdkVersion", "minSdk = 28", path.read_text())
path.write_text(source)
PY
flutter build apk --debug --target-platform android-arm64
apk=build/app/outputs/flutter-apk/app-debug.apk
for lib in libgen2_ffi.so libc++_shared.so; do
    unzip -l "$apk" "lib/arm64-v8a/$lib"
done
