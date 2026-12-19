#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ffi=../../../bindings/gen2-ffi
lib=$(cd "$ffi/target/debug" && pwd)
out="$lib/jni"
mkdir -p "$out"
"$JAVA_HOME/bin/javac" -d "$out" Native.java NativeSmoke.java
c++ -Wall -Wextra -Werror -std=c++17 -dynamiclib -I"$ffi/include" -I"$JAVA_HOME/include" \
    -I"$JAVA_HOME/include/darwin" native.cpp -L"$lib" -lgen2_ffi -Wl,-rpath,"$lib" -o "$out/libgen2_host.dylib"
"$JAVA_HOME/bin/java" -Djava.library.path="$out" -cp "$out" ai.saberra.gen2.text.NativeSmoke "${PIO_TEST_MODEL:?set PIO_TEST_MODEL}"
