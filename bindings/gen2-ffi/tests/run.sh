#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
lib=${GEN2_FFI_LIB_DIR:-target/debug}
case "$lib" in
    /*) ;;
    *) lib=$PWD/$lib ;;
esac
for lang in c c++; do
    if [ "$lang" = c ]; then
        compiler=${CC:-cc}
        std=c11
    else
        compiler=${CXX:-c++}
        std=c++17
    fi
    "$compiler" -x "$lang" -std=$std -Wall -Wextra -Werror -pthread -Iinclude tests/consumer.c \
        -L"$lib" -lgen2_ffi -Wl,-rpath,"$lib" -o "$lib/consumer-$lang"
    DYLD_LIBRARY_PATH="$lib" "$lib/consumer-$lang" ${PIO_TEST_MODEL:+"$PIO_TEST_MODEL"}
    if [ -n "${PIO_TEST_MODEL:-}" ]; then
        "$compiler" -x "$lang" -std=$std -Wall -Wextra -Werror -Iinclude tests/prepare.c \
            -L"$lib" -lgen2_ffi -Wl,-rpath,"$lib" -o "$lib/prepare-$lang"
        DYLD_LIBRARY_PATH="$lib" "$lib/prepare-$lang" "$PIO_TEST_MODEL"
    fi
done
