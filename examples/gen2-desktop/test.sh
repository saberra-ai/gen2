#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${PIO_TEST_MODEL:?Set PIO_TEST_MODEL to the absolute path to a local chat GGUF}"
./build.sh
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
ditto .build/Brook.app "$scratch/Brook.app"
cd "$scratch"
unset DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH
codesign --verify --deep --strict Brook.app
./Brook.app/Contents/MacOS/Brook --smoke
