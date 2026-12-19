#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
: "${GEN2_LIBRARY:?Set GEN2_LIBRARY to the absolute path to the v1 shared library}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
npm pack --silent --offline --pack-destination "$tmp"
cp tests/consumer.test.cjs "$tmp"
cd "$tmp"
printf '{"private":true}\n' >package.json
npm install --offline --no-audit --no-fund --foreground-scripts ./gen2-node-*.tgz
node --test --test-timeout=120000 consumer.test.cjs
