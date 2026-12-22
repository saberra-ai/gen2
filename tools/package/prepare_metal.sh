#!/bin/sh
# Capture the installer's workload, then prove a fresh process can use the archive.
set -eu
cache=${1:?usage: prepare_metal.sh /absolute/private/cache command [args ...]}
shift
test "$#" -gt 0 || exit 2
case "$cache" in /*) ;; *) echo "Expected an absolute cache path" >&2; exit 2 ;; esac
umask 077
mkdir -p "$cache"
log=$(mktemp)
trap 'rm -f "$log"' EXIT
export GEN2_METAL_CACHE_DIR="$cache" GEN2_METAL_TRACE=1
run() {
    if ! "$@" 2>"$log"; then
        cat "$log" >&2
        exit 1
    fi
    cat "$log" >&2
}
GEN2_METAL_PREPARE=1 run "$@"
grep -q '^GEN2_METAL saved ' "$log" || { echo "No Metal archive saved" >&2; exit 1; }
GEN2_METAL_PREPARE=0 run "$@"
grep -q '^GEN2_METAL pipeline hit ' "$log" || { echo "No Metal archive hits" >&2; exit 1; }
