#!/usr/bin/env bash
# FFTW Git omits generated sources. Its 3.3.11 release uses the same
# genfft, dft and rdft sources as our upstream revision a7b679c5.
set -eu
release=fftw-3.3.11
sha256=5630c24cdeb33b131612f7eb4b1a9934234754f9f388ff8617458d0be6f239a1
root=$(cd "$(dirname "$0")/.." && pwd)

if (( $# > 2 )); then
    echo "Usage: $0 [path/to/$release.tar.gz [build-staging-directory]]" >&2
    exit 2
fi
archive=${1:-"$root/dist/$release.tar.gz"}
if (( $# == 0 )) && [[ ! -f "$archive" ]]; then
    mkdir -p "$root/dist"
    archive=$(mktemp "$root/dist/.fftw.XXXXXX")
    trap 'rm -f -- "$archive"' EXIT
    curl -fsSL --proto '=https' "https://www.fftw.org/$release.tar.gz" -o "$archive"
fi
if [[ $(sha256sum < "$archive") != "$sha256  -" ]]; then
    echo "Incorrect SHA-256 for $release.tar.gz" >&2
    exit 1
fi

if (( $# < 2 )); then
    mkdir -p "$root/dist"
    target="$root/dist/$release.tar.gz"
    if [[ ! "$archive" -ef "$target" ]]; then cp -- "$archive" "$target"; fi
    exit 0
fi
root=$2
test -f "$root/threads/hpx.cpp" || { echo "Expected a private build tree" >&2; exit 1; }
# Import only CMake's generated sources and Fortran interfaces. Preserve
# existing files, including the tracked common/genus.c implementations.
tar -xzf "$archive" -C "$root" --strip-components=1 --skip-old-files \
    --wildcards --exclude='*/simd/common/genus.c' \
    "$release/dft/scalar/codelets/*.c" "$release/rdft/scalar/r2*/*.c" \
    "$release/*dft/simd/"{common,sse2,avx,avx2,avx2-128}"/*.c" \
    "$release/api/fftw3*.f*"
