#!/usr/bin/env bash
# C++ offline CSV/curated-gold verification. No GPU, model, Python or network.
set -Eeuo pipefail
if (($#)); then printf '%s\n' 'Usage: ./tools/check_observed_longmem.sh (no arguments)' >&2; exit 2; fi
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CXX="${CXX:-g++}"
command -v "$CXX" >/dev/null || { echo 'Install a C++17 compiler, e.g. g++.' >&2; exit 1; }
WORK="$(mktemp -d "${TMPDIR:-/tmp}/llama-observed-check.XXXXXXXX")"
trap 'rm -rf -- "$WORK"' EXIT
"$CXX" -std=c++17 -O2 -Wall -Wextra -Wpedantic \
  -I"$ROOT/contextlab_cpp/third_party" \
  "$ROOT/tools/verify_longmem_observed.cpp" -o "$WORK/verify_longmem_observed"
LC_ALL=C "$WORK/verify_longmem_observed" "$ROOT"
