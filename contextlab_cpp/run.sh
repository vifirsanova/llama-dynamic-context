#!/usr/bin/env bash
# ContextLab: C++17/CUDA only for production tensor execution.
# Python, if necessary, bootstraps build tools only. NEVER a model/training backend.
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
umask 077
export CTX_CACHE_DIR="${CTX_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/contextlab}"
export CTX_MODEL_DIR="${CTX_MODEL_DIR:-$CTX_CACHE_DIR/models}"
export CTX_DATA_DIR="${CTX_DATA_DIR:-$CTX_CACHE_DIR/data}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS=1
mkdir -p "$CTX_CACHE_DIR" "$CTX_MODEL_DIR" "$CTX_DATA_DIR"
CMD="${1:-longmem}"; if (($#)); then shift; fi
if [[ "$CMD" == -h || "$CMD" == --help || "$CMD" == help ]]; then
 cat <<'HELP'
ContextLab 0.2 — STRICT CUDA, no automatic CPU tensor fallback
  ./run.sh                    # NEW LongMemEval Qwen→Qwen vs Qwen alone; 4 cells
  ./run.sh longmem-size        # vocabulary-only exact workload/token counts; no forward
  ./run.sh longmem-smoke       # 4 dev QA, isolated results/cuda-longmem-smoke
  ./run.sh longmem-pilot       # 100 new durable outputs in MAIN run; then resume
  ./run.sh longmem --resume    # same 500-QA series, another <=8h compute window
  ./run.sh longmem --stage extract --resume
  ./run.sh longmem --stage answer --resume
  ./run.sh longmem-ui --port 8082   # all/extract/answer/pilot/resume/stop/download UI
  ./run.sh longmem-bundle --out results/cuda-longmem  # verify + one Markdown export
  ./run.sh longmem-unpack --bundle RESULTS_FOR_ASSISTANT.md --out EMPTY_DIRECTORY
  ./run.sh longmem-test        # units only, NOT target CUDA acceptance
  ./run.sh longmem-plan        # no inference; short = evidence-session-only oracle
  # 500 QA != 500 extractor calls; size/pilot first. Local EM/F1 != official judge.
  ./run.sh setup-cuda          # opt-in CUDA Toolkit installation on Arch (never installs driver)
  ./run.sh build               # CUDA compiler + cuBLAS + native kernels + llama.cpp
  ./run.sh test                # CPU mathematical/reference units; NOT GPU acceptance
  ./run.sh cuda-check          # actual CUDA numerical kernels + optimizer/replay checks
  ./run.sh preflight          # actual CUDA/GGUF integration, BOTH supplied small models
  ./run.sh smoke              # short CUDA end-to-end matrix, all alpha settings
  ./run.sh night              # main sequential CUDA matrix, <=8h compute budget
  ./run.sh night --resume
  ./run.sh qwen-night          # only Qwen2.5-0.5B Q4, all 21 modes
  ./run.sh anchors             # NEW: 4 extractor/answerer pairs + shared controls; no training
  ./run.sh anchors-smoke       # 4 memory cases, including RU/update/retraction
  ./run.sh anchors --resume    # separate results/cuda-anchors; never old night outputs
  ./run.sh anchors --stage extract   # first, cache both extractors
  ./run.sh anchors --stage answer --resume  # then, answer from validated snapshots
  ./run.sh anchors-ui --port 8081    # separate anchors-only web interface
  ./run.sh anchors-plan       # show exact counts, no model inference
  ./run.sh anchors-report --out results/cuda-anchors
  ./run.sh anchors-test       # reference units, NOT target GPU acceptance
  ./run.sh ui --port 8080      # CUDA-backed web UI; http://localhost:8080
  ./run.sh plan --config configs/night.json
  ./run.sh doctor --config configs/night.json
  ./run.sh report --out results/cuda-night
  ./run.sh train --config configs/night.json --out results/cuda-night --resume
CUDA: one visible NVIDIA GPU; RTX 4070 = architecture 89 (default).
Environment: CUDA_VISIBLE_DEVICES=0, CTX_CUDA_ARCHITECTURES=89,
CTX_CUDA_HOST_COMPILER=/path/to/supported/g++, CTX_BUILD_JOBS=1,
CTX_CACHE_DIR / CTX_MODEL_DIR / CTX_DATA_DIR, CTX_OFFLINE=1.
CTX_CPU_REFERENCE=1 explicitly builds diagnostic CPU code; shipped configs STILL
require CUDA and refuse to run on that binary. CTX_CUDA=0 is NOT a fallback switch.
Exit 2: safe pause; rerun with --resume. Exit 1: failure, inspect log.
This native learner is NOT the exact Transformers LoRA/ST recipe.
HELP
 exit 0
fi
# Arch CUDA is often installed but absent from a shell's PATH.
if ! command -v nvcc >/dev/null; then
 for cuda_bin in "${CUDAToolkit_ROOT:-}/bin" "${CUDA_HOME:-}/bin" /opt/cuda/bin /usr/local/cuda/bin; do
  if [[ -x "$cuda_bin/nvcc" ]]; then export PATH="$cuda_bin:$PATH"; break; fi
 done
fi
cuda_install_help() {
 cat >&2 <<'CUDA_HELP'
STRICT CUDA: nvcc is missing. A working nvidia-smi is only the DRIVER, not the Toolkit.
If Arch Linux (check /etc/os-release):
  sudo pacman -S --needed cuda base-devel cmake ninja curl zlib
  export PATH=/opt/cuda/bin:$PATH
  nvcc --version
For an out-of-date Arch system, perform your normal full system upgrade first;
never do a partial `pacman -Sy` upgrade. Do NOT replace a working NVIDIA driver.
Other distributions: install an NVIDIA CUDA Toolkit >=12 (13 recommended on
recent glibc) and a compatible host C++ compiler. See docs/CUDA.md.
No CPU build/run has been substituted.
CUDA_HELP
}
if [[ "$CMD" == setup-cuda ]]; then
 [[ "${CTX_OFFLINE:-0}" != 1 ]] || { echo 'Offline: CUDA installation disabled' >&2; exit 1; }
 if command -v nvcc >/dev/null; then nvcc --version; exit 0; fi
 if command -v pacman >/dev/null; then
  elev=(); if [[ "$(id -u)" != 0 ]]; then elev=(sudo); fi
  "${elev[@]}" pacman -S --needed cuda base-devel cmake ninja curl zlib
  echo 'Toolkit installed. Open a fresh shell or export PATH=/opt/cuda/bin:$PATH.'
  exit 0
 fi
 cuda_install_help; exit 1
fi
BACKEND=cuda-strict-v2; CUDA=ON
if [[ "${CTX_CPU_REFERENCE:-0}" == 1 ]]; then
 BACKEND=cpu-ref-v2; CUDA=OFF
 echo 'DIAGNOSTIC CPU-REFERENCE BUILD selected explicitly; this is NOT CUDA acceptance.' >&2
elif [[ "${CTX_CUDA:-1}" == 0 ]]; then
 echo 'CTX_CUDA=0 is forbidden. For reference unit tests ONLY use CTX_CPU_REFERENCE=1 ./run.sh test.' >&2
 exit 1
fi
# Separate binaries/caches so the anchors extension does not replace an old run's executable.
case "$CMD" in
 longmem|longmem-*)
  if [[ "$CUDA" == ON ]]; then BACKEND=cuda-longmem-v1; else BACKEND=cpu-ref-longmem-v1; fi ;;
 anchors|anchors-*)
  if [[ "$CUDA" == ON ]]; then BACKEND=cuda-anchors-v1; else BACKEND=cpu-ref-anchors-v1; fi ;;
esac
NVCC=""
if [[ "$CUDA" == ON ]]; then
 command -v nvcc >/dev/null || { cuda_install_help; exit 1; }
 NVCC="$(command -v nvcc)"
 echo "STRICT CUDA build: $NVCC; architecture ${CTX_CUDA_ARCHITECTURES:-89}; NO CPU tensor fallback."
fi
install_system_if_needed() {
 local missing=0
 for tool in g++ make curl tar sha256sum; do command -v "$tool" >/dev/null || missing=1; done
 [[ -f /usr/include/zlib.h ]] || missing=1
 if ((missing)); then
  [[ "${CTX_OFFLINE:-0}" != 1 ]] || { echo 'Offline: required system build dependencies are missing.' >&2; exit 1; }
  local -a elev=()
  if [[ "$(id -u)" != 0 ]]; then
   if command -v sudo >/dev/null && sudo -n true 2>/dev/null; then elev=(sudo -n)
   else echo 'Install build tools once with sudo: base-devel/cmake/curl/zlib (Arch), or build-essential/curl/python3-pip/zlib1g-dev (Debian/Ubuntu).' >&2; exit 1; fi
  fi
  if command -v pacman >/dev/null; then
   "${elev[@]}" pacman -S --noconfirm --needed base-devel cmake ninja curl zlib
  elif command -v apt-get >/dev/null; then
   "${elev[@]}" apt-get update
   DEBIAN_FRONTEND=noninteractive "${elev[@]}" apt-get install -y --no-install-recommends build-essential ca-certificates curl python3 python3-pip zlib1g-dev
  else echo 'Install a C++17 compiler, make, curl, tar, sha256sum and zlib development headers.' >&2; exit 1; fi
 fi
}
install_system_if_needed
CMAKE=""
if command -v cmake >/dev/null && cmake --version | head -1 | grep -Eq 'version (3\.(2[4-9]|[3-9][0-9])|[4-9]\.)'; then CMAKE="$(command -v cmake)"; fi
if [[ -z "$CMAKE" ]]; then
 CMAKE="$CTX_CACHE_DIR/bootstrap/cmake/data/bin/cmake"
 if [[ ! -x "$CMAKE" ]]; then
  [[ "${CTX_OFFLINE:-0}" != 1 ]] || { echo 'Offline: missing CMake bootstrap' >&2; exit 1; }
  command -v python3 >/dev/null || { echo 'Install cmake >=3.24 or Python 3/pip.' >&2; exit 1; }
  python3 -m pip install --disable-pip-version-check --no-warn-script-location --target "$CTX_CACHE_DIR/bootstrap" 'cmake==3.31.6' 'ninja==1.11.1.4'
 fi
fi
ARCHIVE="${CTX_LLAMA_ARCHIVE:-$ROOT/vendor/llama.cpp-63412d8.tar.gz}"
PIN=63412d8737b3efa30748dd79ceb2c93487e19f2b
SHA=2face22c0b5a3cacd1950c27f68d43506031b3ff1e4a09846dedd6eca54ed603
if [[ ! -f "$ARCHIVE" ]]; then
 [[ "${CTX_OFFLINE:-0}" != 1 ]] || { echo 'Offline: missing pinned runtime archive' >&2; exit 1; }
 mkdir -p "$(dirname "$ARCHIVE")"
 curl --fail --location --retry 3 --output "$ARCHIVE.part" "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$PIN"
 echo "$SHA  $ARCHIVE.part" | sha256sum --check --status || { rm -f "$ARCHIVE.part"; echo 'Runtime archive checksum mismatch' >&2; exit 1; }
 mv "$ARCHIVE.part" "$ARCHIVE"
fi
echo "$SHA  $ARCHIVE" | sha256sum --check --status || { echo 'Pinned runtime checksum mismatch' >&2; exit 1; }
DEPS="$CTX_CACHE_DIR/deps/llama.cpp-$PIN-ctxcuda-v2"
if [[ ! -f "$DEPS/.contextlab-pinned" ]]; then
 mkdir -p "$CTX_CACHE_DIR/deps"
 if [[ -d "$DEPS" ]] && [[ -n "$(ls -A "$DEPS")" ]]; then echo "Refusing to replace unmarked dependency directory: $DEPS" >&2; exit 1; fi
 mkdir -p "$DEPS"
 tar -xzf "$ARCHIVE" --strip-components=1 -C "$DEPS"
 printf '%s\n' "$PIN" > "$DEPS/.contextlab-pinned"
fi
[[ "$(cat "$DEPS/.contextlab-pinned")" == "$PIN" ]] || { echo 'Dependency commit mismatch' >&2; exit 1; }
BUILD="$CTX_CACHE_DIR/build-$BACKEND"
if [[ -f "$BUILD/CMakeCache.txt" ]] && ! grep -Fxq "CMAKE_HOME_DIRECTORY:INTERNAL=$ROOT" "$BUILD/CMakeCache.txt"; then
 echo "Project moved. Remove ONLY $BUILD (not models/data), or set a new CTX_CACHE_DIR." >&2; exit 1
fi
cmake_args=(-S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DLLAMA_SOURCE_DIR="$DEPS" -DCTXLAB_CUDA="$CUDA" -DCMAKE_CXX_FLAGS_RELEASE='-O2 -DNDEBUG' -DCMAKE_C_FLAGS_RELEASE='-O2 -DNDEBUG')
if [[ "$CUDA" == ON ]]; then
 cmake_args+=(-DCMAKE_CUDA_COMPILER="$NVCC" -DCUDAToolkit_ROOT="$(cd "$(dirname "$NVCC")/.." && pwd)" -DCMAKE_CUDA_ARCHITECTURES="${CTX_CUDA_ARCHITECTURES:-89}")
 if [[ -n "${CTX_CUDA_HOST_COMPILER:-}" ]]; then cmake_args+=(-DCMAKE_CUDA_HOST_COMPILER="$CTX_CUDA_HOST_COMPILER"); fi
fi
"$CMAKE" "${cmake_args[@]}"
"$CMAKE" --build "$BUILD" --parallel "${CTX_BUILD_JOBS:-1}"
BIN="$BUILD/contextlab"
case "$CMD" in
 build|anchors-build|longmem-build) echo "Built $BIN"; exit 0 ;;
 test|anchors-test|longmem-test)
  CTEST="$(dirname "$CMAKE")/ctest"; [[ -x "$CTEST" ]] || CTEST="$(command -v ctest)"
  exec "$CTEST" --test-dir "$BUILD" --output-on-failure "$@" ;;
 longmem|longmem-smoke|longmem-pilot)
  "$BUILD/contextlab_longmem_tests"
  PROFILE=longmem; OUTPUT=results/cuda-longmem; EXTRA=()
  if [[ "$CMD" == longmem-smoke ]]; then PROFILE=longmem-smoke; OUTPUT=results/cuda-longmem-smoke; fi
  if [[ "$CMD" == longmem-pilot ]]; then EXTRA=(--stop-after-items 100); fi
  exec "$BIN" longmem --config "configs/$PROFILE.json" --out "$OUTPUT" "${EXTRA[@]}" "$@" ;;
 longmem-ui) exec "$BIN" longmem-serve --config configs/longmem.json --out results/cuda-longmem "$@" ;;
 anchors|anchors-night|anchors-smoke)
  # Anchors' normal launch does not execute the legacy toy gate/reward learner tests.
  "$BUILD/contextlab_anchor_tests"
  PROFILE=anchors; if [[ "$CMD" == anchors-smoke ]]; then PROFILE=anchors-smoke; fi
  exec "$BIN" anchors --config "configs/$PROFILE.json" --out "results/cuda-$PROFILE" "$@" ;;
 anchors-ui) exec "$BIN" anchors-serve --config configs/anchors.json --out results/cuda-anchors "$@" ;;
 night|quick|smoke|qwen-night)
  "$BUILD/contextlab_tests"
  exec "$BIN" run --config "configs/$CMD.json" --out "results/cuda-$CMD" "$@" ;;
 integrate|preflight)
  "$BUILD/contextlab_tests"
  exec "$BIN" integrate --config configs/night.json --out results/cuda-preflight --all-models "$@" ;;
 ui) exec "$BIN" serve --config configs/night.json --out results/cuda-night "$@" ;;
 *) exec "$BIN" "$CMD" "$@" ;;
esac
