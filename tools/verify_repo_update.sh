#!/usr/bin/env bash
# Verify this delivery snapshot. No model execution or network access.
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
case "${1:-}" in
  '') WITH_OBSERVED=0 ;;
  --with-observed) WITH_OBSERVED=1 ;;
  -h|--help)
    printf '%s\n' 'Usage: ./tools/verify_repo_update.sh [--with-observed]' \
      'Checks the delivered files against SHA-256. Optional C++ CSV audit needs g++ only.'
    exit 0 ;;
  *) printf '%s\n' 'Unknown option; use --help.' >&2; exit 2 ;;
esac
if (($# > 1)); then printf '%s\n' 'Too many arguments.' >&2; exit 2; fi
command -v sha256sum >/dev/null || { echo 'sha256sum is required (coreutils).' >&2; exit 1; }
sha256sum --strict --check REPO_UPDATE_SHA256SUMS.txt
bash -n run.sh contextlab_cpp/run.sh tools/verify_repo_update.sh tools/check_observed_longmem.sh
printf '%s\n' 'Repository-update hashes and shell syntax: PASS.'
if ((WITH_OBSERVED)); then bash "$ROOT/tools/check_observed_longmem.sh"; fi
