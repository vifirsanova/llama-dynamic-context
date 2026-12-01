#!/usr/bin/env bash
# Repository entry point. Native scientific runner remains unchanged below.
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
  verify-repo-update)
    shift
    exec bash "$ROOT/tools/verify_repo_update.sh" "$@"
    ;;
  check-observed)
    shift
    exec bash "$ROOT/tools/check_observed_longmem.sh" "$@"
    ;;
  -h|--help|help)
    printf '%s\n' 'Repository-only checks (no model or GPU):' \
      '  ./run.sh verify-repo-update [--with-observed]' \
      '  ./run.sh check-observed' ''
    exec bash "$ROOT/contextlab_cpp/run.sh" help
    ;;
  *)
    # No arguments means the native launcher selects longmem, not legacy night.
    exec bash "$ROOT/contextlab_cpp/run.sh" "$@"
    ;;
esac
