#!/usr/bin/env bash
# Persist pipeline state between GitHub Actions runs in a GitHub Release
# ("state"): TLE history, fitted uncertainty model, ML model, run log.
# Release assets are free, versioned by overwrite, and don't bloat git.
#   scripts/state.sh pull  -> downloads assets into ./state
#   scripts/state.sh push  -> uploads ./state/* (overwriting)
set -euo pipefail
DIR=${STATE_DIR:-state}
TAG=${STATE_TAG:-state}
mkdir -p "$DIR"
case "${1:-}" in
  pull)
    gh release download "$TAG" -D "$DIR" --clobber 2>/dev/null && echo "state restored: $(ls "$DIR" | tr '\n' ' ')" \
      || echo "no saved state yet (first run)"
    ;;
  push)
    if ! gh release view "$TAG" >/dev/null 2>&1; then
      gh release create "$TAG" --title "Pipeline state" --prerelease \
        --notes "Internal state of the Kessler pipeline (TLE history, fitted models, run log). Updated by GitHub Actions."
    fi
    shopt -s nullglob
    files=("$DIR"/*)
    if [ ${#files[@]} -gt 0 ]; then gh release upload "$TAG" "${files[@]}" --clobber; fi
    ;;
  *) echo "usage: $0 pull|push" >&2; exit 2 ;;
esac
