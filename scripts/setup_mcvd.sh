#!/usr/bin/env bash
# Clone voletiv/mcvd-pytorch into src/ and apply the patches this project needs.
# Idempotent: re-running on an existing clone only re-applies missing patches.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MCVD_DIR="$ROOT/src/mcvd-pytorch"
# SSH by default, so the clone goes through your GitHub SSH key rather than
# prompting for credentials. Override for HTTPS, e.g.:
#   MCVD_URL=https://github.com/voletiv/mcvd-pytorch.git ./scripts/setup_mcvd.sh
MCVD_URL="${MCVD_URL:-git@github.com:voletiv/mcvd-pytorch.git}"
MCVD_REF="451da2eb635bad50da6a7c03b443a34c6eb08b3a"   # the commit the patches are written against

if [ ! -d "$MCVD_DIR/.git" ]; then
  echo "Cloning $MCVD_URL -> $MCVD_DIR"
  git clone "$MCVD_URL" "$MCVD_DIR"
fi

cd "$MCVD_DIR"
if [ "$(git rev-parse HEAD)" != "$MCVD_REF" ]; then
  echo "Checking out $MCVD_REF"
  git fetch --quiet origin "$MCVD_REF" 2>/dev/null || git fetch --quiet origin
  git checkout --quiet "$MCVD_REF"
fi

for patch in "$ROOT"/patches/*.patch; do
  [ -e "$patch" ] || continue   # no patches yet: glob stayed literal
  name="$(basename "$patch")"
  if git apply --reverse --check "$patch" >/dev/null 2>&1; then
    echo "already applied: $name"
  elif git apply --check "$patch" >/dev/null 2>&1; then
    git apply "$patch"
    echo "applied: $name"
  else
    echo "FAILED to apply (and not already applied): $name" >&2
    exit 1
  fi
done

echo
echo "MCVD ready at $MCVD_DIR"
echo "Everything CineMRI-specific stays outside it: see configs/, src/cine_diffusion/, train_cinemri.py"
