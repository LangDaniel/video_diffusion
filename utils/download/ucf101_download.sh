#!/usr/bin/env bash
# Download UCF101 (videos + recognition-task splits).
#
# Adapted from src/mcvd-pytorch/datasets/ucf101_download.sh, which fails on
# www.crcv.ucf.edu: the server sends only its leaf certificate and omits the
# "InCommon RSA OV SSL CA 3" intermediate, so wget reports
#
#   ERROR: cannot verify www.crcv.ucf.edu's certificate ...
#     Unable to locally verify the issuer's authority.
#
# The certificate itself is fine - the chain is just incomplete. This script
# fetches the missing intermediate from the URL in the leaf's Authority
# Information Access extension and hands wget a bundle of it plus the system
# CAs, so TLS still verifies properly against the real root. Use --insecure to
# skip verification instead (wget --no-check-certificate), which downloads
# 6.5 GB over a connection nothing authenticates.
#
# Usage:
#   ./ucf101_download.sh TARGET_DIR [--insecure] [--dry-run]

set -euo pipefail

BASE_URL="https://www.crcv.ucf.edu/data/UCF101"
# From the leaf certificate's "CA Issuers" URI. Plain http is fine: the
# certificate is trusted because it chains to a root already in the system
# store, not because of how it was transported.
INTERMEDIATE_URL="http://crt.sectigo.com/InCommonRSAOVSSLCA3.crt"

TARGET_DIR=""
INSECURE=false
DRY_RUN=false

for arg in "$@"; do
  case "$arg" in
    --insecure) INSECURE=true ;;
    --dry-run)  DRY_RUN=true ;;
    -h|--help)  sed -n '2,20p' "$0"; exit 0 ;;
    -*)         echo "unknown option: $arg" >&2; exit 2 ;;
    *)          TARGET_DIR="$arg" ;;
  esac
done

if [ -z "$TARGET_DIR" ]; then
  echo "Must specify target directory" >&2
  exit 2
fi

# The originals ran unrar/unzip after a 6.5 GB download; check up front instead.
for tool in wget unrar unzip; do
  command -v "$tool" >/dev/null || { echo "missing required tool: $tool" >&2; exit 1; }
done

WGET_TLS_OPTS=()
CA_BUNDLE=""
# `return 0` matters: bash takes the EXIT trap's last status as the script's,
# so a false test here would make a successful run exit non-zero.
cleanup() {
  [ -n "$CA_BUNDLE" ] && rm -rf "$(dirname "$CA_BUNDLE")"
  return 0
}
trap cleanup EXIT

if [ "$INSECURE" = true ]; then
  echo "WARNING: --insecure, the server certificate will not be verified"
  WGET_TLS_OPTS=(--no-check-certificate)
else
  command -v openssl >/dev/null || {
    echo "missing openssl (needed to build the certificate chain); "\
         "install it or re-run with --insecure" >&2; exit 1; }

  TMP_DIR="$(mktemp -d)"
  CA_BUNDLE="$TMP_DIR/ca-bundle.pem"
  SYSTEM_CAS=""
  for candidate in /etc/ssl/certs/ca-certificates.crt \
                   /etc/pki/tls/certs/ca-bundle.crt \
                   /etc/ssl/ca-bundle.pem; do
    [ -f "$candidate" ] && { SYSTEM_CAS="$candidate"; break; }
  done
  [ -n "$SYSTEM_CAS" ] || {
    echo "no system CA bundle found; re-run with --insecure" >&2; exit 1; }

  echo "fetching missing intermediate certificate ..."
  wget -q -O "$TMP_DIR/intermediate.crt" "$INTERMEDIATE_URL"
  # Served as DER; wget/openssl want PEM.
  openssl x509 -inform DER -in "$TMP_DIR/intermediate.crt" \
               -out "$TMP_DIR/intermediate.pem"
  cat "$SYSTEM_CAS" "$TMP_DIR/intermediate.pem" > "$CA_BUNDLE"
  WGET_TLS_OPTS=(--ca-certificate="$CA_BUNDLE")
fi

if [ "$DRY_RUN" = true ]; then
  echo "dry run: checking both URLs resolve and verify"
  wget --spider "${WGET_TLS_OPTS[@]}" "$BASE_URL/UCF101.rar"
  wget --spider "${WGET_TLS_OPTS[@]}" "$BASE_URL/UCF101TrainTestSplits-RecognitionTask.zip"
  echo "OK"
  exit 0
fi

mkdir -p "$TARGET_DIR"

# -c resumes a partial file: 6.5 GB is a long way to fall back down.
echo "downloading UCF101.rar (6.5 GB) ..."
wget -c -P "$TARGET_DIR" "${WGET_TLS_OPTS[@]}" "$BASE_URL/UCF101.rar"
unrar x -o+ "$TARGET_DIR/UCF101.rar" "$TARGET_DIR"

echo "downloading recognition-task splits ..."
wget -c -P "$TARGET_DIR" "${WGET_TLS_OPTS[@]}" \
  "$BASE_URL/UCF101TrainTestSplits-RecognitionTask.zip"
unzip -o "$TARGET_DIR/UCF101TrainTestSplits-RecognitionTask.zip" -d "$TARGET_DIR"

echo "done: $TARGET_DIR"
