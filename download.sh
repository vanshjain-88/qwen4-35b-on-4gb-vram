#!/usr/bin/env bash
# Download Unsloth's Qwen4-35B-A3B UD-IQ2_XXS (2 files, about 24 GB) and verify SHA-256.
# aria2 runs in a throwaway Alpine container, so nothing is installed on the host.
# Resumable: run it again after an interruption.
set -euo pipefail

MODELS_DIR="${MODELS_DIR:-$PWD/models}"
QUANT=UD-IQ2_XXS
DIR="$MODELS_DIR/$QUANT"
BASE="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/$QUANT"
mkdir -p "$DIR"

docker run --rm -v "$DIR:/d" -e BASE="$BASE" -e Q="$QUANT" -e OWNER="$(id -u):$(id -g)" alpine:3.21 sh -c '
  apk add -q aria2 || exit 1
  for i in 1 2; do
    f="Qwen4-35B-A3B-$Q-0000$i-of-00002.gguf"
    printf "%s\n out=%s\n" "$BASE/$f" "$f"
  done > /tmp/list
  aria2c -i /tmp/list -d /d -c -j 2 -x 16 -s 16 -k 16M --file-allocation=none \
    --max-tries=0 --retry-wait=5 --summary-interval=60 --console-log-level=warn
  rc=$?; chown "$OWNER" /d/*; exit $rc'

# Checksums as published by Hugging Face (LFS object ids).
cd "$DIR"
sha256sum -c - <<'EOF'
ec9685f94d5e0340e5a13c1064d6aaaf0b595fc7720ac4c2bc808fc5a5d5fa80  Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf
EOF
echo "Model ready in $DIR"
