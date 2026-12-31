#!/usr/bin/env bash
# Start a throwaway test server on port 18080 with the base placement plus extra flags,
# wait for it, report VRAM, then run bench.sh against it.
#
#   bench/try.sh "cache512"     --threads 4 --moe-cache-mib 512
#   bench/try.sh "cache300+mtp" --threads 4 --moe-cache-mib 300 --spec-type draft-mtp --spec-draft-n-max 2
#
# Stop the main server first so they do not share the GPU. Clean up with: docker rm -f qwen4-test
set -u
LABEL="$1"; shift
MODELS_DIR="${MODELS_DIR:-$PWD/models}"
IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda12-b13849
LOAD="${LOADMODE:---load-mode mmap --lazy-mode on}"

docker rm -f qwen4-test >/dev/null 2>&1
# shellcheck disable=SC2086
docker run -d --name qwen4-test --gpus all --user "$(id -u):$(id -g)" -p 127.0.0.1:18080:8080 \
  -v "$MODELS_DIR:/models:ro" "$IMAGE" \
  --model /models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf --alias qwen4 \
  -ngl all --cpu-moe -ot per_layer_token_embd=CPU $LOAD \
  --ctx-size 32768 --parallel 1 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
  "$@" >/dev/null

for _ in $(seq 80); do
  curl -sf http://127.0.0.1:18080/health >/dev/null && break
  docker ps -q -f name='^qwen4-test$' | grep -q . || {
    echo "[$LABEL] DIED"; docker logs qwen4-test 2>&1 | grep -E " E |rror" | tail -5; exit 1; }
  sleep 5
done
echo "[$LABEL] VRAM after load: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
LLAMA_API_KEY=none "$(dirname "$0")/bench.sh" 18080
