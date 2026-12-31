#!/usr/bin/env bash
# Start the llama.cpp server with the configuration from the README.
# Needs: NVIDIA driver, Docker, NVIDIA Container Toolkit, the model from ./download.sh,
# and LLAMA_API_KEY set in the environment.
set -euo pipefail

MODELS_DIR="${MODELS_DIR:-$PWD/models}"
PORT="${PORT:-8080}"
BIND="${BIND:-127.0.0.1}"          # set BIND=0.0.0.0 to reach it from other machines
IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda12-b13849
: "${LLAMA_API_KEY:?set LLAMA_API_KEY first, e.g. export LLAMA_API_KEY=\$(openssl rand -hex 24)}"

# Re-running: refuse if it is already up, otherwise replace the old stopped container.
if [ -n "$(docker ps -q -f name='^qwen4$')" ]; then
  echo "qwen4 is already running. Stop it with: docker rm -f qwen4"; exit 1
fi
docker rm qwen4 >/dev/null 2>&1 || true

docker run -d --name qwen4 --restart unless-stopped \
  --gpus all --user "$(id -u):$(id -g)" \
  --memory 14g --cpus 8 \
  -p "$BIND:$PORT:8080" \
  -e LLAMA_API_KEY \
  -v "$MODELS_DIR:/models:ro" \
  "$IMAGE" \
  --model /models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf --alias qwen4 \
  -ngl all --cpu-moe --moe-cache-mib 512 --threads 4 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --ctx-size 32768 --parallel 1 \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
  --reasoning-effort low --reasoning-budget 1500 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.01 --presence-penalty 1.5

echo "Loading (about 2 minutes). Waiting for http://$BIND:$PORT/health ..."
for _ in $(seq 120); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { echo "Ready."; exit 0; }
  docker ps -q -f name='^qwen4$' | grep -q . || { echo "Container exited:"; docker logs --tail 30 qwen4; exit 1; }
  sleep 5
done
echo "Not ready after 10 minutes; see: docker logs qwen4"; exit 1
