#!/usr/bin/env bash
# Send a ~10.5K-token prompt and record peak VRAM while the server processes it.
# Use this to size --moe-cache-mib: leave 300-500 MB spare at the peak.
# Usage: bench/peak_vram.sh [PORT]    (uses LLAMA_API_KEY if set)
PORT="${1:-8080}"
TMP="$(mktemp -d)"; trap 'kill "$W" 2>/dev/null; rm -rf "$TMP"' EXIT

python3 -c '
import json, sys
txt = " ".join(f"Record {i}: sensor {i % 17} read {i * 7 % 101} units at step {i}." for i in range(500))
json.dump({"model": "qwen4", "max_tokens": 150, "reasoning_effort": "off",
           "messages": [{"role": "user", "content": txt + " Which sensor id appears most often? Answer in one sentence."}]},
          open(sys.argv[1], "w"))' "$TMP/long.json"

(while sleep 0.5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done > "$TMP/vram") & W=$!
curl -s -m 1200 "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H "Authorization: Bearer ${LLAMA_API_KEY:-none}" -H 'Content-Type: application/json' -d @"$TMP/long.json" |
python3 -c '
import json, sys
t = json.load(sys.stdin)["timings"]
print("prompt %d tok @ %.1f t/s | gen %.2f t/s" % (t["prompt_n"], t["prompt_per_second"], t["predicted_per_second"]))'
echo "peak VRAM: $(sort -n "$TMP/vram" | tail -1) MiB of $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)"
