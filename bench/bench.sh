#!/usr/bin/env bash
# Two timed requests (300-token answer, thinking off) against a running server.
# Usage: bench/bench.sh [PORT]    (uses LLAMA_API_KEY if set)
# Run twice in a row: the first request after a start is slow while weights page in.
PORT="${1:-8080}"
for _ in 1 2; do
  curl -s "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Authorization: Bearer ${LLAMA_API_KEY:-none}" -H 'Content-Type: application/json' \
    -d '{"model":"qwen4","messages":[{"role":"user","content":"Explain how a hash map works and write a short Python example."}],
         "max_tokens":300,"reasoning_effort":"off","temperature":0.7,"top_p":0.8}' |
  python3 -c '
import json, sys
t = json.load(sys.stdin)["timings"]
print("prompt %d tok @ %.1f t/s | gen %d tok @ %.2f t/s | draft accepted: %s" % (
    t["prompt_n"], t["prompt_per_second"], t["predicted_n"], t["predicted_per_second"], t.get("draft_n_accepted", "-")))'
done
