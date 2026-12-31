# Qwen4-35B-A3B on a 4 GB GPU

Running a 35-billion-parameter model on a gaming laptop from 2019 (GTX 1650 with 4 GB of VRAM, 16 GB of RAM),
served as an OpenAI-compatible API. This repo shows how the work was split between VRAM, RAM and SSD,
why, and every measurement behind those choices, including the ones that failed.

**Result:** 6-7 tokens/s generated, about 39 tokens/s prompt reading, 32K context, stable under long prompts.

| | |
|---|---|
| Model | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Unsloth quant [UD-IQ2_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (2.06 bits per weight) |
| Runtime | [llama.cpp](https://github.com/ggml-org/llama.cpp) server, Docker image `ghcr.io/ggml-org/llama.cpp:server-cuda12-b13849` |
| GPU | NVIDIA GeForce GTX 1650 Mobile, 4 GB, Turing (compute capability 7.5) |
| CPU | Intel Core i5-9300H, 4 cores / 8 threads |
| RAM | 16 GB DDR4 (about 15 GiB usable) |
| Disk | NVMe SSD (the model needs 24 GB) |
| OS | Ubuntu, NVIDIA driver 620.85, Docker with the NVIDIA Container Toolkit |

Measured in December 2026.

## Quick start

```bash
./download.sh                                   # 24 GB, checks SHA-256 at the end
export LLAMA_API_KEY="$(openssl rand -hex 24)"  # keep this; clients need it
./run.sh                                        # loads in about 2 minutes; stop with: docker rm -f qwen4
```

Then point any OpenAI client at it:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_API_KEY="$LLAMA_API_KEY"
python examples/client.py
```

The model name is `qwen4`. A chat page is also served at `http://127.0.0.1:8080`.
`docker-compose.yml` does the same as `run.sh` if you prefer Compose: `cp .env.example .env`, fill in the key, then `docker compose up -d`.

## Why this fits at all

The model card lists three parts, and they have very different access patterns:

| Part | Size at this quant | Touched per token | Where it lives |
|---|---|---|---|
| Attention, shared expert, router, embeddings, output head | about 2.4 GB | all of it | **GPU** |
| 256 routed experts × 40 layers (8 used per token) | about 9.5 GB | about 3% | **RAM** (plus a GPU cache of hot experts) |
| N-gram ("engram") table, 20B values | 11.5 GB | a few rows | **SSD**, read on demand |

- It is a mixture-of-experts model: 35B parameters in total, but only about 3B are used for each token.
- The 11.5 GB n-gram table is a lookup table, so only a handful of rows are read per token. With
  `--lazy-mode on` llama.cpp reads those rows from the memory-mapped file instead of loading the table.
  Disk reads during generation measured a few hundred KB/s.
- That leaves about 12 GB that must be in fast memory: 2.4 GB on the GPU and 9.5 GB in RAM.

## Where the time goes (first principles)

Per token, the routed experts read about 1B parameters: 8 experts × 40 layers × 3 × 2048 × 512.
At about 2 bits each, that is about 0.26 GB. Dual-channel DDR4 moves about 30 GB/s, which would allow
about 100 tokens/s if bandwidth were the limit. Measured speed is 4-8 tokens/s, so bandwidth is not the
bottleneck. Two other costs are:

1. **CPU decode work.** IQ2 formats are compact but expensive to unpack, and there are only 4 cores.
2. **GPU-CPU round trips.** Each layer's attention runs on the GPU and its experts on the CPU, so a token
   crosses between them about 40 times and each side waits for the other.

That explains every result below: putting experts in VRAM helps a lot (it skips both costs),
more CPU threads do not, and anything else that takes VRAM competes with the expert cache.

## Budgets

| Resource | Usable | Decides |
|---|---|---|
| RAM | about 12 GB free | **Quality.** It caps the quant: UD-IQ2_XXS keeps 9.5 GB of experts in RAM; the next 2-bit size up is borderline; 3-bit does not fit. |
| VRAM | about 3.7 GB (the desktop uses 250-400 MB) | **Speed.** Shared between the expert cache, speculative decoding (MTP) and the context. |
| SSD | plenty | Nearly free: holds the n-gram table. |

## Measurements

Generation speed on a 300-token answer with thinking off, unless noted. All runs used
`-ngl all --cpu-moe`, the n-gram table on the SSD, 32K context and a q8_0 KV cache.

| Change | Tokens/s | Peak VRAM | Outcome |
|---|---|---|---|
| Experts in RAM, 4 threads | 4.4 | 2.8 GB | works |
| 8 threads | 3.9 | 2.8 GB | slower: hyper-threads share each core |
| + 800 MiB GPU expert cache | 8.1 | 3.6 GB | fastest, but **crashed with CUDA out of memory** on real requests |
| + 800 MiB cache + MTP speculative decoding | | | out of memory at load |
| + 600 MiB cache + MTP | | | out of memory during generation |
| + 300 MiB cache + MTP (depth 2) | 6.6 | 3.3 GB | works, but slower than the cache alone |
| + 800 MiB cache, `--load-mode none` | | | requests failed; copies the model into RAM, leaving 3.7 GB free |
| **+ 512 MiB GPU expert cache (final)** | **6.1-7.2** | **3.7 GB** | **stable** |

Final configuration, other measurements:

- Prompt reading: 38.7 tokens/s on a 10,460-token prompt (about 4.5 minutes). Short prompts read at
  about 7-8 tokens/s, which does not matter at that length.
- The first request after a start is slow (a 52-token prompt took about 3 minutes) while the
  memory-mapped weights are paged in from the SSD.
- Peak VRAM, 10.5K-token prompt: 3,697 of 4,096 MiB, desktop included. No restarts.

Rough time to the first word of an answer for a 5,000-token prompt: about 2 minutes with thinking
off, 2.5-3 minutes at "low", 4-7 minutes at "high". Thinking times are estimates.

## The command

```bash
llama-server \
  --model Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf --alias qwen4 \
  -ngl all --cpu-moe --moe-cache-mib 512 --threads 4 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --ctx-size 32768 --parallel 1 \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
  --reasoning-effort low --reasoning-budget 1500 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.01 --presence-penalty 1.5
```

| Flag | Why |
|---|---|
| `-ngl all --cpu-moe` | Everything on the GPU except the routed experts, which go to RAM. |
| `--moe-cache-mib 512` | GPU cache for frequently used experts. The biggest speed lever; 800 ran out of VRAM. |
| `--threads 4` | One per physical core. 8 was slower. |
| `--load-mode mmap --lazy-mode on` | Weights stay memory-mapped; the n-gram table is read row by row from the SSD. |
| `-ot per_layer_token_embd=CPU` | Keeps the n-gram table off the GPU. |
| `--ctx-size 32768`, q8_0 KV cache | Qwen4's hybrid attention keeps the KV cache small, so 32K is cheap. |
| `--parallel 1` | One request at a time; others queue. Saves VRAM. |
| `--reasoning-effort low` | Thinking stays on, but short by default. Clients can send `off`, `high` or `xhigh`. |
| `--reasoning-budget 1500` | Hard cap of about 4 minutes of thinking, so a loop cannot run for an hour. |
| Sampling | Unsloth's thinking-mode defaults for the smallest quants, which reduce looping. |

## Adapting it to your hardware

The method carries over; the numbers do not. Measure, then size.

1. **Threads:** set `--threads` to your number of physical cores (`lscpu`, "Core(s) per socket").
2. **Expert cache:** start with `--moe-cache-mib 0`, run `bench/peak_vram.sh`, then set
   cache = total VRAM − measured peak − 400 MB. Confirm with `bench/peak_vram.sh` again before relying on it.
3. **More VRAM (8 GB and up):** the cache grows and speed with it. Once the cache is no longer the
   bottleneck, MTP (`--spec-type draft-mtp --spec-draft-n-max 2`) may start to pay off. Measure both.
4. **More RAM:** a bigger quant is the main quality gain. Unsloth lists the weights each quant needs
   with the n-gram table left on disk: UD-IQ2_XXS 11.9 GB, UD-IQ2_XS 13.0, UD-IQ2_S 14.0, UD-IQ2_M 15.1,
   UD-Q2_K_XL 16.2, UD-IQ3_XXS 17.2 GB. About 2.4 GB of that goes to the GPU; the rest must fit in free
   RAM with about 2 GB to spare. To switch, change `QUANT` and the checksums in `download.sh` and the
   model path in `run.sh`.
5. **Less RAM (12 GB):** Unsloth suggests UD-IQ1_M (10.8 GB). Expect a further drop in accuracy.

## Gotchas

- **Any `-ot` flag turns off llama.cpp's automatic fitting** (`tensor_buft_overrides already set by user,
  abort`). It then tries to put the whole 11.5 GB on the GPU and fails. Set placement explicitly with
  `-ngl all --cpu-moe`. `--moe-cache-fit` also found no room once auto-fit was off.
- **The expert cache needs headroom.** llama.cpp grows its GPU memory pool while a request runs, so a
  cache that fits at load time can still crash on the first long request. Measure peak VRAM under your
  largest prompt (see `bench/peak_vram.sh`) and leave 300-500 MB spare.
- **MTP speculative decoding did not pay off here.** Its 0.5 GB head and working memory come out of
  the expert cache, which is worth more on this GPU. On a GPU that holds the whole model it is reported
  to give 1.3-1.5×.
- **Driver/library version mismatch.** If `nvidia-smi` prints this after an apt upgrade, the kernel
  module is older than the new user-space libraries. Reboot.
- **htop shows about 50% CPU.** Expected: 4 threads on 8 logical CPUs. The model also shows up as page
  cache, not "used" memory, because it is memory-mapped.

## Quality

- **2 bits per weight costs accuracy.** On a set of exact-answer tests (invoice arithmetic, a Python
  mutable-default trace, a logic puzzle, a holiday-adjusted deadline, an exact word count) it scored
  about 5.5/10 in one run: good at reading rules and ignoring injected instructions, weaker at exact
  arithmetic, constraint puzzles and counting.
- **The thinking cap is a trade-off.** On a hard maths question at "xhigh", the capped reasoning was cut
  short and the answer was confidently wrong. Raise or remove `--reasoning-budget` if you can wait.
- **`--presence-penalty 1.5` is a suspect for exactness errors.** It penalises any token that already
  appeared, which works against repeating digits and names. This is a hypothesis, not yet measured.

## Repo contents

| File | Purpose |
|---|---|
| `download.sh` | Downloads the quant with aria2 (16 connections per file) in Docker, then checks SHA-256 |
| `run.sh` | Starts the server with the configuration above |
| `docker-compose.yml` | Same, as a Compose service |
| `bench/bench.sh` | Two timed requests against a running server |
| `bench/try.sh` | Starts a test server with extra flags, then benchmarks it |
| `bench/peak_vram.sh` | Sends a 10K-token prompt and records peak VRAM |
| `examples/client.py` | OpenAI Python client example |

## Credits

- [Qwen](https://huggingface.co/Qwen) for the model (Apache-2.0).
- [Unsloth](https://unsloth.ai/docs/models/qwen4) for the quants and the n-gram/MTP notes.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) for the runtime.
