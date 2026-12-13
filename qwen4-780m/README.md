# Qwen4-35B-A3B on a Radeon 780M (gfx1103)

Branch `qwen4-next`: upstream llama.cpp plus changes to run Qwen4-35B-A3B (`qwen4exp`) quickly on the
Radeon 780M integrated GPU (Ryzen 7 7840U / 8840U class), with ROCm or Vulkan. The model itself is not
patched: stock GGUF files, stock MTP head. Multi-turn coding sessions with Pi on the full 131K context work (see
"Using it from Pi").

Measured on a ThinkPad P16s Gen 2: Ryzen 7 PRO 7840U, Radeon 780M, 64 GB LPDDR5-6400 (GPU reads about
80 GB/s), Ubuntu 26.04, Linux 7.0, ROCm 10.1, Mesa RADV, power profile `balanced` (about 25-30 W).

## What this branch adds

| Commit | Change |
|---|---|
| `e5f4b54` | Upstream pull requests #33992 and #33993 and the MTP k-pool fix from #30860, picked before they were merged. #33992 lets the CUDA/HIP flash attention take K/V row lists (QSA) on RDNA. |
| `f8247b7` | After loading, drop the page cache of the model files (`posix_fadvise DONTNEED`). On an iGPU the cached files left no free memory, and the reclaim during the next GPU allocation reset the GPU under ROCm. `LLAMA_KEEP_PAGE_CACHE=1` keeps the cache. |
| `04da3ba` | Draft shortlist for the MTP head (port of AaronWangTT's QWen3.6-35B-A3B-Fast shortlist, MIT): `--spec-draft-shortlist FILE --spec-draft-shortlist-n N`. The head computes logits for N vocabulary rows instead of all 248,320. MTP writing 24-26 -> 32.3-32.5 t/s, same accepted drafts. ROCm with a Q8_0 head only; other cases fall back to the whole head. `scripts/spec-draft-shortlist.py` makes a list from your own text. |
| `6e7dd45` | `LLAMA_UBATCH_TIMING=1` logs the host time of each step of one-token ubatches (diagnostics). |
| `73e3ffa` | `ggml_lightning_indexer_rows`: the QSA lightning indexer scores the pooled keys in place in the cache, instead of gathering them to F32 for every token and layer. Depth 32K writing 19.9 -> 20.6 t/s. CPU and CUDA/HIP; Vulkan keeps the gather path. `LLAMA_INDEXER_ROWS_DISABLE=1` turns it off. |
| `09f1154` | `test-backend-ops` perf cases for the qwen4exp expert products. |
| `49b811a` | `QWEN4_MTP_CUM_PMIN` (port of Bogdan7c's patch, off by default): stop drafting once the product of the draft probabilities falls below it. It did not help here. |
| `92d8b8a` | Faster prompt reading on gfx1103: the upstream WMMA chunked delta-net path from 64 tokens (scan 134 -> 75 ms per 512-token batch), Q6_K always on MMQ, a tiled concat for the conv-state join (45 -> 32 ms). pp512 365 -> 412 t/s. Overrides: `GGML_CUDA_GDN_MMA_MIN_TOKENS`, `GGML_CUDA_Q6K_MMQ_MAX`, `GGML_CUDA_CONCAT_T_DISABLE=1`. |

`shortlist-qwen4-code-en.txt` in this folder is the draft shortlist used below, made from about 6 M tokens of C/C++,
Python, Rust and English Markdown.

## Build

ROCm (`build-hip`, the default):

```bash
cmake -B build-hip -DGGML_HIP=ON -DGPU_TARGETS=gfx1103 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
  -DCMAKE_PREFIX_PATH=/opt/rocm/core-10.1 -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.1/lib/llvm/bin/clang++
cmake --build build-hip -j --target llama-server llama-bench
```

Vulkan (`build-vk`):

```bash
cmake -B build-vk -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build-vk -j --target llama-server llama-bench
```

## Run

Model files (see Sources): `Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf`, `-00002-of-00002.gguf` (the second is the
11.5 GB PLE n-gram table) and the MTP head `mtp-Qwen4-35B-A3B-chaintuned-v5-Q8_0.gguf`.

```bash
export AMD_SERIALIZE_KERNEL=3   # ROCm only, see "ROCm GPU resets" below
M=~/models/qwen4
build-hip/bin/llama-server -m $M/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf --alias qwen4 \
  --host 127.0.0.1 --port 8080 -ngl 99 -c 131072 -np 1 -fa on -ctk q8_0 -ctv q8_0 -ub 512 -lm dio -lzm off \
  --jinja --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0 \
  -md $M/mtp-Qwen4-35B-A3B-chaintuned-v5-Q8_0.gguf --spec-type ngram-mod,draft-mtp --spec-draft-sampling probabilistic \
  -ngld 99 --spec-draft-n-max 3 --spec-draft-shortlist qwen4-780m/shortlist-qwen4-code-en.txt --spec-draft-shortlist-n 32768
```

For Vulkan use `build-vk/bin/llama-server` (the shortlist options are then ignored). `-lm dio -lzm off` reads the
n-gram table into RAM at load, so there are no page faults while kernels run. `--spec-draft-n-max 3` is the fastest
on the 780M. The server speaks the OpenAI and Anthropic APIs on `http://127.0.0.1:8080`.

## Using it from Pi

[Pi](https://pi.dev) works with this server as an OpenAI-compatible provider. `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "local-qwen4": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "compat": { "thinkingFormat": "qwen-chat-template", "maxTokensField": "max_tokens",
                  "supportsDeveloperRole": false, "supportsStore": false },
      "models": [{ "id": "qwen4", "name": "Qwen4-35B-A3B (local)", "reasoning": true,
                   "thinkingLevelMap": { "minimal": null, "low": null, "high": null },
                   "contextWindow": 131072, "maxTokens": 16384,
                   "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 } }]
    }
  }
}
```

Then `pi --provider local-qwen4 --model qwen4`.

**Long coding sessions work.** Multi-turn Pi coding sessions on the full 131,072-token context run well on the
780M (ROCm with `AMD_SERIALIZE_KERNEL=3`, or Vulkan), with tool calls, file reads and edits. What to expect:
- The server's prompt cache is reused across turns (Pi's footer shows the cache hit rate, usually above 99 %),
  so each turn reads only the new messages and tool results, at about 250 t/s.
- Writing with MTP is about 27-31 t/s at 20-25K tokens of context and slows gradually as the context grows.
- Reading a big file into the conversation costs its size: a 30K-token file is about two minutes.
- When the context fills, Pi's automatic compaction summarizes older turns, and the server then reads the whole
  (shorter) prompt once. To compact a little earlier, put this in `~/.pi/agent/settings.json`:
  `"compaction": { "enabled": true, "reserveTokens": 20000, "keepRecentTokens": 20000 }`.

## Speeds

UD-IQ3_S, Q8_0 K/V cache, flash attention on, 512-token batches. tok/s.

| Test | ROCm | Vulkan |
|---|---:|---:|
| Prompt, pp512 at depth 0 | **412** | 350 |
| Prompt, pp4096 | - | 376 |
| Prompt at depth 32K (pp512) | - | 213 |
| Prompt at depth 100K (pp512) | 217 (before `92d8b8a`) | 152 |
| Writing, no MTP, depth 0 | 21.1 | 20.9 |
| Writing, no MTP, depth 32K | 20.6 | 18.3 |
| Writing, no MTP, depth 100K | 16.7 (before `73e3ffa`) | 17.2 |
| Writing with MTP 3 + shortlist, short code prompt | **32.3-32.5** | not measured (no shortlist on Vulkan) |
| Server, 29K-token prompt, reading | 304 | - |
| Agent session (Pi), 20-25K context, reading / writing with MTP, with the ROCm workaround below | 244-252 / 27-31 | 204-235 / - |

Writing is limited by memory bandwidth: this file reads about 2.4 GB per token, a floor of about 29 ms (34 t/s)
at 80 GB/s. Prompt reading is limited by compute, so it depends on power: it drops when the laptop is warm or on
battery.

## ROCm GPU resets and the workarounds

On this laptop ROCm sometimes resets the GPU: the server dies with `ROCm error: unspecified launch failure` and
the kernel log shows `amdgpu: MES failed to respond to msg=REMOVE_QUEUE`, then a GPU reset. Vulkan never reset
in our tests.

1. **Memory reclaim while kernels run** (fixed). After loading, free memory was close to zero, and the next GPU
   allocation made the kernel reclaim and move pages, which pauses the GPU queues. Fixed by `f8247b7` (drop the
   file cache after load) together with `-lzm off`. A fill to 102,400 tokens in 1,024-token batches then ran
   without a reset; before, 4 of 4 runs reset.
2. **Multi-turn agent sessions** (worked around). At about 15K tokens, near the point where the server saves a
   context checkpoint, the GPU reset every time (3 of 3, one on a fresh boot), with no memory pressure. It also
   happened with MTP off, with the indexer-rows path off and with the `92d8b8a` changes off. Running GPU kernels
   one at a time fixes it:

   ```bash
   export AMD_SERIALIZE_KERNEL=3
   ```

   With it, all 11 recorded requests of the session replay without a reset,
   with and without MTP. It costs about 10-15 % prompt reading; writing speed is unchanged.
   `AMD_SERIALIZE_KERNEL=0` turns it off. This is a workaround, not a fix: the overlapping work that triggers
   the reset is not found yet.

After any GPU reset, reboot before using ROCm again: the GPU is less stable, and GPU timestamps (profiling,
`hipEventElapsedTime`) are wrong until a reboot.

**Which to use:** ROCm is faster for prompts (about 1.2x at short context, 1.4x at 100K) and has the MTP shortlist,
so it writes faster with MTP. Vulkan is the safe fallback.

## Still slower than it could be

Per 512-token prompt batch this branch takes about 1.25 s. The rdna-boosts fork takes 1.10 s: it has a faster
dense GEMM (about 70 ms), a bf16 chunked delta-net scan with a fused conv/norm (about 60 ms) and faster
hyper-connection mixing (about 30 ms).

## Sources

- Upstream: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), pull requests #33992, #33993, #30860.
- Model: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), folder `UD-IQ3_S`
  (original: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)).
- MTP head: [zjj1993/Qwen4-35B-A3B-MTP-ChainTuned](https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned), chain-tuned v5, Q8_0 GGUF.
- Draft shortlist idea and code: [AaronWangTT/llama.cpp](https://github.com/AaronWangTT/llama.cpp) (QWen3.6-35B-A3B-Fast, MIT).
- `QWEN4_MTP_CUM_PMIN`: [Bogdan7c/qwen4_35b_A3B_Radeon_780m_llama_fork](https://github.com/Bogdan7c/qwen4_35b_A3B_Radeon_780m_llama_fork).
- Prompt-speed comparison: [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts).
