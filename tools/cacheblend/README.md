# llama-cacheblend

Experiment tool: CacheBlend-style reuse of per-document KV cache.

For each request the tool:

1. Runs the full prompt (baseline), generates a greedy answer, keeps its token distributions.
2. Builds the blended cache: prefix once, each document alone after the prefix, then shifts the document KV with RoPE (`llama_memory_seq_add`) to its place and copies it into sequence 0.
3. Runs variants on the blended cache: `none` (no recompute), `cb5` / `cb15` / `cb30` (recompute top tokens by K/V deviation at layer 1), `cb15L6` (deviation at layer 6), `head15` (first 15% of each document), `rand15` (random 15%).
4. For each variant writes time to first token, KL to the full prompt and top-1 agreement on the baseline answer (teacher forcing), and the generated text for variants named in the 4th argument.

Recompute writes tokens in the middle of a filled sequence. This needs the patch in `src/llama-batch.cpp` and env `LLAMA_ALLOW_POS_GAPS=1`.

```sh
python3 tools/cacheblend/prep.py pass_main.jsonl q/
LLAMA_ALLOW_POS_GAPS=1 ./build/bin/llama-cacheblend gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf q/Q04.txt out.jsonl none,cb15 768
```

Env: `CB_THREADS` (default 4), `CB_ONLY=",none,cb15,"` to run a subset, `CB_NOSHIFT=1` to compute documents at their final positions (no RoPE shift).

Result on Gemma 4 E4B, 25 RAG requests with 2-13 documents (~4000 tokens), 4 cores Sapphire Rapids: time to first token 32.5 s full, 1.75 s `none`, 6.9 s `cb15`. Blind grading: 16/25, 16/25, 18/25 correct. KL 0.139 (`none`), 0.094 (`cb15`).
