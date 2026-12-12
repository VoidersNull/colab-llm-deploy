# ZAYA1.5-8B-Diffusion Q4_K_M — Colab T4 live + deep test (2026-12-12)

Verdict: **GREEN** (deploy + autoregressive quality/speed; **tool-call
parsing PARTIAL — 1/4**). Recipe `zaya15-8b-q4` in `models.json`.
Route: community GGUF `prithivMLmods/ZAYA1.5-8B-Diffusion-GGUF`
`Zyphra-ZAYA1.5-8B-Diffusion.Q4_K_M.gguf` (5.61GB) via stock llama.cpp
b12669 CUDA, `--jinja -ngl 99 -fa on -c 16384`, port 18080. The CCA
architecture loads fine in stock llama.cpp.

8.8B MoE / 1.3B active + 0.67B diffusion draft heads (9.5B
checkpoint), Apache 2.0. **Autoregressive only on T4**: the
self-speculative diffusion speedup needs Zyphra's vLLM images
(Blackwell/H200) and was not available/tested. Vendor SWE-bench
Verified 61.1% not attempted; coding below is a mini proxy.

Load 99.2s, VRAM 6,169 MiB after load, **peak 6,225/15,360 MiB**, RAM
peak 3.3GB. Decode **~73 tok/s sustained** (75.4 essay) — fastest in
the catalog at this size (1.3B active); prefill 2,543 tok/s @10.6k
prompt. First request warmup 97.6s.

## Scores

- Live: "What is 2+2?" → `4`.
- **Tools 1/4 parsed** (llama.cpp jinja parser vs the model's
  `<zyphra_tool_call>` format):
  - Single: parsed `get_weather(city="Tokyo")` ✓
  - Parallel: all 3 calls emitted with correct args but as raw text,
    closing tag corrupted (`</toolphphra_tool_call>`) ✗ parse
  - Forced get_weather on "Tell me a joke": called
    `search(query="joke")` instead ✗
  - Multi-turn loop turn 1: malformed
    `<tool_call>tool_function>get_weather...` unparsed, loop could
    not continue ✗
  **Do not use for agent tool loops until the parser/template is
  fixed.**
- Reasoning **7/8** (thinking on, 1536 budget): 2^10+3^5 `1267` ✓,
  bat-and-ball 5 cents ✓, prime 101 ✓, combinatorics 120 ✓,
  probability `\boxed{\frac{1}{6}}` ✓, logic ✓, sequence 42 ✓;
  machines ✗ (correct reasoning early, then looped past budget,
  empty content).
- Coding mini-proxy (executed): merge_intervals algorithm correct
  (strict test failed only on tuple-vs-list return type);
  second_largest debug fix PASS.
- Needle: `ORCHID-7429` @10,652-token prompt ✓.
- Chinese 3/3: `巴黎` · `快速的棕色狐狸跳过懒狗.` · `12`.
- Instruction 2/3: strict JSON ✓, exact-3-bullets ✓,
  system-French vs user-English → "The sky is blue." ✗.

## Pitfalls

- cudart tarball extracts into a subdir — `LD_LIBRARY_PATH` must point
  at the actual libcudart directory plus `/usr/lib64-nvidia`, else
  silent CPU fallback at 0 MiB VRAM (pitfall 16).
- Tool-format mismatch above is the headline caveat; everything else
  (reasoning, needle, Chinese, speed) is strong for 6.2GB VRAM.
