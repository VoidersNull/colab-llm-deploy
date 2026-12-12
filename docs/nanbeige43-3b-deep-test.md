# Nanbeige4.3-3B Q8_0 — Colab T4 live + deep test (2026-12-12)

Verdict: **GREEN**. Recipe `nanbeige43-3b-q8` in `models.json`.
Route: llama.cpp b12669 CUDA + cudart, official GGUF
`Nanbeige/Nanbeige4.3-3B-GGUF` `Nanbeige4.3-3B-Q8_0.gguf` (4.43GB,
ungated, Apache 2.0), `--jinja -ngl 99 -fa on -c 32768 -ctk q8_0
-ctv q8_0` (q8_0 KV via recipe `llama_args`), port 18080,
`LD_LIBRARY_PATH` incl. `/usr/lib64-nvidia` (pitfall 16).

Looped transformer: 3B non-embedding / 4.17B total, 22 layers looped
×2, distilled from Nanbeige4.3-33B. The looped design doubles KV cache
(176 KiB/token at f16 cache) — the q8_0 KV cache is load-bearing at
ctx 32768; do not raise ctx on T4 without it.

Setup 85.6s, load 60.1s, VRAM 7,045 MiB after load, **peak
7,053/15,360 MiB**, RAM avail 10.8GB. Decode **29.2 tok/s**
non-thinking / 29.1 thinking; prefill 303 tok/s short, 829 tok/s
@6.4k prompt, 488 tok/s @18.9k. First request warmup ~42s (graph
capture).

## Scores

Tools **5/6**, reasoning **8/8**, needle **2/2**, Chinese **3/3**,
instruction **3/3 corrected** (1/3 as-run — see caveat), code **2/2**
exec-verified, temp-0 consistent.

- Tools: single ✓, parallel-3 ✓, multi-turn ✓, error recovery ✓,
  loop termination ✓; **forced `tool_choice` ignored** ✗ (told a cat
  joke instead of calling get_weather — same failure as OCC-4B).
- Reasoning: arith1 `10063` ✓, 2^10+3^5 ✓, bat-and-ball 5 cents ✓,
  machines ✓, logic ✓, prime 101 ✓, combinatorics ✓, probability 3/8 ✓.
- Needle: `ORCHID-7429` @6,351 prompt tokens; `VELVET-3816` @18,936.
- Chinese: `巴黎`; `敏捷的棕色狐狸跳过懒狗。` (+ long unsolicited
  explanation); zh_math first answered 30, self-corrected to **20**.
- Code: correct order-preserving `dedupe_sorted`; fix
  `return total / len(xs)`, exec-verified avg([2,4,6])=4.0.

## Vs OCC-4B baseline (2026-12-08)

Tools 5/6 vs 4/6 (error recovery now passes; forced tool_choice still
ignored), reasoning 8/8 vs ~6/8, needle 2/2 at longer prompts,
Chinese 3/3 both. Costs: decode slower (29.2 vs 39.7 tok/s), VRAM
higher (7,053 vs 6,095 MiB).

## Caveats

- **Empty `<think></think>` prefix** emitted in content when thinking
  is off — strip it before strict JSON parsing (both instruction
  strict-parse fails were exactly this; payloads were correct).
  Thinking traces also arrive inline in content, not
  `reasoning_content`.
- Verbose: unsolicited explanations and factor tables.
- Live QA verbatim: `<think>\n\n</think>\n\n4`.
