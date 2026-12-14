# aiXdecision-4B deep test — 2026-12-15, free Colab T4

Verdict: **GREEN with T4 caveats.** aiXcoder/aiXdecision-261115 (4B,
Qwen3.5-4B base, Apache-2.0), repo PyTorch backend
`POST /v1/decisions` (bidirectional prompt attention; health self-check
`causal_loop_max_diff 0.0`), no Docker. Recipe:
[decision/aixdecision-4b/](../decision/aixdecision-4b/).

## T4 route (all three fixes load-bearing, in setup.py)

1. `torch_backend` dtype BF16 → FP16 (T4 sm_75 has no BF16).
2. `transformers==5.8.1` + `tokenizers==0.22.2` pinned; Colab's
   5.24.1 is rejected by the repo's `torch_attention` version check.
3. `flash-linear-attention` uninstalled: fla GatedDeltaNet chunk
   kernel needs 96KB shared memory > T4's 64KB; transformers torch
   fallback used. Long context is fallback-bound (see below).

VRAM 9,081 MiB loaded, 13,551 MiB after long context. Torch
2.14.1+cu130. A100 BF16 + fla is the intended route.

## Live (login-fix example, 3 questions one request, 1.28s)

- predicate `verified_complete` p=0.0096 (correct: integration not run)
- choice `next_action` = run_integration, p=0.9974
- score `evidence` = 1.76 (weak–moderate)

## Main suite (90 hand-built labeled items, mean latency 0.248s)

| Category | n | Acc | Mean p(correct) | ECE10 |
|---|---|---|---|---|
| SWE predicate | 20 | 100% | 0.976 | 0.024 |
| SWE choice | 20 | 100% | 0.971 | 0.029 |
| SWE score | 20 | 65% exact | 0.546 | 0.197 |
| General predicate | 12 | 100% | 0.967 | 0.033 |
| General choice | 10 | 100% | 0.954 | 0.046 |
| General score | 8 | 37.5% exact | 0.405 | 0.313 |
| **Overall** | 90 | **86.7%** | 0.825 | 0.048 |

Predicate+choice **62/62**. All 12 errors are score-type, all within
1 level (within-1 = 92.9%); the model's scale sits ~0.5 level
conservative vs gold labels (e.g. "unit+integration+e2e pass, staging
soak, canary clean" gold=conclusive, model 3.33). Recalibrate score
levels per task before trusting exact levels.

## Robustness

- Paraphrase ×3 (5 items): 5/5 same side, prob spread ≤0.012.
- Choice order permutation ×4: identical choice, p 0.991–0.995 — no
  position bias observed.
- Distraction filler: p 0.0142 → 0.0118.
- Negation flip: 2/3 clean (p + p¬ ≈ 1.01–1.03); 1 failure
  ("password storage secure?" p=0.022, negated p=0.535, sum 0.56).
- Chinese evidence/questions: 6/6, well-separated probs.
- **Ambiguous/no-evidence: weak abstention** — content-free inputs
  give p=0.64–0.79 toward "healthy" (optimistic prior, mean
  |p−0.5|=0.226). Do not use as an abstaining gate without a
  threshold well above 0.5.

## Long context + batch

Needle (rollback fact in log filler): 1k tok 0.83s · 8k 7.1s · 16k
17.1s · 18.3k 19.9s, all p≈0.99. **~4k and ~32k geometries return
HTTP 503** (OOM in torch-fallback DeltaNet chunking at specific
lengths; 8k/16k/18k succeed) — geometry-specific, not a clean length
cap. Batch 20 questions over shared context: 4.47s (0.223s/question).

## vs vendor claims

Vendor SWE Decision Bench 92.50% / ECE 2.03% is their own bench. Our
clear-cut predicate+choice 62/62 with ECE ~2.4–2.9% is consistent
with strong calibrated decisions but far easier than their bench;
score exact-level accuracy and abstention are the weak spots.

ArXiv-lab fit: good frozen decision/calibration scorer for
agent-routing, verification-gate, and calibration papers;
predicate/choice probabilities usable as-is, score needs per-task
level recalibration.
