# RaDaR-32B test harnesses

Live-test harnesses for the `radar-32b-q3` recipe (RaDaR-32B Q3_K_S
GGUF, ctx 8192, q8_0 KV, llama.cpp b12669 on free Colab T4). Results
and interpretation: [docs/radar-32b-deep-test.md](../../docs/radar-32b-deep-test.md).
Recommended per-request config (top-5 prompt + anti-loop sampling):
`recommended_request` in the recipe in [models.json](../../models.json).

Deploy first:

```bash
python3 deploy.py deploy --model radar-32b-q3 --gpu T4 --session radar-32b
```

All harnesses run **on the Colab VM** against the local llama-server
(`http://127.0.0.1:11434/v1`), upload them to `/content/` and run
detached; each appends one JSON line per generation to its results
file immediately, so partial results survive session reclamation.
Cases are synthetic vignettes only. Each generation takes ~5–16 min
at ~5.8 tok/s.

| File | Battery | What it does |
|---|---|---|
| `test_radar.py` | #1 | Smoke (2+2) + Wilson/Fabry/AIP classic vignettes, top-10 prompt, one streaming probe |
| `deep_battery.py` | #2 (part 1) | Negative controls (CAP, IDA) + harder rare cases (VEXAS, anti-NMDA-R, POEMS, Chinese Erdheim-Chester, paediatric HLH, incomplete-data probe), Wilson temp-0 + concurrency probe, long/noisy history |
| `deep_battery2.py` | #2 (part 2) | Continuation of battery #2 after the session was reclaimed mid-run (remaining cases) |
| `battery3.py` | #3 | Loop-truncation fixes; job-queue driven (below), scores list emission/rank/loop 8-gram repeats |
| `manual_serve.py` | — | Manual serve bypassing the tunnel-egress preflight (trycloudflare 429): downloads the GGUF, starts llama-server with the recipe flags, retries the tunnel in a loop |

`battery3.py` reads `/content/battery3_queue.json`, a list of jobs
`{name, case_key, template: top10|top5, max_tokens, temp, extra:{}}`
where `extra` is merged into the request body (this is how the
anti-loop sampling combo is passed). Example — the recommended
config on the IDA negative control:

```json
[{"name": "ida_top5_antiloop", "case_key": "neg_ida", "template": "top5",
  "max_tokens": 6144, "temp": 0.6,
  "extra": {"repeat_penalty": 1.1, "repeat_last_n": 2048,
            "dry_multiplier": 0.8, "dry_base": 1.75,
            "dry_allowed_length": 2, "dry_penalty_last_n": 8192}}]
```

Result traces (JSONL) are deliberately not committed.
