# Decision models

Structured decision scorers: evidence + question in, answer +
calibrated probabilities out. Not chat models — no
`deploy.py`/`deploy_media.py` wiring (the API is
`POST /v1/decisions`, not OpenAI chat); run the VM-side scripts
manually via `exec_detach` + status-file polling.

| Recipe | What it does | Result |
|---|---|---|
| [aixdecision-4b](aixdecision-4b/) | aiXcoder aiXdecision-261115 (4B, Qwen3.5-4B base, Apache-2.0): predicate/choice/score decisions over code/logs/test records via repo PyTorch backend | GREEN 2026-12-15 free T4: predicate+choice 62/62, score weak (65%/37.5% exact, 92.9% within-1), ECE ~2.4–4.6%, VRAM 9,081 MiB loaded. T4 fixes in setup.py: FP16 patch, transformers==5.8.1 pin, flash-linear-attention uninstalled (96KB shared-mem kernel > T4 64KB). See [../docs/aixdecision-4b-deep-test.md](../docs/aixdecision-4b-deep-test.md) |

## Run (on a Colab T4 session)

```bash
# upload decision/aixdecision-4b/{setup,serve,gen}.py, then detached:
python3 /content/setup.py   # clone + pins + weights + FP16 patch
python3 /content/serve.py   # backend on 127.0.0.1:8090, health-gated
python3 /content/gen.py     # example, or /content/gen_config.json
```

Status files: `/content/aixdecision_setup_status.json`,
`/content/aixdecision_serve_status.json`; result:
`/content/aixdecision_result.json`.
