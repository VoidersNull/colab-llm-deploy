# Ideogram 4.6 Dev Q4_K_M — Colab T4 live + deep test (2026-12-12)

Verdict: **GREEN**. Recipe: `image/ideogram46/` (`setup.py` + `gen.py`),
wired into deploy_media.py as `--model ideogram46` (t2i; edit via
manual gen_config `edit_image`).

Route: ComfyUI master `be34b49` (post-v0.47, `ideogram4` CLIPLoader
type) + molbal/ComfyUI-GGUF fork, `--lowvram`. Transformer
`molbal/Ideogram-4.6-gguf` `ideogram_4.6_dev-Q4_K_M.gguf` 6.41GiB
(ungated); encoder `qwen3vl_8b_int8_convrot.safetensors` 8.71GiB from
ungated mirror `pxyllvr/qwen3vl_8b_int8_convrot` (size-identical to
the gated upstream file); VAE `flux2-vae.safetensors` from
`prithivMLmods/Ideogram-4.6-dev-GGUF`. Upstream repos gated;
magic-prompt LoRA gated — hand-written JSON structured captions used
(plain-text prompts untested). 9.3B DiT, 1024×1024, 12 steps, no CFG
(BasicGuider), euler, Ideogram4Scheduler mu1.25/std2.25/alpha0.25,
EmptyFlux2LatentImage. Edit via core ReferenceMultiLatent.

**410s/image steady (~33s/step), 450s first incl. load, edit 440s.
Peak VRAM 14,695 MiB, peak RAM 11.25GB** (near the 12GB cgroup —
encoder staging is the risk). Licence: non-commercial / commercial
only under US$1M revenue.

## Samples (eyeballed)

| # | Sample | Score | Notes |
|---|---|---|---|
| 1 | Photoreal portrait | 9/10 | Elderly HK woman, silver bun, green cardigan, tram, golden hour. Black-bar artifact bottom-left; tram signage pseudo-text. FLUX 3 also 9. |
| 2 | Typography poster | 10/10 | "MUSE SPARK / MODEL TEST DAY / 12 DECEMBER 2026" all exact, orange circle. Tie FLUX 3. |
| 3 | Counting composition | 8/10 | **6 apples (asked 5)**; 3 mugs, 1 notebook, 2 pencils exact. FLUX 3 was 10/10. |
| 4 | HK Chinese neon | 4/10 | Scene superb, **Chinese text total failure** — hex gibberish "83699105ef3"/"51cd6ab8836" instead of 茶餐廳/凍檸茶. FLUX 3 rendered both exactly (9/10). |
| 5 | Edit winter night | 9/10 | ReferenceMultiLatent edit of sample 1: snow, blue night, warm windows, identity/pose preserved. Tie FLUX 3 strong-wording edit. |
| 6 | JSON layout poster | 10/10 | 2×2 grid per JSON bboxes; SUMMIT 2026 / 12 DEC - HONG KONG / TALKS - DEMOS - LABS exact; QR-like panel. Unique strength. |

## Vs FLUX 3 Klein baseline (2026-12-08)

Slower (410 vs 235–245s/img), heavier (14,695 vs 11,809 MiB VRAM,
RAM 11.25GB near cgroup), counting and CJK text worse,
typography/edit/portrait tied, JSON layout control better. Pick
Ideogram for layout-constrained Latin typography/posters; pick
FLUX 3 Klein for CJK text, counting, speed, and VRAM headroom.
