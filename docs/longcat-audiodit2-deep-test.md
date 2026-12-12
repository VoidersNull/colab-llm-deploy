# LongCat-AudioDiT2-NAR-3.5B — Colab T4 live + deep test (2026-12-12)

Verdict: **GREEN**. Checkpoint `dmdr` (2-step distilled), **MIT**
licence. Recipe: `audio/longcat-audiodit2/` (`setup.py` + `gen.py`),
wired into deploy_media.py as `--model longcat-audiodit2`.

Route: official GitHub package (`pip install --no-deps`) +
**transformers 4.57.3** + **BF16 weights** + `vae.to_half()`, seed 42,
24 kHz mono out. Load 208s first (incl. 15.3GB FP32-shard download),
66.5s cached; VRAM 7,408 MiB after load, **peak 7,608–8,214 MiB**;
load RSS 10.3GB (tight vs 12GB Colab RAM). Verification:
faster-whisper **base** CPU int8 transcripts (weak ASR — proper-noun
errors likely verifier-side; scores judge transcript-vs-input, not
listening).

## Load-bearing pins / pitfalls

- **transformers must be <5** (4.57.3 proven): Colab's system 5.24.1
  breaks the model — NaN in cross-attention under FP16, constant-RMS
  noise under BF16+autocast. setup.py pins it; do not relax.
- Official FP32 load OOMs a T4 (15.3GB weights) — BF16 + half VAE is
  the route.
- **No text normalization** (see sample 01/07): feed pre-normalized
  text, spell numbers out.

## Samples (dmdr unless noted)

| # | Sample | Dur | Gen | RTF | Score | Whisper-base transcript |
|---|---|---|---|---|---|---|
| 00 | Live EN TTS | 5.89 s | 3.07 s | 0.522 (warmup) | **10/10** | exact |
| 01 | EN normalization (date, HK$1,250.50, 3.5 kg, 12%, 9:45 a.m., Room 402, 11:05 p.m.) | 12.29 s | 1.03 s | 0.084 | **3/10** | numbers/symbols garbled throughout |
| 02 | ZH TTS 香港天氣 | 8.53 s | 0.71 s | 0.084 | **8/10** | year/晴朗/攝氏 misheard or misread |
| 03 | Voice clone EN (ref = own sample 00) | 6.40 s | 1.06 s | 0.165 | **10/10** | exact |
| 04 | Voice clone ZH (ref = own sample 02) | 5.80 s | 1.09 s | 0.188 | **10/10** | exact |
| 05 | Long EN paragraph | 24.49 s | 1.77 s | 0.072 | **9/10** | near-exact (proper nouns likely ASR-side) |
| 06 | ZH-EN code-switching (Cantonese-flavoured) | 8.36 s | 0.72 s | 0.086 | **8/10** | 三百五十萬/十五號 correct; 大約 dropped/garbled |
| 07 | EN normalization, **nft 16-step** spot-check | 12.29 s | 16.17 s | 1.32 | **3/10** | same garbling — checkpoint-independent |

## Findings

- **Speed is the story**: warm RTF 0.07–0.19 on T4 vs LFM3-Audio-2B's
  ~0.9–1.1 — roughly 6–10× faster. NFT 16-step is RTF 1.32 with no
  quality gain on the failing sample; dmdr is the right default.
- Normalization 3/10 vs LFM3's 7/10 — LFM3 wins there; LongCat wins
  ZH plain text (8/10 vs 6/10), cloning (EN+ZH transcripts exact from
  self-generated references; speaker similarity not measured), speed,
  and licence (MIT vs LFM Open License <US$10M revenue cap).
- Costs: 2× LFM3's VRAM (7.6–8.2GB vs 3,990 MiB), 15.3GB download
  per checkpoint, 10.3GB load RSS.
