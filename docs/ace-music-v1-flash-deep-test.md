# ACE Music v1 Flash — deep test (2026-12-13, free Colab T4)

Verdict: **GREEN** (with 1-line T4 patch). Full-song caption+lyrics
generation, 48kHz stereo WAV. Peak VRAM 13,387 MiB first run, ~12,500 MiB
steady; min RAM avail ~5.0GB.

**LICENCE: ACE community licence — commercial use allowed, but revenue
over US$500k requires notification / a separate licence. Code Apache 2.0.**
Read the upstream licence before commercial use.

## Route (proven)

```bash
git clone --depth 1 https://github.com/ACE-Music/ACE-Music-V1-Flash.git
uv sync --extra pytorch --extra vllm        # 170s, venv ~9GB
# selective HF download ACE-Music/ACE-Music-V1-Flash -> /content/models
#   lm-int8/* lm-int4/* dit/* decoder/* config.json   (~11GB, 157s)
# CRITICAL PATCH: acemusic/backend/pytorch/lm.py dtype="bfloat16" -> "float16"
python -m acemusic.generate --models /content/models --backend pytorch \
    --lm-backend vllm --bits 8 --caption "..." --lyrics "..." \
    --duration 240 --seed 42 --out outdir
```

Stock code does **not** run on T4: the LM backend hardcodes vLLM
`dtype="bfloat16"`, rejected on cc7.5 (`ValueError: Bfloat16 only
supported cc>=8.0`). The 1-line float16 patch is load-bearing;
`music/ace-music-flash/setup.py` applies it idempotently. DiT/decoder ran
unpatched.

One command via this repo:

```bash
python3 deploy_media.py generate --kind music --model ace-music-flash \
    --caption "Cantonese Cantopop ballad, female vocal, A major, 72 BPM" \
    --lyrics-file lyrics.txt --duration 240 --seed 42 --out ./outputs
```

## Speed

Not realtime on T4. LM 25–56 music tok/s (25 tok/s = realtime). Full
240s song: wall 666s incl. load, generation ~430s — RTF ~1.8
generation-only / ~2.8 wall. Per-invocation model load adds ~2.5–3 min
(no service reuse; first job +torch.compile/cudagraph ~10 min). 60s
songs: wall 216–226s. Vendor claims faster-than-realtime on RTX 5090/M5.

## Samples (structural scoring: duration/tempo/whisper lyric fidelity)

| Test | Result | Score |
|---|---|---|
| Live EN pop 30s (first run incl. compile, wall 818s) | whisper EN transcript near-exact | 9/10 |
| **Full song 岳飛可終身美麗 seed 42** (Cantonese Cantopop, A major, 72 BPM, 6/8, chord caption verse A–E/G#–F#m–C#m–D–A/C#–Bm7–E, chorus A–C#m–D–E) | 239.12s for 240 requested, wall 666s, tempo est. 143.6 = 2×71.8 double-time; whisper-small zh phonetic transcript follows full lyrics verse/chorus/outro | 9/10 |
| Full song seed 7 | 239.68s, wall 670s, tempo est. exactly 71.8 BPM; transcript follows full lyrics | 9/10 |
| EN indie folk 60s | transcript near-exact, all 8 lines | 9/10 |
| Instrumental piano/strings 60s | 59.72s, tempo 69.8 (target 70), no vocals | 9/10 |
| Mandarin ballad 60s | whisper zh transcript near-exact | 9/10 |
| Style pair rock vs jazz, same lyrics, 45s | rock tempo 69.8 (=140/2), jazz 89.1 (target 90), both lyric-intelligible, distinct RMS/silence profiles | 8/10 each |

## Caveats

- **Float WAV peaks exceed 1.0** (max 1.484) — normalize before
  int16/mp3 conversion or peaks clip. `gen.py` peak-normalizes to
  −0.3 dBFS; raw file path is kept in the gen status.
- Cantonese verification: whisper base `yue` hallucinates loops, small
  `yue`+VAD empty; whisper small `zh` gives a phonetic transcript clearly
  following the supplied lyrics. Lyric intelligibility to a Cantonese
  listener was not directly judged (no listening); scores are structural.
- Chord-progression adherence not verified — caption-specified only, no
  ABC score fed.
- Genre separation judged structurally (tempo/RMS/silence), not by ear.
