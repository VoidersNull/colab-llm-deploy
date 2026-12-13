"""ACE Music v1 Flash generation on Colab T4 (VM-side).

Reads /content/gen_config.json:
  "caption": str (style/genre/BPM/key/chords; default EN pop),
  "lyrics": str (multi-line, section tags OK; omit/empty = instrumental),
  "duration": seconds (default 30; full song 240 proven),
  "seed": int (default 42), "bits": 8 (default, lm-int8) | 4,
  "out_name": str.
Writes /content/ace_gen_status.json (ready, audio, wall_s, peak_vram_mib).

Route (GREEN 2026-12-13): python -m acemusic.generate --backend pytorch
--lm-backend vllm --bits 8, with setup.py's float16 dtype patch (stock
bfloat16 is rejected on T4 cc7.5). Peak VRAM 13,387 MiB first run,
~12,500 steady. NOT realtime on T4: full-song RTF ~1.8 generation-only,
~2.8 wall (per-invocation load ~2.5-3 min; first job +compile ~10 min).
Outputs are 48kHz stereo float WAV with peaks >1.0 (max 1.484 measured)
— this script peak-normalizes to 0.99 before handing the file back, so
int16/mp3 conversion downstream does not clip.
LICENCE: ACE community licence (commercial allowed; >US$500k revenue
notify / separate licence), code Apache 2.0.
See docs/ace-music-v1-flash-deep-test.md.
"""
import json
import os
import subprocess
import sys
import threading
import time

STATUS = "/content/ace_gen_status.json"
CONFIG = "/content/gen_config.json"
REPO = "/content/ACE-Music-V1-Flash"

DEFAULT_CAPTION = ("English pop, female vocal, 120 BPM, bright piano, "
                   "drums, bass, uplifting chorus")
DEFAULT_LYRICS = ("[Verse]\nMorning light on the harbor wall\n"
                  "We were running before the call\n"
                  "[Chorus]\nWe are alive, we are alive tonight\n"
                  "Chasing the city light")


def st(stage, **kw):
    d = {"stage": stage, **kw}
    open(STATUS, "w").write(json.dumps(d))
    print(json.dumps(d), flush=True)


def sampler(stop, peak):
    while not stop.is_set():
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10).stdout.strip()
            peak[0] = max(peak[0], int(out.splitlines()[0]))
        except Exception:
            pass
        stop.wait(2)


try:
    cfg = json.load(open(CONFIG)) if os.path.exists(CONFIG) else {}
    caption = cfg.get("caption") or DEFAULT_CAPTION
    lyrics = cfg.get("lyrics", DEFAULT_LYRICS)
    duration = int(cfg.get("duration", 30))
    seed = int(cfg.get("seed", 42))
    bits = int(cfg.get("bits", 8))
    out_name = cfg.get("out_name", "ace_music_flash_out")
    outdir = f"/content/out/{out_name}"
    os.makedirs(outdir, exist_ok=True)

    cmd = [f"{REPO}/.venv/bin/python", "-m", "acemusic.generate",
           "--models", "/content/models", "--backend", "pytorch",
           "--lm-backend", "vllm", "--bits", str(bits),
           "--caption", caption, "--duration", str(duration),
           "--seed", str(seed), "--out", outdir]
    if lyrics:
        cmd += ["--lyrics", lyrics]

    st("generate", duration=duration, seed=seed, bits=bits,
       msg="RTF ~1.8 gen-only on T4; first job adds ~10min compile")
    stop = threading.Event()
    peak = [0]
    th = threading.Thread(target=sampler, args=(stop, peak), daemon=True)
    th.start()
    t0 = time.time()
    with open("/content/ace_gen.log", "w") as log:
        rc = subprocess.run(cmd, cwd=REPO, stdout=log,
                            stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0
    stop.set()
    th.join(timeout=5)
    if rc != 0:
        tail = open("/content/ace_gen.log").read()[-2000:]
        raise RuntimeError(f"acemusic.generate rc={rc}\n{tail}")

    wavs = []
    for root, _, files in os.walk(outdir):
        for f in files:
            if f.endswith((".wav", ".flac")):
                wavs.append(os.path.join(root, f))
    if not wavs:
        raise RuntimeError(f"no wav/flac under {outdir}")
    raw = max(wavs, key=os.path.getsize)

    # Peak-normalize: float peaks exceed 1.0 and clip on int16 conversion.
    final = f"/content/{out_name}.wav"
    det = subprocess.run(["ffmpeg", "-i", raw, "-af", "volumedetect",
                          "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    max_db = 0.0
    for line in det.splitlines():
        if "max_volume" in line:
            max_db = float(line.split(":")[1].strip().split()[0])
    gain = -0.3 - max_db  # peak-normalize to -0.3 dBFS, no loudness change
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", raw,
                    "-af", f"volume={gain}dB", final], check=True)

    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_format", final], capture_output=True, text=True)
    dur = None
    try:
        dur = float(json.loads(probe.stdout)["format"]["duration"])
    except Exception:
        pass
    st("done", ready=True, audio=final, raw_audio=raw,
       wall_s=round(wall, 1), duration_s=dur,
       peak_vram_mib=peak[0], seed=seed, bits=bits)
except Exception as e:
    import traceback
    st("fatal", ready=False, error=f"{type(e).__name__}: {e}",
       tail=traceback.format_exc()[-2000:])
    sys.exit(1)
