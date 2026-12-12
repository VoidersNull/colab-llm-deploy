"""LongCat-AudioDiT2-NAR-3.5B generation on Colab T4 (VM-side).

Reads /content/gen_config.json:
  "text1": str (required TTS text -> <out_name>.wav),
  "text2": str (optional second utterance -> <out_name>_2.wav),
  "audio_path": "/content/input_audio.wav" (optional voice-clone reference;
      deploy_media.py uploads it via --audio-file),
  "caption": str (transcript of the clone reference; required with
      audio_path — deploy_media.py --caption),
  "checkpoint": "dmdr" (default, 2-step distilled, RTF 0.07-0.19) |
      "nft" (16-step, RTF ~1.3, no quality gain measured),
  "seed": int (default 42), "out_name": str.
Writes /content/longcat_gen_status.json (ready, wav1[, wav2]).

Route (GREEN 2026-12-12): BF16 weights + vae.to_half() — the official
FP32 load OOMs a T4 (15.3GB weights). transformers must be 4.57.3
(setup.py pins it; system 5.24.1 produces NaN/noise). NO text
normalization: dates/currency/percent/times are read as gibberish
(3/10) in both checkpoints — feed pre-normalized text (spell numbers
out). Plain EN/ZH text and EN/ZH cloning scored 8-10/10.
See docs/longcat-audiodit2-deep-test.md.
"""
import json
import os
import sys
import time

STATUS = "/content/longcat_gen_status.json"
CONFIG = "/content/gen_config.json"
SRC = "meituan-longcat/LongCat-AudioDiT2-NAR-3.5B"


def st(stage, **kw):
    d = {"stage": stage, **kw}
    open(STATUS, "w").write(json.dumps(d))
    print(json.dumps(d), flush=True)


try:
    cfg = json.load(open(CONFIG))
    if not cfg.get("text1"):
        raise RuntimeError("gen_config.json missing 'text1'")
    checkpoint = cfg.get("checkpoint", "dmdr")
    seed = int(cfg.get("seed", 42))
    out_name = cfg.get("out_name", "longcat_out")

    import soundfile as sf
    import torch
    from transformers import AutoTokenizer
    from longcat_audiodit import LongCatAudioDiT

    st("load", checkpoint=checkpoint,
       msg="BF16 + vae.to_half(); first load downloads 15.3GB FP32 shards")
    t0 = time.time()
    model = LongCatAudioDiT.from_pretrained(
        SRC, subfolder=checkpoint,
        torch_dtype=torch.bfloat16).to("cuda").eval()
    model.vae.to_half()
    tokenizer = AutoTokenizer.from_pretrained(SRC, subfolder=checkpoint)
    torch.cuda.synchronize()
    load_s = round(time.time() - t0, 1)
    st("loaded", load_s=load_s,
       vram_mib=round(torch.cuda.memory_allocated() / 2**20))

    clone_kw = {}
    if cfg.get("audio_path"):
        if not cfg.get("caption"):
            raise RuntimeError("clone reference needs 'caption' "
                               "(its transcript) in gen_config")
        clone_kw = dict(prompt_audio=cfg["audio_path"],
                        prompt_text=cfg["caption"])

    def synth(text, path):
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        with torch.no_grad():
            speech = model.synthesize(text, tokenizer=tokenizer,
                                      seed=seed, **clone_kw)
        torch.cuda.synchronize()
        gen_s = time.time() - t
        wav = speech.waveform.detach().float().cpu().numpy()
        sf.write(path, wav, speech.sample_rate)
        dur = len(wav) / speech.sample_rate
        return {"file": path, "duration_s": round(dur, 2),
                "gen_s": round(gen_s, 2), "rtf": round(gen_s / dur, 3),
                "sample_rate": speech.sample_rate,
                "peak_vram_mib": round(torch.cuda.max_memory_allocated()
                                       / 2**20)}

    result = {"checkpoint": checkpoint, "load_s": load_s}
    st("gen", which="text1")
    r1 = synth(cfg["text1"], f"/content/{out_name}.wav")
    result.update(wav1=r1["file"], dur1_s=r1["duration_s"], rtf1=r1["rtf"],
                  peak_vram_mib=r1["peak_vram_mib"])
    if cfg.get("text2"):
        st("gen", which="text2")
        r2 = synth(cfg["text2"], f"/content/{out_name}_2.wav")
        result.update(wav2=r2["file"], dur2_s=r2["duration_s"],
                      rtf2=r2["rtf"],
                      peak_vram_mib=max(result["peak_vram_mib"],
                                        r2["peak_vram_mib"]))
    st("done", ready=True, **result)
except Exception as e:
    import traceback
    st("fatal", ready=False, error=f"{type(e).__name__}: {e}",
       tail=traceback.format_exc()[-2000:])
    sys.exit(1)
