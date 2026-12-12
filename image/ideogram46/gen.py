"""Ideogram 4.6 Dev generation on Colab T4 (VM-side).

Reads /content/gen_config.json:
  "prompt": str (required) — a hand-written JSON structured caption
      ({"high_level_description": ..., "style_description": {...},
      "compositional_deconstruction": {"background": ..., "elements":
      [{"type": "obj"|"text", "bbox": [y0,x0,y1,x1] (0-1000), ...}]}}).
      The magic-prompt LoRA that expands plain prompts is gated and NOT
      in this route; plain-text prompts are untested.
  "seed": int (default 42), "width"/"height": int (default 1024),
  "steps": int (default 12, proven), "out_name": str,
  "edit_image": "/content/ref.png" (optional reference-image edit via
      ReferenceMultiLatent — manual gen_config only, not wired into
      deploy_media.py flags).
Writes /content/gen_status.json (ready, png); PNG -> /content/<out_name>.png.

Graph (GREEN 2026-12-12, 410 s/image, peak VRAM 14,695 MiB, RAM 11.25GB):
UnetLoaderGGUFDynamicVRAM (molbal fork) + CLIPLoader type `ideogram4` +
BasicGuider (no CFG) + Ideogram4Scheduler(mu1.25/std2.25/alpha0.25) +
euler + EmptyFlux2LatentImage, ComfyUI `--lowvram`.
CAVEAT: CJK text elements failed completely in the deep test (hex-like
gibberish instead of Chinese signs) — FLUX 3 Klein renders CJK exact.
See docs/ideogram46-deep-test.md.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

CU = "/content/ComfyUI"
BASE = "http://127.0.0.1:8188"
STATUS = "/content/gen_status.json"
CONFIG = "/content/gen_config.json"


def st(stage, **kw):
    d = {"stage": stage, **kw}
    open(STATUS, "w").write(json.dumps(d))
    print(json.dumps(d)[:500], flush=True)


def api(path, data=None, timeout=120):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(data).encode() if data else None,
        headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def ensure_server():
    try:
        info = api("/object_info", timeout=10)
        if "UnetLoaderGGUFDynamicVRAM" in info:
            return info
    except Exception:
        pass
    st("launch", msg="starting ComfyUI --lowvram")
    log = open("/content/comfy.log", "a")
    subprocess.Popen(
        [sys.executable, os.path.join(CU, "main.py"), "--listen", "127.0.0.1",
         "--port", "8188", "--disable-auto-launch", "--lowvram"],
        stdout=log, stderr=subprocess.STDOUT, cwd=CU, start_new_session=True)
    deadline = time.time() + 600
    while time.time() < deadline:
        try:
            info = api("/object_info", timeout=10)
            if "UnetLoaderGGUFDynamicVRAM" in info:
                return info
        except Exception:
            pass
        time.sleep(5)
    raise RuntimeError("ComfyUI did not come up; tail: "
                       + open("/content/comfy.log").read()[-1500:])


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_flag = False
        self.peak_vram_mib = 0
        self.peak_ram_gb = 0.0

    def run(self):
        while not self.stop_flag:
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10).stdout
                self.peak_vram_mib = max(
                    self.peak_vram_mib, int(out.strip().splitlines()[0]))
            except Exception:
                pass
            try:
                mem = {}
                for line in open("/proc/meminfo"):
                    k, v = line.split(":")
                    mem[k] = int(v.split()[0])
                self.peak_ram_gb = max(
                    self.peak_ram_gb,
                    round((mem["MemTotal"] - mem["MemAvailable"]) / 1e6, 2))
            except Exception:
                pass
            time.sleep(2)


def build(cfg, info):
    p, nid = {}, [0]

    def add(ct, inputs):
        nid[0] += 1
        p[str(nid[0])] = {"class_type": ct, "inputs": inputs}
        return str(nid[0])

    unet = add("UnetLoaderGGUFDynamicVRAM",
               {"unet_name": "ideogram_4.6_dev-Q4_K_M.gguf"})
    clip = add("CLIPLoader",
               {"clip_name": "qwen3vl_8b_int8_convrot.safetensors",
                "type": "ideogram4"})
    vae = add("VAELoader", {"vae_name": "flux2-vae.safetensors"})
    pos = add("CLIPTextEncode", {"text": cfg["prompt"], "clip": [clip, 0]})
    w, h = cfg.get("width", 1024), cfg.get("height", 1024)
    latent = [add("EmptyFlux2LatentImage",
                  {"width": w, "height": h, "batch_size": 1}), 0]
    pos_ref, edit_mode = [pos, 0], None
    if cfg.get("edit_image"):
        ref = os.path.basename(cfg["edit_image"])
        shutil.copy(cfg["edit_image"], os.path.join(CU, "input", ref))
        img = add("LoadImage", {"image": ref})
        if "ReferenceMultiLatent" in info:
            neg = add("ConditioningZeroOut", {"conditioning": [pos, 0]})
            spec = info["ReferenceMultiLatent"]["input"]
            inputs = {"positive": [pos, 0], "negative": [neg, 0],
                      "vae": [vae, 0], "images.image0": [img, 0],
                      "resolution": "resize", "resolution.megapixels": 1.0}
            for section in ("required", "optional"):
                for name, s in spec.get(section, {}).items():
                    if name in inputs:
                        continue
                    opts = s[1] if len(s) > 1 and isinstance(s[1], dict) else {}
                    if "default" in opts:
                        inputs[name] = opts["default"]
                    elif isinstance(s[0], list) and s[0]:
                        inputs[name] = s[0][0]
            rml = add("ReferenceMultiLatent", inputs)
            pos_ref, latent, edit_mode = [rml, 0], [rml, 2], "ReferenceMultiLatent"
        elif "ReferenceLatent" in info:
            enc = add("VAEEncode", {"pixels": [img, 0], "vae": [vae, 0]})
            rl = add("ReferenceLatent",
                     {"conditioning": [pos, 0], "latent": [enc, 0]})
            pos_ref, edit_mode = [rl, 0], "ReferenceLatent"
        else:
            edit_mode = "caption-only(no reference node in core)"
    guider = add("BasicGuider", {"model": [unet, 0], "conditioning": pos_ref})
    noise = add("RandomNoise", {"noise_seed": cfg.get("seed", 42)})
    samp = add("KSamplerSelect", {"sampler_name": "euler"})
    sched = add("Ideogram4Scheduler",
                {"steps": cfg.get("steps", 12), "width": w, "height": h,
                 "mu": 1.25, "std": 2.25, "alpha": 0.25})
    adv = add("SamplerCustomAdvanced",
              {"noise": [noise, 0], "guider": [guider, 0],
               "sampler": [samp, 0], "sigmas": [sched, 0],
               "latent_image": latent})
    dec = add("VAEDecode", {"samples": [adv, 0], "vae": [vae, 0]})
    add("SaveImage", {"images": [dec, 0],
                      "filename_prefix": cfg.get("out_name", "ideogram46_out")})
    return p, edit_mode


try:
    cfg = json.load(open(CONFIG))
    if not cfg.get("prompt"):
        raise RuntimeError("gen_config.json missing 'prompt' "
                           "(JSON structured caption)")
    info = ensure_server()
    st("server_up", msg="ComfyUI up")
    sampler = Sampler()
    sampler.start()
    t0 = time.time()
    wf, edit_mode = build(cfg, info)
    pid = api("/prompt", {"prompt": wf})["prompt_id"]
    deadline, out = time.time() + 2400, None
    while time.time() < deadline:
        time.sleep(5)
        try:
            hst = api("/history/" + pid)
        except Exception:
            continue
        if pid in hst:
            out = hst[pid]
            break
    sampler.stop_flag = True
    secs = round(time.time() - t0, 1)
    if out is None:
        raise RuntimeError("generation timeout")
    status = out.get("status", {})
    if status.get("status_str") == "error":
        msgs = [m for m in status.get("messages", [])
                if m[0] == "execution_error"]
        raise RuntimeError(f"comfy error: {json.dumps(msgs)[:1500]}")
    png_rel = None
    for node_out in out.get("outputs", {}).values():
        for img in node_out.get("images", []):
            if img["filename"].endswith(".png"):
                png_rel = (img.get("subfolder", ""), img["filename"])
    if not png_rel:
        raise RuntimeError(f"no png in outputs: {json.dumps(out)[:800]}")
    dst = f"/content/{cfg.get('out_name', 'ideogram46_out')}.png"
    shutil.copy(os.path.join(CU, "output", png_rel[0], png_rel[1]), dst)
    st("done", ready=True, png=dst, seconds=secs, edit_mode=edit_mode,
       peak_vram_mib=sampler.peak_vram_mib,
       peak_ram_gb=sampler.peak_ram_gb, size_b=os.path.getsize(dst))
except Exception as e:
    import traceback
    st("fatal", ready=False, error=f"{type(e).__name__}: {e}",
       tail=traceback.format_exc()[-1500:])
    sys.exit(1)
