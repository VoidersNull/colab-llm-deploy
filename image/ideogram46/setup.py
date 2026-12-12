"""Ideogram 4.6 Dev setup on Colab T4 (VM-side, stage-gated).

ComfyUI master (post-v0.47, `ideogram4` CLIPLoader type; proven commit
be34b49) + molbal/ComfyUI-GGUF fork. Transformer molbal/Ideogram-4.6-gguf
Q4_K_M 6.41GiB (ungated); INT8 Qwen3-VL-8B encoder 8.71GiB from the
ungated pxyllvr mirror (size-identical to the gated upstream file);
flux2 VAE from prithivMLmods/Ideogram-4.6-dev-GGUF. Upstream repos are
gated and the magic-prompt LoRA is gated too — hand-written JSON
structured captions instead (see gen.py).
GREEN on free T4 2026-12-12: 410 s/image at 1024x1024/12 steps, peak
VRAM 14,695 MiB, peak RAM 11.25GB (near the 12GB cgroup — encoder
staging is the risk). Licence: non-commercial / commercial only under
US$1M revenue. Writes /content/ideogram_setup_status.json. Run via
exec_detach (deploy_media.py does this for `--model ideogram46`).
See docs/ideogram46-deep-test.md.
"""
import json
import os
import shutil
import subprocess
import sys

STATUS = "/content/ideogram_setup_status.json"
CU = "/content/ComfyUI"


def st(stage, **kw):
    d = {"stage": stage, **kw}
    open(STATUS, "w").write(json.dumps(d))
    print(json.dumps(d), flush=True)


def run(cmd, timeout=1800):
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, timeout=timeout)


try:
    st("clone", msg="ComfyUI master (post-v0.47 for ideogram4 CLIP type)")
    if not os.path.isdir(CU):
        run(["git", "clone", "--depth", "1",
             "https://github.com/comfyanonymous/ComfyUI", CU], timeout=600)
    ver = subprocess.run(["git", "-C", CU, "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()

    st("pip", msg="requirements", comfy_commit=ver)
    run([sys.executable, "-m", "pip", "install", "-q",
         "-r", os.path.join(CU, "requirements.txt")], timeout=1500)
    run([sys.executable, "-m", "pip", "install", "-q",
         "gguf", "huggingface_hub[cli]", "safetensors"], timeout=900)

    st("node", msg="molbal ComfyUI-GGUF fork (Ideogram 4.6 arch patch)")
    node = os.path.join(CU, "custom_nodes", "ComfyUI-GGUF")
    if not os.path.isdir(node):
        run(["git", "clone", "--depth", "1",
             "https://github.com/molbal/ComfyUI-GGUF", node], timeout=600)

    dm = os.path.join(CU, "models", "diffusion_models")
    te = os.path.join(CU, "models", "text_encoders")
    vae_dir = os.path.join(CU, "models", "vae")
    for d in (dm, te, vae_dir):
        os.makedirs(d, exist_ok=True)

    st("dl_transformer", msg="molbal Q4_K_M 6.41GiB (ungated)")
    run(["hf", "download", "molbal/Ideogram-4.6-gguf",
         "ideogram_4.6_dev-Q4_K_M.gguf", "--local-dir", dm], timeout=1800)

    st("dl_encoder", msg="pxyllvr int8_convrot Qwen3-VL-8B encoder 8.71GiB")
    run(["hf", "download", "pxyllvr/qwen3vl_8b_int8_convrot",
         "qwen3vl_8b_int8_convrot.safetensors", "--local-dir", te],
        timeout=1800)

    st("dl_vae", msg="prithiv flux2 vae")
    run(["hf", "download", "prithivMLmods/Ideogram-4.6-dev-GGUF",
         "vae/flux2-vae.safetensors", "--local-dir", "/content/dl_vae"],
        timeout=600)
    shutil.move("/content/dl_vae/vae/flux2-vae.safetensors",
                os.path.join(vae_dir, "flux2-vae.safetensors"))

    files = {
        "transformer": os.path.join(dm, "ideogram_4.6_dev-Q4_K_M.gguf"),
        "encoder_int8": os.path.join(te, "qwen3vl_8b_int8_convrot.safetensors"),
        "vae": os.path.join(vae_dir, "flux2-vae.safetensors"),
    }
    missing = [k for k, p in files.items() if not os.path.exists(p)]
    if missing:
        raise RuntimeError(f"missing: {missing}")
    sizes = {k: round(os.path.getsize(p) / 2**30, 2) for k, p in files.items()}
    st("done", ready=True, files=files, sizes_gib=sizes, comfy_commit=ver)
except Exception as e:
    import traceback
    st("fatal", ready=False, error=f"{type(e).__name__}: {e}",
       tail=traceback.format_exc()[-2000:])
    sys.exit(1)
