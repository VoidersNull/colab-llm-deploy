"""aiXdecision-4B setup on Colab T4 (VM-side, stage-gated).

aiXcoder/aiXdecision-261115: 4B decision model (Qwen3.5-4B base,
Apache-2.0) answering predicate/choice/score questions over supplied
evidence with calibrated probabilities, via the repo PyTorch backend
POST /v1/decisions (bidirectional prompt attention — do NOT serve with
stock transformers.generate or unpatched vllm). GREEN 2026-12-15 on
free T4: predicate+choice 62/62, ECE ~2.4-4.6%, VRAM 9,081 MiB loaded
/ 13,551 MiB after long context. See docs/aixdecision-4b-deep-test.md.

CRITICAL T4 FIXES (applied here, idempotent):
1. torch_backend dtype bfloat16 -> float16 (T4 sm_75 has no BF16).
2. transformers pinned ==5.8.1 (+ tokenizers==0.22.2); Colab's 5.24.1
   is rejected by the repo's torch_attention version check.
3. flash-linear-attention UNINSTALLED: the fla GatedDeltaNet chunk
   kernel needs 96KB shared memory > T4's 64KB. The transformers torch
   fallback is used instead (long context is fallback-bound: needle OK
   to 18.3k tokens, but ~4k/~32k geometries OOM with HTTP 503).

Route (proven): clone aixcoder-plugin/aiXdecision-4b, pin deps,
hf download weights to /content/model, patch, then serve.py.
Writes /content/aixdecision_setup_status.json. Run via exec_detach.
"""
import json
import os
import subprocess
import time

STATUS = "/content/aixdecision_setup_status.json"
REPO = "/content/repo"
MODEL = "/content/model"
T0 = time.time()


def st(stage, **kw):
    d = {"stage": stage, "elapsed": round(time.time() - T0, 1), **kw}
    open(STATUS, "w").write(json.dumps(d))
    print(json.dumps(d), flush=True)


def sh(cmd, timeout=1800):
    print("+", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True,
                       timeout=timeout)
    print(r.stdout[-3000:], r.stderr[-1500:], flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd} failed rc={r.returncode}")
    return r


def main():
    st("clone")
    if not os.path.exists(os.path.join(REPO, "aixdecision")):
        sh("cd /content && git clone --depth 1 "
           "https://github.com/aixcoder-plugin/aiXdecision-4b repo")
    st("deps")
    # Pin transformers; remove fla (96KB shared-mem kernel > T4 64KB).
    sh("pip uninstall -y -q flash-linear-attention fla-core; "
       "pip install -q transformers==5.8.1 tokenizers==0.22.2", timeout=900)
    st("download")
    if not os.path.exists(os.path.join(MODEL, "model.safetensors")):
        sh("hf download aiXcoder/aiXdecision-261115 "
           "--local-dir /content/model")
    st("patch_fp16")
    p = os.path.join(REPO, "aixdecision/torch_backend.py")
    src = open(p).read()
    if "dtype=torch.bfloat16" in src:
        open(p, "w").write(src.replace("dtype=torch.bfloat16",
                                        "dtype=torch.float16"))
        st("patched", patch="bfloat16->float16 (T4 sm75)")
    st("ready", repo=REPO, model=MODEL)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        st("fatal", error=str(e))
        raise
