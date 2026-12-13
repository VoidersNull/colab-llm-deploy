"""ACE Music v1 Flash setup on Colab T4 (VM-side, stage-gated).

ACE-Music/ACE-Music-V1-Flash full-song generation (caption + lyrics ->
48kHz stereo WAV). GREEN 2026-12-13 on free T4: peak VRAM 13,387 MiB,
full-song RTF ~1.8 generation-only / ~2.8 wall incl. per-invocation load.
See docs/ace-music-v1-flash-deep-test.md.

LICENCE: ACE community licence — commercial use allowed, but revenue
over US$500k requires notification / a separate licence. Code Apache 2.0.
Read the upstream licence before commercial use.

CRITICAL T4 PATCH (applied here, idempotent): upstream
acemusic/backend/pytorch/lm.py hardcodes vLLM dtype="bfloat16", which
vLLM rejects on T4 (cc7.5 < 8.0: "Bfloat16 only supported cc>=8.0").
Stock code does not run on T4 at all; patch to float16. DiT/decoder ran
unpatched in the GREEN test.

Route (proven): git clone + `uv sync --extra pytorch --extra vllm`
(170s, venv ~9GB); selective HF download lm-int8 + lm-int4 + dit +
decoder (~11GB, 157s) to /content/models. Writes
/content/ace_setup_status.json. Run via exec_detach (deploy_media.py
does this for `--kind music --model ace-music-flash`).
"""
import json
import os
import re
import subprocess
import sys
import time

STATUS = "/content/ace_setup_status.json"
REPO = "/content/ACE-Music-V1-Flash"
MODELS = "/content/models"


def st(stage, **kw):
    d = {"stage": stage, **kw}
    open(STATUS, "w").write(json.dumps(d))
    print(json.dumps(d), flush=True)


def sh(cmd, cwd=None, timeout=1800):
    print("+", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True, cwd=cwd,
                       capture_output=True, timeout=timeout)
    print(r.stdout[-3000:], r.stderr[-1500:], flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd} failed rc={r.returncode}")
    return r


def patch_lm_dtype():
    """bfloat16 -> float16 in the vLLM LM backend (T4 cc7.5). Idempotent."""
    path = os.path.join(REPO, "acemusic/backend/pytorch/lm.py")
    src = open(path).read()
    new, n = re.subn(r"""dtype(\s*=\s*)["']bfloat16["']""",
                     'dtype\\1"float16"', src)
    if n == 0:
        new, n = re.subn(r"dtype(\s*=\s*)torch\.bfloat16",
                         r"dtype\1torch.float16", src)
    if n:
        open(path, "w").write(new)
        return f"patched {n} bfloat16 dtype -> float16"
    if "float16" in src:
        return "already float16 (patch previously applied or upstream fixed)"
    return "WARNING: no bfloat16/float16 dtype found in lm.py — check upstream"


try:
    t0 = time.time()
    if not os.path.exists(REPO):
        st("clone", msg="git clone ACE-Music-V1-Flash")
        sh("cd /content && git clone --depth 1 "
           "https://github.com/ACE-Music/ACE-Music-V1-Flash.git")
    st("uv_sync", msg="uv sync --extra pytorch --extra vllm (~170s, venv ~9GB)")
    sh("uv sync --extra pytorch --extra vllm 2>&1 | tail -20", cwd=REPO)
    st("patch", msg="T4 float16 dtype patch (idempotent)")
    patch_note = patch_lm_dtype()
    print(patch_note, flush=True)
    st("download", msg="selective HF download lm-int8/lm-int4/dit/decoder (~11GB)")
    dl = (
        "import os\n"
        "os.environ.setdefault('HF_HUB_ENABLE_HF_TRANSFER', '1')\n"
        "from huggingface_hub import snapshot_download\n"
        "snapshot_download('ACE-Music/ACE-Music-V1-Flash', "
        f"local_dir={MODELS!r}, allow_patterns="
        "['lm-int8/*', 'lm-int4/*', 'dit/*', 'decoder/*', 'config.json'])\n"
        "print('download ok')\n"
    )
    sh(f"{REPO}/.venv/bin/python -c {dl!r}")
    sh(f"{REPO}/.venv/bin/python -c \"import torch, vllm; "
       "print(torch.__version__, torch.cuda.get_device_name(0), "
       "torch.cuda.get_device_capability(0), 'vllm', vllm.__version__)\"")
    st("done", ready=True, patch=patch_note,
       setup_s=round(time.time() - t0, 1))
except Exception as e:
    import traceback
    st("fatal", ready=False, error=f"{type(e).__name__}: {e}",
       tail=traceback.format_exc()[-2000:])
    sys.exit(1)
