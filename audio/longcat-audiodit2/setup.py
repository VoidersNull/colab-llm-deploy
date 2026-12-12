"""LongCat-AudioDiT2-NAR-3.5B setup on Colab T4 (VM-side, stage-gated).

Meituan LongCat diffusion TTS + voice cloning (MIT). Official GitHub
package installed --no-deps; weights download inside gen.py's load
(15.3GB FP32 shards per checkpoint, 208 s first load incl. download in
the 2026-12-12 GREEN test, peak VRAM 8,214 MiB).

LOAD-BEARING PIN: transformers==4.57.3. Colab's system 5.24.1 breaks the
model (NaN in cross-attention under FP16, constant-RMS noise under
BF16+autocast); the package pyproject pins transformers<5. Do not relax.
Writes /content/longcat_setup_status.json. Run via exec_detach
(deploy_media.py does this for `--model longcat-audiodit2`).
See docs/longcat-audiodit2-deep-test.md.
"""
import json
import subprocess
import sys

STATUS = "/content/longcat_setup_status.json"


def st(stage, **kw):
    d = {"stage": stage, **kw}
    open(STATUS, "w").write(json.dumps(d))
    print(json.dumps(d), flush=True)


def pip(*pkgs, timeout=1200):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs],
                       capture_output=True, text=True, timeout=timeout)
    print(r.stdout[-1000:], r.stderr[-1000:], flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"pip install {pkgs} failed rc={r.returncode}")


try:
    st("pip", msg="torchdiffeq + soundfile")
    pip("torchdiffeq==0.2.5", "soundfile")
    st("pip_pkg", msg="official LongCat-AudioDiT2 package --no-deps")
    pip("--no-deps",
        "git+https://github.com/meituan-longcat/LongCat-AudioDiT2.git")
    st("pip_pin", msg="transformers==4.57.3 (load-bearing, <5)")
    pip("transformers==4.57.3")
    import torch
    import transformers
    from longcat_audiodit import LongCatAudioDiT  # noqa: F401  (import gate)
    st("done", ready=True, torch=torch.__version__,
       transformers=transformers.__version__,
       gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
except Exception as e:
    import traceback
    st("fatal", ready=False, error=f"{type(e).__name__}: {e}",
       tail=traceback.format_exc()[-2000:])
    sys.exit(1)
