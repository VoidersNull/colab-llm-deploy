#!/usr/bin/env python3
"""Manual serve bypassing tunnel preflight (trycloudflare 429). VM-side."""
import os, subprocess, sys, time, urllib.request, glob
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.makedirs("/content/models", exist_ok=True)
gguf = "/content/models/RaDaR-32B.Q3_K_S.gguf"
if not (os.path.exists(gguf) and os.path.getsize(gguf) > 14e9):
    print("downloading GGUF", flush=True)
    from huggingface_hub import snapshot_download
    snapshot_download("mradermacher/RaDaR-32B-GGUF",
                      allow_patterns=["RaDaR-32B.Q3_K_S.gguf"],
                      local_dir="/content/models")
print("gguf bytes", os.path.getsize(gguf), flush=True)
bin_hits = glob.glob("/content/llama.cpp/**/llama-server", recursive=True)
print("llama-server", bin_hits, flush=True)
# cudart dir: find libggml-cuda or cudart libs
cudart = ""
for p in glob.glob("/content/llama.cpp/**", recursive=True):
    if os.path.basename(p).startswith("libcudart"):
        cudart = os.path.dirname(p)
env = dict(os.environ, LD_LIBRARY_PATH=f"{cudart}:/usr/lib64-nvidia:{os.environ.get('LD_LIBRARY_PATH','')}")
cmd = [bin_hits[0], "-m", gguf, "--jinja", "-ngl", "99", "-fa", "on", "-c", "8192",
       "--host", "127.0.0.1", "--port", "11434",
       "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--parallel", "1"]
srv = subprocess.Popen(cmd, env=env, stdout=open("/content/llama-server.log", "a"),
                       stderr=subprocess.STDOUT, start_new_session=True)
print("server pid", srv.pid, flush=True)
for i in range(120):
    time.sleep(5)
    try:
        print("health", urllib.request.urlopen("http://127.0.0.1:11434/health", timeout=5).read(), flush=True)
        break
    except Exception as e:
        if i % 6 == 0: print("waiting", e, flush=True)
# tunnel retry loop in background (429 may clear)
tun = subprocess.Popen(["bash", "-c",
    "for i in $(seq 1 40); do /content/cloudflared tunnel --url http://127.0.0.1:11434 "
    "--no-autoupdate >> /content/tunnel.log 2>&1; sleep 60; done"],
    start_new_session=True)
print("tunnel loop pid", tun.pid, flush=True)
print("MANUAL SERVE DONE", flush=True)
