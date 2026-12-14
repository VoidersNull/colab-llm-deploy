"""Launch aiXdecision-4B PyTorch backend on the VM (stage-gated).

Run after setup.py. Starts `python -m aixdecision.server --backend
pytorch` on 127.0.0.1:8090 (detached, survives this script), waits for
/health (server self-checks bidirectional attention), writes
/content/aixdecision_serve_status.json with {stage, pid, health}.
Idempotent: if already healthy, reports ready without relaunching.
GREEN 2026-12-15 free T4; see docs/aixdecision-4b-deep-test.md.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

STATUS = "/content/aixdecision_serve_status.json"
URL = "http://127.0.0.1:8090/health"
T0 = time.time()


def st(stage, **kw):
    d = {"stage": stage, "elapsed": round(time.time() - T0, 1), **kw}
    open(STATUS, "w").write(json.dumps(d))
    print(json.dumps(d), flush=True)


def health():
    with urllib.request.urlopen(URL, timeout=5) as r:
        return json.load(r)


def main():
    try:
        st("ready", health=health(), already_running=True)
        return
    except Exception:
        pass
    st("serve")
    env = dict(os.environ, TRITON_CACHE_DIR="/content/triton_cache",
               PYTHONPATH="/content/repo")
    log = open("/content/server.log", "w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "aixdecision.server", "--backend",
         "pytorch", "--model", "/content/model", "--host", "127.0.0.1",
         "--port", "8090", "--max-model-len", "65536"],
        cwd="/content/repo", env=env, stdout=log,
        stderr=subprocess.STDOUT, start_new_session=True)
    st("starting", pid=proc.pid)
    for _ in range(90):
        time.sleep(10)
        try:
            st("ready", pid=proc.pid, health=health())
            return
        except Exception:
            if proc.poll() is not None:
                tail = open("/content/server.log").read()[-4000:]
                st("fatal", pid=proc.pid, rc=proc.returncode,
                   log_tail=tail)
                raise RuntimeError("server died; see log_tail")
    st("fatal", pid=proc.pid, error="health timeout")
    raise RuntimeError("health timeout")


if __name__ == "__main__":
    main()
