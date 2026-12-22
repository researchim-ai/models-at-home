"""Verify an already built Studio image in two ephemeral containers without publishing ports."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

CHECK = r"""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from urllib.request import Request, urlopen
from urllib.error import URLError

phase, expected = sys.argv[1:]
token = secrets.token_hex(24)
server = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.api:app",
                           "--host", "127.0.0.1", "--port", "8000"],
                          env=dict(os.environ, MAH_API_TOKEN=token))


def api(route, method="GET", body=None):
    req = Request("http://127.0.0.1:8000/api/" + route, method=method,
                  data=json.dumps(body).encode() if body is not None else None,
                  headers={"X-Studio-Token": token, "Content-Type": "application/json"})
    with urlopen(req, timeout=90) as response:
        return json.load(response)


try:
    deadline = time.monotonic() + 120
    while True:
        if server.poll() is not None:
            raise RuntimeError("API exited during startup")
        try:
            if api("system/health")["status"] == "ok":
                break
        except URLError:
            pass
        if time.monotonic() > deadline:
            raise TimeoutError("API did not start")
        time.sleep(.5)
    notebook = Path(os.environ["MODELS_AT_HOME_ROOT"]) / "notebooks/check.ipynb"
    if phase == "create":
        probe = api("system/diagnostics", "POST")["probe"]
        if not probe.get("ok") or probe.get("device") != expected:
            raise RuntimeError(probe)
        print("PASS optimizer", probe)
        import io
        import wave
        import torch
        from torchcodec.decoders import AudioDecoder
        pcm = io.BytesIO()
        with wave.open(pcm, "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(bytes([0, 32, 0, 224]) * 800)
        samples = AudioDecoder(pcm.getvalue()).get_all_samples()
        if samples.sample_rate != 16000 or samples.data.shape != (1, 1600):
            raise RuntimeError("Unexpected decoded audio dimensions")
        if not torch.allclose(samples.data.abs(), torch.full_like(samples.data, .25)):
            raise RuntimeError("Decoded PCM changed")
        print("PASS TorchCodec WAV decoding")
        api("notebooks/document", "PUT", {"path":"check.ipynb", "notebook":{
            "nbformat":4, "nbformat_minor":5, "metadata":{}, "cells":[]}})
    if json.loads(notebook.read_text())["nbformat"] != 4:
        raise RuntimeError("Invalid persisted notebook")
    print("PASS API and notebook", phase)
finally:
    server.terminate()
    try:
        server.wait(timeout=15)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Local Docker tag or image ID")
    parser.add_argument("--gpu", type=int, help="NVIDIA GPU index. Defaults to CPU.")
    parser.add_argument("--studio-mounts", action="store_true", help="Mount individual workspace folders at /app")
    args = parser.parse_args()
    if args.image.startswith("-") or (args.gpu is not None and args.gpu < 0):
        parser.error("Invalid image or GPU")
    with tempfile.TemporaryDirectory(prefix="mah-docker-test-") as root:
        workspace = "/app" if args.studio_mounts else "/workspace"
        cmd = ["docker", "run", "--pull=never", "--rm", "--network=none",
               "-e", "HOME=/tmp", "-e", f"MODELS_AT_HOME_ROOT={workspace}",
               "-e", "HF_HUB_OFFLINE=1", "-e", "OMP_NUM_THREADS=2"]
        if args.studio_mounts:
            for name in ("datasets", "out", ".runs", "blueprints", "models", "configs",
                         "notebooks", ".jepa", ".jepa-evals", ".selection", ".lab", ".trash",
                         ".downloads", "environment-assets", "study_materials", ".cache/huggingface"):
                folder = Path(root).resolve() / name
                folder.mkdir(parents=True)
                target = "/tmp" if name == ".cache/huggingface" else workspace
                cmd.extend(["--mount", f"type=bind,src={folder},dst={target}/{name}"])
        else:
            cmd.extend(["--mount", f"type=bind,src={Path(root).resolve()},dst={workspace}"])
        if hasattr(os, "getuid"):
            cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
        if args.gpu is not None:
            cmd.extend(["--gpus", f"device={args.gpu}"])
        for phase in ("create", "reopen"):
            subprocess.run([*cmd, args.image, "python", "-c", CHECK, phase,
                            "cuda" if args.gpu is not None else "cpu"], check=True)


if __name__ == "__main__":
    main()
