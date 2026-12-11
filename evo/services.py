"""The GPU services (configs/services.yaml): start, stop and status. Each service is a process of
its own environment, with its log and pid file in runs/services/. A service is stopped by its pid,
never by a name pattern.

    python -m evo.services start sam3_text | stop sam3_text | status
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

import yaml

from . import config

DIR = config.RUNS / "services"


def spec(name):
    """configs/services.yaml's entry; configs/local.yaml may move it to another port (services:
    {NAME: {port: P}})."""
    s = yaml.safe_load((config.CONFIGS / "services.yaml").read_text())[name]
    return dict(s, port=int(config.setting("services", name, "port", default=s["port"])))


def url(name, path=""):
    return f"http://127.0.0.1:{spec(name)['port']}{path}"


def alive(name, timeout=2.0):
    try:
        with urllib.request.urlopen(
            url(name, spec(name).get("ping", "/ping")), timeout=timeout
        ) as r:
            return r.status == 200
    except Exception:
        return False


def start(name, wait_s=600):
    if alive(name):
        return f"{name}: running"
    s = spec(name)
    DIR.mkdir(parents=True, exist_ok=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("VIRTUAL_ENV", "PYTHONPATH", "CONDA_PREFIX")
    }
    env.update(
        PYTHONNOUSERSITE="1",
        HF_HUB_OFFLINE="1",
        CUDA_VISIBLE_DEVICES=str(config.setting("gpu", "cuda_device", default=0)),
    )
    script = config.ROOT / s["script"]
    if not script.exists():
        raise FileNotFoundError(f"{script} is missing")
    cmd = [
        str(config.python(s["python"])),
        str(script),
        "--port",
        str(s["port"]),
        *map(str, s.get("args", [])),
    ]
    log = open(DIR / f"{name}.log", "w")
    p = subprocess.Popen(
        cmd,
        env=env,
        cwd=str(config.ROOT),
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    (DIR / f"{name}.pid").write_text(str(p.pid))
    t0 = time.time()
    while not alive(name):
        if p.poll() is not None:
            raise RuntimeError(f"{name} exited: {(DIR / f'{name}.log').read_text()[-1500:]}")
        if time.time() - t0 > wait_s:
            raise RuntimeError(f"{name} is not up after {wait_s} s")
        time.sleep(2)
    return f"{name}: started (pid {p.pid}, port {s['port']}, {time.time() - t0:.0f} s)"


def stop(name):
    f = DIR / f"{name}.pid"
    if not f.exists():
        return f"{name}: no pid file"
    pid = int(f.read_text())
    try:
        cmdline = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore")
    except FileNotFoundError:
        f.unlink()
        return f"{name}: not running"
    if spec(name)["script"].split("/")[-1] not in cmdline:
        return f"{name}: pid {pid} is another process; left alone"
    os.kill(pid, 15)
    f.unlink()
    return f"{name}: stopped pid {pid}"


def status():
    names = yaml.safe_load((config.CONFIGS / "services.yaml").read_text())
    return {n: dict(port=spec(n)["port"], alive=alive(n)) for n in names}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="The GPU services of configs/services.yaml: start, stop and status (logs and "
        "pid files in runs/services/; a service is stopped by its pid, never by a name pattern)."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="each service's port and whether it answers")
    sub.add_parser("start", help="start a service").add_argument("name", help="e.g. sam3_text")
    stop_ = sub.add_parser("stop", help="stop a service by its pid file")
    stop_.add_argument("name", help="e.g. sam3_text")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print(json.dumps(status(), indent=1))
    else:
        print((start if a.cmd == "start" else stop)(a.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
