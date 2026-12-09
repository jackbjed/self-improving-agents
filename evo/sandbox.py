"""The program sandbox (bubblewrap with unprivileged user namespaces: nothing installed, no root).
Agent-written programs and worlds run in it, in practice and on the real robot; it is enforced by
the kernel, outside any code an agent can edit.

A sandboxed process gets:
  - no network (its own network namespace without interfaces): it reaches the host only through the
    Unix socket directory bound in;
  - a read-only view of the system (/usr, /etc, /opt), the project's Python environment, the evo
    package, the fetched external files, and the program's own directory;
  - ONE writable directory (the episode's output) plus the socket's directory; /tmp is a private
    tmpfs;
  - no home directory: no keys, no configs/local.yaml, no runs/, no other sessions' workspaces.
The real robot's arm server is never reachable: it listens on TCP on the host, outside this network
namespace.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from . import config

SYSTEM_RO = ["/usr", "/etc", "/opt"]
SYMLINKS = [
    ("usr/bin", "/bin"),
    ("usr/sbin", "/sbin"),
    ("usr/lib", "/lib"),
    ("usr/lib64", "/lib64"),
    ("usr/lib32", "/lib32"),
]


def bwrap():
    b = shutil.which("bwrap")
    if b is None:
        raise RuntimeError("bubblewrap (bwrap) not found: the sandbox needs it")
    return b


def base():
    args = [
        bwrap(),
        "--die-with-parent",
        "--new-session",
        "--unshare-user",
        "--unshare-ipc",
        "--unshare-pid",
        "--unshare-uts",
        "--unshare-cgroup-try",
        "--unshare-net",
    ]
    for p in SYSTEM_RO:
        if Path(p).exists():
            args += ["--ro-bind", p, p]
    for target, link in SYMLINKS:
        if Path(link).is_symlink():
            args += ["--symlink", target, link]
        elif Path(link).exists():
            args += ["--ro-bind", link, link]
    return args + ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]


def env_ro():
    """The project's Python environment and code, read-only, at their own absolute paths."""
    R = config.ROOT
    # (the venv and the directory of the interpreter it links to)
    env = (Path(sys.prefix), Path(sys.base_prefix).parent)
    paths = (
        (R / "evo", R / "external", R / "pyproject.toml")
        + tuple(e for e in env if R not in e.parents)
        + (R / ".venv", R / ".uv" / "python")
    )
    return [a for p in dict.fromkeys(paths) if p.exists() for a in ("--ro-bind", str(p), str(p))]


def program_cmd(cmd, program_dir, out_dir, sock_dir, extra_env=None, devices=None):
    """Wrap a host command line in the sandbox. devices: device nodes passed through (the GPU's: a
    practice episode renders its cameras inside the sandbox)."""
    args = base() + env_ro()
    for d in devices or ():
        args += ["--dev-bind", str(d), str(d)]
    args += ["--ro-bind", str(program_dir), str(program_dir)]
    args += ["--bind", str(out_dir), str(out_dir), "--bind", str(sock_dir), str(sock_dir)]
    env = {
        "HOME": "/tmp",
        "PATH": "/usr/bin:/bin",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "LANG": "C.UTF-8",
    }
    env.update(extra_env or {})
    args += ["--clearenv"]
    for k, v in env.items():
        args += ["--setenv", k, v]
    return args + ["--chdir", str(out_dir), "--"] + list(cmd)


def selftest():
    """Is the sandbox closed? Only the loopback interface, and nothing of the home directory, the
    local configuration or the experiment outputs visible."""
    H, R = Path.home(), config.ROOT
    hidden = [H / ".ssh", H / ".claude", H / ".config", R / "configs", R / "runs"]
    probe = (
        "cat /proc/net/dev | tail -n +3 | cut -d: -f1 | tr -d ' ' | tr '\\n' ' '; echo; "
        + "; ".join(f"test -e {p} && echo VISIBLE {p}" for p in hidden)
        + "; true"
    )
    r = subprocess.run(
        base() + env_ro() + ["--", "/bin/sh", "-c", probe],
        capture_output=True,
        text=True,
        timeout=20,
    )
    lines = r.stdout.splitlines()
    visible = [x for x in lines if x.startswith("VISIBLE")]
    ok = r.returncode == 0 and bool(lines) and lines[0].strip() in ("lo", "") and not visible
    return dict(
        ok=bool(ok),
        interfaces=lines[0].strip() if lines else None,
        visible=visible,
        stderr=r.stderr.strip()[:300],
    )
