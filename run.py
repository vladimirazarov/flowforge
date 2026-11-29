#!/usr/bin/env python3
"""Set up and start the FlowForge web UI with one command.

    python3 run.py        (Windows: py run.py)

The first start creates an isolated environment in .flowforge/ and installs the
dependencies there; later starts reuse it. Nothing is installed outside the
repository folder, except that uv caches a downloaded Python if one is needed.
Delete .flowforge/ to start from scratch.

This file runs before anything is installed, so it uses only the standard
library and sticks to syntax that old Python 3 versions understand.
"""
import argparse
import hashlib
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

MIN_PYTHON = (3, 12)
UV_PYTHON = "3.13"
ROOT = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.join(ROOT, ".flowforge")
VENV = os.path.join(HOME, "venv")
UV_DIR = os.path.join(HOME, "uv")
STAMP = os.path.join(VENV, "installed")
BIN = "Scripts" if os.name == "nt" else "bin"
EXE = ".exe" if os.name == "nt" else ""
VENV_PYTHON = os.path.join(VENV, BIN, "python" + EXE)

NO_PYTHON_HELP = """
FlowForge needs Python {0}.{1}+ with venv, and it could not be set up automatically.
Use any one of these, then run this command again:
  - install Python from https://www.python.org/downloads/
  - Debian/Ubuntu: sudo apt install python3-venv python3-pip
  - or skip Python altogether: docker compose up
""".format(*MIN_PYTHON)


def say(message):
    print("[flowforge] " + message, flush=True)


def quiet_ok(cmd):
    """Run a command silently and tell whether it succeeded"""
    try:
        return subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    except OSError:
        return False


def is_suitable(cmd):
    check = "import sys, venv, ensurepip; sys.exit(sys.version_info < {0!r})".format(MIN_PYTHON)
    return quiet_ok(cmd + ["-c", check])


def find_python():
    """Command of an installed Python that can host the environment, or None"""
    candidates = [[sys.executable]]
    for minor in range(15, MIN_PYTHON[1] - 1, -1):
        candidates.append(["python3.%d" % minor])
        if os.name == "nt":
            candidates.append(["py", "-3.%d" % minor])
    for cmd in candidates:
        if is_suitable(cmd):
            return cmd
    return None


def find_uv():
    """uv can download a Python; take an installed one or fetch it from PyPI"""
    installed = shutil.which("uv")
    if installed:
        return installed
    local = os.path.join(UV_DIR, "bin", "uv" + EXE)
    if not os.path.exists(local):
        say("No Python %d.%d+ found, fetching one..." % MIN_PYTHON)
        quiet_ok([sys.executable, "-m", "pip", "install", "--quiet", "--target", UV_DIR, "uv"])
    return local if os.path.exists(local) else None


def create_venv():
    shutil.rmtree(VENV, ignore_errors=True)
    python = find_python()
    if python:
        subprocess.check_call(python + ["-m", "venv", VENV])
        return
    uv = find_uv()
    if not uv:
        sys.exit(NO_PYTHON_HELP)
    subprocess.check_call([uv, "venv", "--quiet", "--seed", "--python", UV_PYTHON, VENV])


def ensure_environment():
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        # The path is included because an environment breaks when the folder is moved
        wanted = hashlib.sha256(f.read() + ROOT.encode("utf-8")).hexdigest()
    if os.path.exists(STAMP) and quiet_ok([VENV_PYTHON, "-c", ""]):
        with open(STAMP) as f:
            if f.read() == wanted:
                return
    say("First start: preparing the environment, this takes a minute...")
    create_venv()
    say("Installing dependencies...")
    # Only prebuilt packages: never fall back to compiling Z3 on the user's machine
    subprocess.check_call([VENV_PYTHON, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                           "--only-binary", ":all:", "-e", ROOT])
    with open(STAMP, "w") as f:
        f.write(wanted)


def is_free(port):
    with socket.socket() as s:
        if os.name != "nt":  # on Windows this option would hide a port in use
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def pick_port(preferred):
    for port in range(preferred, min(preferred + 50, 65536)):
        if is_free(port):
            if port != preferred:
                say("Port %d is busy, using %d" % (preferred, port))
            return port
    sys.exit("No free port found, choose one with --port")


def announce(server, url, browser):
    """Wait until the server answers, then show the address and open the browser"""
    while server.poll() is None:
        try:
            urllib.request.urlopen(url, timeout=2).close()
        except OSError:
            time.sleep(0.2)
            continue
        say("Ready: %s  (Ctrl+C to stop)" % url)
        if browser:
            webbrowser.open(url)
        return


def main():
    parser = argparse.ArgumentParser(description="Set up and start the FlowForge web UI")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = parser.parse_args()

    try:
        ensure_environment()
    except subprocess.CalledProcessError as e:
        sys.exit("[flowforge] Setup failed (exit code %s), see the messages above. "
                 "Alternative: docker compose up" % e.returncode)

    port = pick_port(args.port)
    server = subprocess.Popen([VENV_PYTHON, "-m", "src.api", "--port", str(port)], cwd=ROOT,
                              env=dict(os.environ, PYTHONUTF8="1"), stdout=subprocess.DEVNULL)
    threading.Thread(target=announce, daemon=True,
                     args=(server, "http://127.0.0.1:%d" % port, not args.no_browser)).start()
    try:
        return server.wait()
    except KeyboardInterrupt:
        server.terminate()
        server.wait()
        say("Stopped")
        return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
