#!/bin/sh
''''exec "$(command -v python3 || echo /usr/local/bin/python3)" -I "$0" "$@" # '''
"""`sudo` replacement in rootless hpc-sandbox pods (see /opt/msl-sudo/daemon.py): `sudo [-n] [-u root] [--] cmd args`
runs cmd through the root-side bridge, which allows only the sudoers NOPASSWD commands."""
import base64, json, os, socket, sys

args = sys.argv[1:]
while args and args[0].startswith("-"):
    a = args.pop(0)
    if a == "--":
        break
    if a in ("-u", "-g", "-C", "-p", "-h"):
        args = args[1:]
if not args:
    sys.stderr.write("usage: sudo [-n] command [args]\n"); sys.exit(1)
try:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect("/run/msl-sudo/sock")
    s.sendall((json.dumps({"argv": args, "cwd": os.getcwd()}) + "\n").encode())
    buf = b""
    while not buf.endswith(b"\n"):
        chunk = s.recv(1 << 16)
        if not chunk:
            break
        buf += chunk
    r = json.loads(buf)
except Exception as e:  # noqa: BLE001
    sys.stderr.write(f"sudo: bridge unavailable ({e})\n"); sys.exit(1)
sys.stdout.buffer.write(base64.b64decode(r["out"])); sys.stdout.flush()
sys.stderr.buffer.write(base64.b64decode(r["err"])); sys.stderr.flush()
sys.exit(int(r["rc"]))
