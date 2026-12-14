"""MSL sudo bridge for rootless hpc-sandbox pods, where setuid sudo cannot work ("sudo must be owned by uid 0 and have
the setuid bit set"). This daemon runs as the sandbox's root and executes ONLY the commands that NOPASSWD rules in
/etc/sudoers.d grant (to the agent user or ALL), e.g. /usr/local/bin/validate-root; the `sudo` client
(msl_sudo_client.py, installed as /usr/bin/sudo) sends it argv over a root-owned Unix socket. Like `sudo -n` with one
rule: the caller gets the command's output and exit code, nothing else, under a clean root environment."""
import base64, glob, json, os, re, socket, socketserver, subprocess

SOCK = "/run/msl-sudo/sock"
ENV = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME": "/root", "LANG": "C.UTF-8"}
RULE = re.compile(r"^(\S+)\s+\S+\s*=\s*(\([^)]*\)\s*)?NOPASSWD:\s*(.+)$")


def allowed() -> set[str]:
    cmds = set()
    for f in sorted(glob.glob("/etc/sudoers.d/*")):
        try:
            text = open(f).read()
        except OSError:
            continue
        for line in text.splitlines():
            m = RULE.match(line.strip())
            if m and m.group(1) in ("agent", "%agent", "ALL"):
                for c in m.group(3).split(","):
                    if c.strip():
                        cmds.add(c.strip().split()[0])
    return cmds


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            req = json.loads(self.rfile.readline())
            argv = [str(a) for a in req["argv"]]
            ok = allowed()
            if not argv or (argv[0] not in ok and os.path.realpath(argv[0]) not in ok):
                rc, out, err = 1, b"", f"sudo: a password is required (command not allowed: {argv[:1]})\n".encode()
            else:
                cwd = req.get("cwd") if os.path.isdir(req.get("cwd") or "") else "/"
                r = subprocess.run(argv, cwd=cwd, env=ENV, capture_output=True, timeout=float(req.get("timeout", 7200)))
                rc, out, err = r.returncode, r.stdout, r.stderr
        except Exception as e:  # noqa: BLE001
            rc, out, err = 1, b"", f"sudo bridge: {e}\n".encode()
        self.wfile.write((json.dumps({"rc": rc, "out": base64.b64encode(out).decode(),
                                      "err": base64.b64encode(err).decode()}) + "\n").encode())


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


if __name__ == "__main__":
    os.makedirs(os.path.dirname(SOCK), exist_ok=True)
    os.chmod(os.path.dirname(SOCK), 0o755)
    if os.path.exists(SOCK):
        os.unlink(SOCK)
    srv = Server(SOCK, Handler)
    os.chmod(SOCK, 0o666)
    srv.serve_forever()
