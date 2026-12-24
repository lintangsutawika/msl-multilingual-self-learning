"""Guard (docs/port/infra-ownership.md S7): MSL owns its pool, fleet, trainer job and weight pushing. Nothing in src,
scripts, configs or tests imports, runs or points at harnessforge, and importing every src module loads none of it.
Provenance prose ("from harnessforge.x") is allowed; code is not."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CODE = re.compile(r"^\s*(from|import)\s+harnessforge\b|-m\s+harnessforge\b|third_party/harnessforge"
                  r"|hf-dev/train/harnessforge|[\"']harnessforge_src[\"']\s*:", re.M)
ALLOW = {Path(__file__).resolve(), REPO / "tests/infra/test_fleet.py"}   # the fleet test feeds a legacy key on purpose


def test_vendored_copy_is_gone():
    assert not (REPO / "third_party" / "harnessforge").exists()


def test_no_harnessforge_in_code_or_configs():
    bad = []
    for top in ("src", "scripts", "configs", "tests"):
        for f in (REPO / top).rglob("*"):
            if f.suffix not in (".py", ".sh", ".pbs", ".json", ".yaml", ".yml", ".toml") or f.resolve() in ALLOW:
                continue
            if "__pycache__" in f.parts:
                continue
            for m in CODE.finditer(f.read_text(errors="replace")):
                line = f.read_text(errors="replace")[:m.start()].count("\n") + 1
                bad.append(f"{f.relative_to(REPO)}:{line}: {m.group(0).strip()}")
    assert not bad, "harnessforge references:\n" + "\n".join(bad)


def test_importing_src_loads_no_harnessforge():
    code = r"""
import importlib, pkgutil, sys
sys.path.insert(0, sys.argv[1])
import src
failed = []
for m in pkgutil.walk_packages(src.__path__, "src."):
    if m.name.endswith("__main__"):
        continue
    try:
        importlib.import_module(m.name)
    except BaseException as e:   # optional deps (torch, harbor, platoon...) of this venv: not this test's business
        failed.append(m.name)
hf = sorted(n for n in sys.modules if n.split(".")[0] == "harnessforge")
print("HF", hf)
"""
    out = subprocess.run([sys.executable, "-c", code, str(REPO)], capture_output=True, text=True, timeout=300,
                         cwd="/", stdin=subprocess.DEVNULL)
    line = [l for l in out.stdout.splitlines() if l.startswith("HF ")]
    assert line, out.stdout[-2000:] + out.stderr[-2000:]
    assert line[-1] == "HF []", line[-1]
