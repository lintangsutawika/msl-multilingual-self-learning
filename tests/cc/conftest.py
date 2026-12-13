import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "src" / "rollout", REPO / "src" / "relay", REPO / "scripts" / "port"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
