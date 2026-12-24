import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src" / "pool", REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
