"""Make a workspace with the example documents.

    python3 tools/make_starter.py [WORKSPACE]

Nothing that exists is overwritten.
"""

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from shoal.workspace import Workspace  # noqa: E402

root = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "workspace")
for source in sorted(p for p in (HERE / "examples").rglob("*") if p.is_file()):
    target = root / source.relative_to(HERE / "examples")
    if target.exists():
        print("kept", target.relative_to(root))
        continue
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)

w = Workspace(root)
if not w.commits():
    w.commit("Starting documents", who="program")
print("workspace:", w.root)
