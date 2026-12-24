"""Start Shoal: python3 start.py, then open http://127.0.0.1:8911/"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--port", type=int, default=8911)
    a.add_argument("--workspace", default=str(HERE / "workspace"), help="folder of the documents; made with the examples if it does not exist")
    o = a.parse_args()
    if not Path(o.workspace).exists():
        subprocess.run([sys.executable, str(HERE / "tools" / "make_starter.py"), o.workspace], check=True)
    from shoal.server import Server

    s = Server(o.workspace, o.port)
    print(f"Shoal: http://127.0.0.1:{o.port}/   documents: {s.actions.w.root}   for an AI: http://127.0.0.1:{o.port}/mcp", flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
