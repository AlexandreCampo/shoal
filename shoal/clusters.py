"""Computing clusters that use Slurm, through connections the user has opened. Nothing here ever logs in.

The user lists the clusters in clusters.json (clusters.example.json shows how) and opens a shared connection in a terminal
(the page shows the command). Everything goes through it. Files go to a private folder of the cluster's scratch space,
readable by the user alone.
"""

import json
import os
import re
import shlex
import subprocess
import threading
import time
from pathlib import Path

from . import engine
from .workspace import Refused

SSH = ["-o", "ControlPath=~/.ssh/cm-%C", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
CONFIG = Path(os.environ.get("SHOAL_CLUSTERS") or Path(__file__).resolve().parents[1] / "clusters.json")
CLUSTERS = json.loads(CONFIG.read_text()) if CONFIG.exists() else {}
MOST_ELEMENTS = 200  # jobs of one batch in a cluster's queue
_seen, _status, _lock = {}, {}, threading.Lock()


def connect_command(name):
    return f"ssh -o ControlMaster=auto -o ControlPath=~/.ssh/cm-%C -o ControlPersist=12h {name}"


def connected(name):
    """Whether the user's shared connection is open and answers. The answer is kept 30 s."""
    t, ok = _seen.get(name, (0, False))
    if time.time() - t < 30:
        return ok
    try:
        ok = subprocess.run(["ssh", "-o", "ControlPath=~/.ssh/cm-%C", "-O", "check", name], capture_output=True, timeout=10).returncode == 0
        ok = ok and subprocess.run(["ssh", *SSH, name, "true"], capture_output=True, timeout=15, stdin=subprocess.DEVNULL).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    _seen[name] = (time.time(), ok)
    return ok


def remote(name, command, timeout=60):
    try:
        p = subprocess.run(["ssh", *SSH, name, "bash -lc " + shlex.quote("umask 077; " + command)], capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        _seen[name] = (time.time(), False)
        raise ConnectionError(f"{name} does not answer") from None
    if p.returncode == 255:
        _seen[name] = (time.time(), False)
        raise ConnectionError(f"the connection to {name} is closed")
    if p.returncode:
        raise Refused(f"{name}: {(p.stderr or p.stdout).strip()[-300:]}")
    return p.stdout


def copy(name, sources, dest, back=False, only=None):
    args = ["rsync", "-a", "--timeout=30", "--chmod=Du=rwx,Dgo=,Fu=rwX,Fgo=", "-e", "ssh " + " ".join(SSH)]
    for x in only or []:
        args.append(f"--include={x}")
    if only:
        args.append("--exclude=*")
    args += [f"{name}:{sources}", str(dest)] if back else [*map(str, sources), f"{name}:{dest}"]
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise ConnectionError(f"copying with {name} takes too long") from None
    if p.returncode in (10, 12, 30, 35, 255):
        _seen[name] = (time.time(), False)
        raise ConnectionError(f"the connection to {name} was lost")
    if p.returncode:
        raise Refused(f"copy with {name}: {p.stderr.strip()[-300:]}")


def base(name):
    """Our private folder in the cluster's shared scratch space."""
    c = CLUSTERS[name]
    if "base" not in c:
        out = remote(name, f'd="{c["scratch"]}"; test -d "$d" && test -w "$d" && echo "$d" || true').strip().splitlines()
        if not out or not re.fullmatch(r"(/[A-Za-z0-9._-]+)+", out[-1]):
            raise Refused(f"{name}: the scratch folder of clusters.json is missing or closed to you")
        c["base"] = out[-1].rstrip("/") + "/shoal"
    return c["base"]


def status(name, fresh=60):
    """Connection, partition, free cores and our jobs."""
    with _lock:
        s = _status.get(name)
    if s and time.time() - s["checked"] < fresh:
        return s
    s = {"name": name, "about": CLUSTERS[name]["about"], "connected": connected(name), "connect": connect_command(name), "checked": time.time()}
    if s["connected"]:
        try:
            out = remote(name, "sinfo -h -o '%P|%a|%C|%l'; echo --; squeue -u $USER -h -r -o '%T'", 40)
            queues, _, mine = out.partition("--")
            rows = {r[0].rstrip("*"): r for r in (line.strip().split("|") for line in queues.splitlines()) if len(r) == 4}
            part = next(p for p in CLUSTERS[name]["partitions"] if p in rows and rows[p][1] == "up")
            _a, idle, _o, total = (int(x) for x in rows[part][2].split("/"))
            s.update(partition=part, idle=idle, total=total, running=mine.count("RUNNING"), waiting=mine.count("PENDING"))
        except (ConnectionError, Refused, StopIteration, ValueError) as e:
            s.update(error=str(e) or "no open queue", connected=not isinstance(e, ConnectionError))
    with _lock:
        _status[name] = s
    return s


def all_status(fresh=60):
    out = [None] * len(CLUSTERS)

    def one(k, n):
        out[k] = status(n, fresh)

    ts = [threading.Thread(target=one, args=(k, n), daemon=True) for k, n in enumerate(CLUSTERS)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    return [s for s in out if s]


def best(exclude=()):
    """The open cluster with the most free cores, or None."""
    ready = [s for s in all_status() if s["connected"] and s.get("partition") and s["name"] not in exclude]
    return max(ready, key=lambda s: s["idle"], default=None)


SCRIPT = """#!/bin/bash
#SBATCH --job-name=shoal
#SBATCH --partition={partition}
#SBATCH --array=1-{elements}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem-per-cpu=700
#SBATCH --time={minutes}
#SBATCH --output=log/%a.log
umask 077
sed -n "${{SLURM_ARRAY_TASK_ID}}p" {groups} | tr ';' '\\n' | while read -r k rest; do
  [ -f "out/$k.json" ] && continue
  if [ "${{rest%% *}}" = evolve ]; then
    ../bin/shoal-engine-{version} $rest --threads "$SLURM_CPUS_PER_TASK" > "log/$k.txt" < /dev/null && mv out/$k.d/run-*/result.json "out/$k.json"
  else
    ../bin/shoal-engine-{version} $rest --jobs "$SLURM_CPUS_PER_TASK" > "out/$k.tmp" < /dev/null && mv "out/$k.tmp" "out/$k.json"
  fi
done
"""


def submit(name, folder, job_id, tasks, cpus=None):
    """Send a job's folder and queue its tasks. Returns the Slurm job number."""
    s = status(name)
    if not s["connected"] or not s.get("partition"):
        raise ConnectionError(s.get("error") or f"{name} is not connected")
    c, root = CLUSTERS[name], base(name)
    cpus = cpus or c["cpus"]
    tasks = sorted(tasks, key=lambda t: -t["cost"])
    n = min(MOST_ELEMENTS, len(tasks), max(1, int(sum(t["cost"] for t in tasks) / cpus / 60) + 1))
    if tasks[0]["args"][0] == "evolve":
        n = min(MOST_ELEMENTS, len(tasks))  # each run on cores of its own
    groups = [[] for _ in range(n)]
    for t in tasks:  # the longest first, each to the element with the least to do
        min(groups, key=lambda g: sum(x["cost"] for x in g)).append(t)
    longest = max(sum(t["cost"] for t in g) for g in groups) / cpus / 60
    minutes = min(2880, max(15, int(6 * longest) + 5))
    stamp = f"groups-{int(time.time())}.txt"
    folder = Path(folder)
    (folder / stamp).write_text("\n".join(";".join(f"{t['k']} {' '.join(t['args'])}" for t in g) for g in groups) + "\n")
    (folder / "job.sh").write_text(SCRIPT.format(partition=s["partition"], elements=n, cpus=cpus, minutes=minutes, groups=stamp, version=engine.version()))
    there = f"{root}/{job_id}"
    have = remote(name, f"mkdir -p {root}/bin {there}/out {there}/log; test -x {root}/bin/shoal-engine-{engine.version()} && echo yes || true")
    if "yes" not in have:
        copy(name, [engine.BUILT], f"{root}/bin/shoal-engine-{engine.version()}")
    copy(name, [folder / "in", folder / stamp, folder / "job.sh"], f"{there}/")
    out = remote(name, f"cd {there} && sbatch --parsable job.sh").strip().splitlines()
    if not out or not out[-1].split(";")[0].isdigit():
        raise Refused(f"{name} did not accept the job: {' '.join(out)[-200:]}")
    return out[-1].split(";")[0]


def look(name, slurm):
    """How many elements of a job run and wait."""
    out = remote(name, f"squeue -j {int(slurm)} -h -r -o %T 2>/dev/null || true").split()
    return {"running": sum(x in ("RUNNING", "COMPLETING") for x in out), "waiting": sum(x in ("PENDING", "CONFIGURING", "REQUEUED") for x in out)}


def fetch(name, job_id, folder):
    copy(name, f"{base(name)}/{job_id}/out/", f"{folder}/out/", back=True, only=["*.json"])


def fetch_logs(name, job_id, folder):
    copy(name, f"{base(name)}/{job_id}/log/", f"{folder}/log/", back=True, only=["*.txt"])


def cancel(name, slurm):
    remote(name, f"scancel {int(slurm)}")


def last_words(name, job_id):
    """The end of the logs that say something, to explain a failure."""
    return remote(name, f"cd {base(name)}/{job_id}/log && for f in $(ls -t | head -3); do tail -n 3 $f; done").strip()[-400:]


def clean(name, job_id):
    """Remove the folder of a finished job, one that this program made."""
    if re.fullmatch(r"j-[0-9a-f]{12}", job_id):
        remote(name, f"rm -rf {base(name)}/{job_id}")


if __name__ == "__main__":
    print(json.dumps(all_status(), indent=1))
