"""The simulator program: where it is, which version, how to call it."""

import functools
import json
import os
import subprocess
from pathlib import Path

from .workspace import Refused, digest

HERE = Path(__file__).resolve().parents[1]
BUILT = HERE / "engine" / "target" / "x86_64-unknown-linux-gnu" / "release" / "shoal-engine"
CORES = os.cpu_count() or 4
NICE = ["nice", "-n", "10"]


@functools.cache
def version():
    if not BUILT.exists():
        raise Refused("the simulator is not built yet: run engine/build.sh")
    return digest(BUILT.read_bytes())[:12]


def write_library(folder, library):
    for name, text in library.items():
        p = Path(folder) / name
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)


def explain(stderr, controller=None):
    """The simulator's own message, without file names."""
    text = stderr.strip().splitlines()[-1] if stderr.strip() else "the simulator stopped without a message"
    text = text.removeprefix("shoal-engine: ")
    while text.startswith("/") and ": " in text:
        text = text.split(": ", 1)[1]
    return text.replace("this scenario", "the task").replace("scenario:", "task:")


def call(args, timeout=600, nice=False):
    p = subprocess.run([*(NICE if nice else []), str(BUILT), *args], capture_output=True, text=True, timeout=timeout)
    if p.returncode:
        raise Refused(explain(p.stderr))
    return p.stdout


def run(folder, controller, library, scenario, seeds, noise="standard", jobs=None, trace=None, trace_every=0.5):
    """Run seeds now, in `folder`; returns the simulator's report."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_library(folder / "lib", library)
    (folder / "controller.json").write_text(json.dumps(controller))
    (folder / "scenario.json").write_text(json.dumps(scenario))
    args = ["run", "--library", str(folder / "lib"), "--controller", str(folder / "controller.json"), "--scenario", str(folder / "scenario.json"),
            "--seeds", seeds, "--noise", noise, "--json", "--quiet", "--jobs", str(jobs or CORES)]
    if trace:
        args += ["--trace", str(trace), "--trace-every", str(trace_every)]
    return json.loads(call(args))
