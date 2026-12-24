"""What runs: batches of trials and training of networks, here or on a cluster.

A job is a folder, .shoal/jobs/ID, with its inputs and a list of tasks. Each task is one call of the simulator that
writes one file. A finished task is taken in at once, so a job that stops keeps what it has done, and continues where
it was if the program restarts.
"""

import json
import re
import secrets
import shutil
import subprocess
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from . import clusters, engine, experiments
from .workspace import Refused, digest

HERE = "here"
WORKERS = max(1, engine.CORES - 4)
SMALL = 20  # seconds here: smaller batches are not worth a queue
LONGEST_HERE = 30 * 60  # seconds here: longer ones need a cluster, unless the user says otherwise
MOVE_AFTER = 8 * 60  # seconds in a queue without starting
LIVE = ("waiting", "running")


def ranges(seeds):
    """1,2,3,7 as "1-3,7"."""
    out, xs = [], sorted(seeds)
    for s in xs:
        if out and s == out[-1][1] + 1:
            out[-1][1] = s
        else:
            out.append([s, s])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


class Jobs:
    def __init__(self, book):
        self.book, self.w = book, book.w
        self.root = self.w.own / "jobs"
        self.all, self.lock, self.wake = {}, threading.RLock(), threading.Event()
        self.children = {}
        self.speed = 1.0  # measured cost over the estimate
        for p in self.root.glob("*/job.json"):
            try:
                j = json.loads(p.read_text())
            except ValueError:
                continue
            if j["state"] in LIVE and j["place"] == HERE:
                j["state"] = "waiting"
            self.all[j["id"]] = j
        for f in (self._work_here, self._watch_clusters):
            threading.Thread(target=f, daemon=True).start()

    # ------------------------------------------------------------------------------------------ the list

    def save(self, j):
        with self.lock:
            p = self.root / j["id"]
            p.mkdir(exist_ok=True)
            tmp = p / "job.tmp"
            tmp.write_text(json.dumps(j))
            tmp.replace(p / "job.json")
        self.w.touch()

    def public(self, j):
        return {k: v for k, v in j.items() if k not in ("tasks", "conditions")} | {"seconds": round((j.get("ended") or time.time()) - j["created"])}

    def listing(self, n=60):
        with self.lock:
            return [self.public(j) for j in sorted(self.all.values(), key=lambda j: -j["created"])[:n]]

    def get(self, i):
        if i not in self.all:
            raise Refused(f"there is no job {i}")
        return self.all[i]

    def of(self, path):
        return [self.public(j) for j in self.all.values() if j["path"] == path and j["state"] in LIVE]

    def follow(self, old, new):
        """A document was moved: its jobs go with it."""
        for j in self.all.values():
            if j["path"] == old or j["path"].startswith(old + "/"):
                j["path"] = new + j["path"][len(old):]
                self.save(j)

    def wait_for(self, i, timeout=50):
        end = time.time() + timeout
        while self.get(i)["state"] in LIVE and time.time() < end:
            self.w.wait(self.w.changes, min(5, max(0.1, end - time.time())))
        return self.public(self.get(i))

    # ------------------------------------------------------------------------------------------ starting

    def start_batch(self, path, place="auto", who="user", confirmed=False):
        """Run what is missing in an experiment."""
        if self.of(path):
            raise Refused("this experiment is already running")
        d, p, _rows, stored = experiments.current(self.book, path)
        want, tasks, conditions = experiments.seeds_wanted(p), [], []
        folder = {}
        for c in p["conditions"]:
            have = stored.get(c["key"], {}).get("trials", {})
            seeds = [s for s in want if str(s) not in have]
            if not seeds:
                continue
            i, text = c.pop("inputs"), {}
            for what in ("controller", "scenario"):
                text[what] = f"in/{what}-{digest(json.dumps(i[what], sort_keys=True))[:12]}.json"
                folder[text[what]] = json.dumps(i[what])
            folder.update({f"in/lib/{k}": v for k, v in i["library"].items()})
            c["inputs_kept"] = self.w.keep(json.dumps(i, sort_keys=True))
            each = i["scenario"]["robots"]["n"] * i["scenario"]["duration"] / i["scenario"].get("dt", 0.1) * experiments.SECONDS_PER_STEP * self.speed
            conditions.append(c)
            tasks.append((len(conditions) - 1, seeds, each, text, i["noise"]))
        if not tasks:
            raise Refused("every trial of this experiment is done already")
        self.book.keep_sources({s for c in conditions for s in c["sources"]})
        cost = sum(len(s) * e for _, s, e, _, _ in tasks)
        place = self.choose(place, cost, confirmed)
        # a few seconds per task here, so that stopping is quick and curves grow evenly; a few minutes on a cluster
        lot = 4 if place == HERE else max(60, cost / 1500)
        out = []
        for c, seeds, each, text, noise in tasks:
            n = max(1, min(200, int(lot / each)))
            for block, k in enumerate(range(0, len(seeds), n)):
                s = seeds[k : k + n]
                args = ["run", "--library", "in/lib", "--controller", text["controller"], "--scenario", text["scenario"], "--noise", noise, "--seeds", ranges(s), "--json", "--quiet"]
                out.append({"condition": c, "args": args, "cost": len(s) * each, "trials": len(s), "block": block})
        out.sort(key=lambda t: t["block"])
        for k, t in enumerate(out):
            t["k"] = k
        folder.setdefault("in/lib/.keep", "")
        return self._start({"kind": "batch", "path": path, "conditions": conditions, "tasks": out, "total": sum(t["trials"] for t in out), "unit": "trials", "cost": cost}, folder, place, who)

    def choose(self, place, cost, confirmed=False):
        """Where a job of `cost` core-seconds goes."""
        here = cost / WORKERS
        if place in ("auto", None, ""):
            if here <= SMALL:
                return HERE
            c = clusters.best()
            if c:
                return c["name"]
            place = HERE
        if place == HERE:
            if here > LONGEST_HERE and not confirmed:
                raise Refused(f"this takes about {here / 3600:.1f} hours on this computer. Open a connection to a cluster (Clusters shows how), or start it here yourself.")
            return HERE
        if place not in clusters.CLUSTERS:
            raise Refused(f"run it here, or on a cluster of clusters.json: {', '.join(clusters.CLUSTERS) or 'none yet'}")
        if not clusters.connected(place):
            raise Refused(f"{place} is not connected. In a terminal: {clusters.connect_command(place)}")
        return place

    def _start(self, j, files, place, who):
        j = {"id": "j-" + secrets.token_hex(6), **j, "place": place, "who": who, "state": "waiting", "done": 0, "created": time.time(), "started": None, "ended": None, "error": None, "note": "", "finished_tasks": []}
        p = self.root / j["id"]
        for name, text in files.items():
            (p / name).parent.mkdir(parents=True, exist_ok=True)
            (p / name).write_text(text)
        (p / "out").mkdir(exist_ok=True)
        (p / "log").mkdir(exist_ok=True)
        if place != HERE:
            try:
                j["slurm"] = clusters.submit(place, p, j["id"], j["tasks"], j.get("cpus"))
            except ConnectionError as e:
                shutil.rmtree(p)
                raise Refused(str(e)) from None
            j["queued"] = time.time()
        with self.lock:
            self.all[j["id"]] = j
        self.save(j)
        self.w.log(who, "started", j["path"], f"{j['total']:,} {j['unit']} on {'this computer' if place == HERE else place}")
        self.wake.set()
        return self.public(j)

    def stop(self, i, who="user"):
        j = self.get(i)
        if j["state"] not in LIVE:
            raise Refused("this job is not running")
        self._end(j, "stopped")
        for p in self.children.pop(i, set()):
            p.kill()
        if j["place"] != HERE:
            try:
                clusters.cancel(j["place"], j["slurm"])
                clusters.clean(j["place"], j["id"])
            except (ConnectionError, Refused) as e:
                j["error"] = f"It may still run on {j['place']}: {e}"
        self.w.log(who, "stopped", j["path"])
        return self.public(j)

    def _end(self, j, state, error=None):
        j.update(state=state, ended=time.time(), error=error)
        self.save(j)
        if state != "failed":
            shutil.rmtree(self.root / j["id"] / "in", ignore_errors=True)
            shutil.rmtree(self.root / j["id"] / "out", ignore_errors=True)
            for t in j["tasks"]:
                t.pop("args", None)
        if state == "done":
            self.w.log("program", "finished", j["path"], f"{j['done']:,} {j['unit']} in {time.time() - j['created']:.0f} s")
        self.save(j)

    # ------------------------------------------------------------------------------------------ taking results in

    def _take(self, j, ks):
        """Read the files of finished tasks and give them to the document they belong to."""
        found = []
        tasks = {t["k"]: t for t in j["tasks"]}
        for k in ks:
            report = json.loads((self.root / j["id"] / "out" / f"{k}.json").read_text())
            found.append((tasks[k], report))
        if j["kind"] == "batch":
            experiments.Results(self.w, j["path"]).add([(j["conditions"][t["condition"]], r) for t, r in found])
        elif j["kind"] == "evolution":
            from . import evolution

            for t, r in found:
                log = self.root / j["id"] / "log" / f"{t['k']}.txt"
                evolution.finish(self.book, j, t, r, log.read_text() if log.exists() else "")
        else:
            from . import training

            training.finish(self.book, j, found[0][1])
        j["finished_tasks"] += [t["k"] for t, _ in found]
        j["done"] += sum(t["trials"] for t, _ in found)
        self.save(j)

    # ------------------------------------------------------------------------------------------ here

    def _call(self, j, t):
        """One task on this computer. Returns its number, or the reason of its failure."""
        folder = self.root / j["id"]
        out = folder / "out" / f"{t['k']}.json"
        if out.exists() or j["state"] not in LIVE:
            return t["k"]
        evolve = t["args"][0] == "evolve"
        # several runs of an evolution share the cores
        extra = ["--threads", str(max(1, WORKERS // min(WORKERS, len(j["tasks"]))))] if evolve else ["--jobs", "1"]
        tmp = out.with_suffix(".tmp")
        with open(folder / "log" / f"{t['k']}.txt" if evolve else tmp, "w") as f:
            p = subprocess.Popen([*engine.NICE, str(engine.BUILT), *t["args"], *extra], cwd=folder, stdout=f, stderr=subprocess.PIPE, text=True)
            self.children.setdefault(j["id"], set()).add(p)
            err = p.communicate()[1]
            self.children.get(j["id"], set()).discard(p)
        if p.returncode:
            return engine.explain(err)
        (folder / "out" / f"{t['k']}.d" / f"run-{t.get('run', 1)}" / "result.json" if evolve else tmp).rename(out)
        return t["k"]

    def _work_here(self):
        with ThreadPoolExecutor(WORKERS) as pool:
            while True:
                j = next((j for j in sorted(self.all.values(), key=lambda j: j["created"]) if j["state"] == "waiting" and j["place"] == HERE), None)
                if j is None:
                    self.wake.wait(5)
                    self.wake.clear()
                    continue
                try:
                    self._run_here(pool, j)
                except Exception as e:  # noqa: BLE001 - whatever happens, the queue goes on
                    traceback.print_exc()
                    self._end(j, "failed", str(e))

    def _run_here(self, pool, j):
        j.update(state="running", started=j["started"] or time.time())
        self.save(j)
        left = [t for t in j["tasks"] if t["k"] not in j["finished_tasks"]]
        t0, cost = time.time(), sum(t["cost"] for t in left)
        running, ready, last, seen = {pool.submit(self._call, j, t) for t in left}, [], 0, 0
        while running:
            done, running = wait(running, timeout=1, return_when=FIRST_COMPLETED)
            for f in done:
                r = f.result()
                if isinstance(r, str) and j["state"] in LIVE:
                    for x in running:
                        x.cancel()
                    for p in self.children.pop(j["id"], set()):
                        p.kill()
                    self._end(j, "failed", r)
                    return
                ready.append(r)
            if j["state"] not in LIVE:
                for x in running:
                    x.cancel()
                return
            if j["kind"] != "batch" and time.time() - seen > 2:
                seen = time.time()
                self.w.touch()  # curves of what is under way
            if ready and (not running or time.time() - last > 2):
                self._take(j, ready)
                ready, last = [], time.time()
        if j["kind"] == "batch" and cost > 20:  # what a trial really costs here, for the next estimates
            self.speed = min(5, max(0.2, self.speed * (time.time() - t0) * min(WORKERS, len(left)) / cost))
        self._end(j, "done")

    # ------------------------------------------------------------------------------------------ on clusters

    def _watch_clusters(self):
        while True:
            for j in [j for j in list(self.all.values()) if j["state"] in LIVE and j["place"] != HERE]:
                try:
                    self._look(j)
                    j["note"] = ""
                except ConnectionError as e:
                    note = f"{e}. The job goes on there; open the connection again to bring the results back."
                    if j["note"] != note:
                        j["note"] = note
                        self.save(j)
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    self._end(j, "failed", str(e))
            time.sleep(10)

    def _look(self, j):
        folder = self.root / j["id"]
        state = clusters.look(j["place"], j["slurm"])
        clusters.fetch(j["place"], j["id"], folder)
        if j["kind"] != "batch":
            clusters.fetch_logs(j["place"], j["id"], folder)
        have = {int(m[1]) for p in (folder / "out").glob("*.json") if (m := re.fullmatch(r"(\d+)\.json", p.name))}
        new = sorted(have - set(j["finished_tasks"]))
        if j["state"] not in LIVE:
            return
        if (state["running"] or new) and j["state"] == "waiting":
            j.update(state="running", started=time.time())
        if new:
            self._take(j, new)
        if len(j["finished_tasks"]) == len(j["tasks"]):
            clusters.clean(j["place"], j["id"])
            self._end(j, "done")
            return
        left = [t for t in j["tasks"] if t["k"] not in j["finished_tasks"]]
        if state["running"] + state["waiting"] == 0:
            # it left the queue without finishing: once more, then say why
            # (an evolution that ran out of time goes on from where it was, as often as needed within reason)
            if j.get("again", 0) >= (6 if j["kind"] == "evolution" else 1):
                why = clusters.last_words(j["place"], j["id"])
                clusters.clean(j["place"], j["id"])
                self._end(j, "failed", f"{len(left)} of {len(j['tasks'])} parts did not finish on {j['place']}. {why}")
                return
            j.update(again=int(j.get("again", 0)) + 1, slurm=clusters.submit(j["place"], folder, j["id"], left, j.get("cpus")), queued=time.time())
        elif j["state"] == "waiting" and time.time() - j["queued"] > MOVE_AFTER and not j.get("moved"):
            other = clusters.best(exclude=(j["place"],))
            if other and other["idle"] >= 32:
                clusters.cancel(j["place"], j["slurm"])
                slurm = clusters.submit(other["name"], folder, j["id"], left, j.get("cpus"))
                self.w.log("program", "moved a job", j["path"], f"from {j['place']}, where it waited, to {other['name']}")
                j.update(moved=True, place=other["name"], slurm=slurm, queued=time.time())
        self.save(j)
