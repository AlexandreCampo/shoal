import "./style.css";
import { Component, render } from "preact";
import { useEffect, useState } from "preact/hooks";
import { Activity, Copy, GitCommitHorizontal, History, MessageCircle, PanelLeft, Server } from "lucide-preact";
import { act, ago, fmt, folderOf, go, here, type Live, nameOf, type Overview, useDoc, useKept, useNews } from "./api";
import { Assistant } from "./assistant";
import { ExperimentPage } from "./experiment";
import { ModelPage } from "./model";
import { NetworkPage } from "./network";
import { EvolutionPage } from "./evolution";
import { AssemblyPage, JobLine, ProgramPage, TaskPage } from "./pages";
import { Icon } from "./icons";
import { useView } from "./point";
import { create, Tree } from "./tree";
import { attempt, Button, Messages, Pop, say } from "./ui";

const KIND: Record<string, string> = { program: "Program", network: "Neural network", assembly: "Assembly", task: "Task", experiment: "Experiment", evolution: "Evolution", model: "Model" };

function App() {
  const news = useNews();
  const [all, setAll] = useState<Overview | null>(null);
  const [error, setError] = useState("");
  const [at, setAt] = useState(here());
  const [tree, setTree] = useKept("tree", true);
  const [helper, setHelper] = useKept("assistant", false);
  const [request, setRequest] = useState<{ text: string; n: number } | null>(null);
  useEffect(() => { const f = () => { setAt(here()); setRequest(null); }; addEventListener("hashchange", f); return () => removeEventListener("hashchange", f); }, []);
  useEffect(() => { act("overview").then((o) => { setAll(o); setError(""); }).catch((e) => setError(e.message)); }, [news]);
  useEffect(() => { document.title = at ? `${nameOf(at)} · Shoal` : "Shoal"; }, [at]);
  if (!all) return <div class="wait">{error || "Opening the workspace…"}</div>;
  // the address of a configuration opens its document with that configuration
  const owner = all.documents.find((d) => d.configurations?.some((c) => c.path === at));
  const path = owner?.path || at, configuration = owner?.configurations!.find((c) => c.path === at)!.title;
  const kind = all.documents.find((d) => d.path === path)?.kind || "";
  const changed = all.documents.filter((d) => d.changed), jobs = all.jobs.filter((j) => j.state === "running" || j.state === "waiting");
  return (
    <div class={`app ${tree ? "" : "no-tree"} ${helper ? "with-helper" : ""}`}>
      <header class="top">
        <button type="button" class="icon" title={tree ? "Hide the documents" : "Show the documents"} aria-label="Documents" onClick={() => setTree(!tree)}><PanelLeft size={17} /></button>
        <a class="brand" href="#" title="Start page"><svg viewBox="0 0 46 26" aria-hidden><path d="M2 5l10 3.4L2 12l2.6-3.6z" /><path d="M10 14l10 3.4L10 21l2.6-3.6z" /><path class="lead" d="M20 6.5l12 4-12 4 3-4z" /><path d="M27 16l9 3-9 3 2.3-3z" /></svg>Shoal</a>
        <span class="gap" />
        {error && <span class="warn">{error}</span>}
        <Places jobs={jobs.length} all={all} />
        <Log all={all} />
        <Commit changed={changed.length} removed={all.removed} docs={changed} number={all.commits} />
        <Button kind={helper ? "on" : ""} onClick={() => setHelper(!helper)} title="Ask the assistant. It sees what is open"><MessageCircle size={15} />Assistant</Button>
      </header>
      {tree && <Tree all={all} at={at} />}
      <main>{at ? <Document key={path} path={path} configuration={configuration} all={all} onAsk={(text) => { setHelper(true); setRequest({ text, n: Date.now() }); }} /> : <Start all={all} />}</main>
      {helper && <Assistant path={path} kind={kind} request={request} onClose={() => setHelper(false)} />}
      <Messages />
    </div>
  );
}

function Document({ path, configuration, all, onAsk }: { path: string; configuration?: string; all: Overview; onAsk: (t: string) => void }) {
  const live = useDoc(path);
  const { doc } = live;
  useView(() => doc && `Open: ${path} (${KIND[doc.kind].toLowerCase()})${configuration ? `, with its configuration “${configuration}”` : ""}${doc.changed ? ", changed since the last commit" : ""}${doc.problems.length ? `. It has a problem: ${doc.problems[0].message}` : ""}`);
  if (!doc) return <div class="wait">{live.error || "Reading…"}{live.error && <Button onClick={() => go("")}>Start page</Button>}</div>;
  const Page: any = { program: ProgramPage, network: NetworkPage, assembly: AssemblyPage, task: TaskPage, experiment: ExperimentPage, evolution: EvolutionPage, model: ModelPage }[doc.kind];
  return (
    <>
      <div class="title">
        <div>
          <p class="crumbs">{folderOf(path).split("/").join(" / ")}</p>
          <h1><Icon kind={doc.kind} size={20} />{doc.title}</h1>
        </div>
        <p class="state">{KIND[doc.kind]}<br /><Versions path={doc.path} version={doc.version} changed={doc.changed} saving={live.saving} flush={live.flush} /></p>
      </div>
      {live.clash && <div class="clash"><p>This document was changed elsewhere while you were typing.</p><Button onClick={live.takeTheirs}>Show the other version</Button><Button onClick={live.keepMine}>Keep mine</Button></div>}
      {live.error && <div class="problems"><p>{live.error}</p></div>}
      <Shield key={path}><Page live={live as Live} all={all} onAsk={onAsk} configuration={configuration} versions={(p: string) => { const c = doc.configurations?.find((x) => x.path === p); return c && <Versions path={p} version={c.version || 0} changed={!!c.changed} />; }} /></Shield>
    </>
  );
}

/** A mistake in one page must not take the others with it. */
class Shield extends Component<{ children: any }, { error?: Error }> {
  state: { error?: Error } = {};
  componentDidCatch(error: Error) { console.error(error); this.setState({ error }); }
  render() { return this.state.error ? <div class="problems"><p>This page met a problem: {this.state.error.message}</p><Button onClick={() => this.setState({ error: undefined })}>Try again</Button></div> : this.props.children; }
}

function Versions({ path, version, changed, saving, flush }: { path: string; version: number; changed: boolean; saving?: boolean; flush?: () => Promise<void> }) {
  const [list, setList] = useState<any[] | null>(null);
  const [diff, setDiff] = useState<{ v: number; text: string } | null>(null);
  const label = saving ? "saving…" : version ? `version ${version}${changed ? ", changed since" : ""}` : "not committed yet";
  return (
    <Pop align="right" wide={460} onOpen={() => { setDiff(null); attempt(async () => setList((await act("history", { path })).versions)); }} button={(o, t) => <button type="button" class={`link ${o ? "on" : ""}`} onClick={t}><History size={12} />{label}</button>}>
      {(close) => (
        <div class="versions">
          {!list?.length && <p class="quiet">No version yet. Every change is saved on the disk; a commit gives it a number.</p>}
          {list?.map((v) => (
            <div key={v.version} class="version">
              <b>{v.version}</b><span>{v.message || "no message"}<small>{ago(v.time)}, commit {v.commit}{v.who !== "user" ? `, by ${v.who}` : ""}</small></span>
              <Button kind="small quiet" onClick={() => attempt(async () => setDiff({ v: v.version, text: (await act("difference", { path, version: v.version })).difference }))}>Compare</Button>
              <Button kind="small quiet" onClick={() => attempt(async () => { await flush?.(); await act("restore", { path, version: v.version }); close(); say(`Version ${v.version} is back. It becomes a new version at the next commit.`); })}>Restore</Button>
            </div>
          ))}
          {diff && (diff.text ? <pre class="diff">{diff.text.split("\n").slice(2).map((l, i) => <span key={i} class={l[0] === "+" ? "plus" : l[0] === "-" ? "minus" : l[0] === "@" ? "at" : ""}>{l + "\n"}</span>)}</pre> : <p class="quiet">Nothing differs from version {diff.v}.</p>)}
        </div>
      )}
    </Pop>
  );
}

function Commit({ changed, removed, docs, number }: { changed: number; removed: string[]; docs: { path: string; title: string; kind: string; version: number }[]; number: number }) {
  const [text, setText] = useState("");
  const n = changed + removed.length;
  return (
    <Pop align="right" wide={360} button={(o, t) => <Button kind={`${o ? "on" : ""} ${n ? "has" : ""}`} onClick={t} title="Give a version to everything"><GitCommitHorizontal size={16} />Commit{n ? <em>{n}</em> : null}</Button>}>
      {(close) => (
        <form class="commit" onSubmit={(e) => { e.preventDefault(); attempt(async () => { const r = await act("commit", { message: text }); setText(""); close(); say(`Commit ${r.commit}: ${r.changed.length} document${r.changed.length === 1 ? "" : "s"} got a new version.`); }); }}>
          {n ? (
            <>
              <input autoFocus placeholder="What changed? (optional)" value={text} onInput={(e) => setText(e.currentTarget.value)} />
              <div class="options short">{docs.map((d) => <button type="button" key={d.path} onClick={() => { close(); go(d.path); }}><span><Icon kind={d.kind} />{d.title}</span><small>{d.version ? `version ${d.version} → ${d.version + 1}` : "new"}</small></button>)}{removed.map((r) => <p key={r} class="quiet">removed: {r}</p>)}</div>
              <button class="btn main">Commit {n} document{n > 1 ? "s" : ""}</button>
            </>
          ) : <p class="quiet">Nothing changed since commit {number}.</p>}
        </form>
      )}
    </Pop>
  );
}

function Places({ jobs, all }: { jobs: number; all: Overview }) {
  const [s, setS] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const load = async (fresh = false) => { setBusy(true); await attempt(async () => setS(await act("cluster_status", { fresh }))); setBusy(false); };
  const recent = all.jobs.slice(0, 8);
  return (
    <Pop align="right" wide={470} onOpen={() => load()} button={(o, t) => <Button kind={`${o ? "on" : ""} ${jobs ? "live" : ""}`} onClick={t} title="What runs, and where it can run"><Server size={15} />{jobs ? `${jobs} running` : "Computers"}</Button>}>
      {() => (
        <div class="places">
          {recent.length > 0 && <><h5>Jobs</h5>{recent.map((j) => <div key={j.id}><button type="button" class="link" onClick={() => go(j.path)}>{nameOf(j.path)}</button><JobLine job={j} onStop={() => attempt(() => act("stop", { id: j.id }))} /></div>)}</>}
          <div class="row between"><h5>Computers</h5><Button kind="small quiet" busy={busy} onClick={() => load(true)}>Look again</Button></div>
          {s ? (
            <table>
              <tbody>
                <tr><td><i class="lamp on" /><b>this computer</b></td><td>{s.here.used_for_trials} of {s.here.cores} cores for trials</td><td /></tr>
                {s.clusters.map((c: any) => (
                  <tr key={c.name}>
                    <td><i class={`lamp ${c.connected && !c.error ? "on" : ""}`} /><b>{c.name}</b> <small>{c.about}</small></td>
                    <td>{c.connected ? c.error || `${fmt(c.idle)} of ${fmt(c.total)} cores free${c.running || c.waiting ? `; yours: ${c.running} running, ${c.waiting} waiting` : ""}` : <span class="quiet">not connected</span>}</td>
                    <td>{!c.connected && <button type="button" class="icon tiny" title={`Copy the command that connects:\n${c.connect}`} aria-label={`Copy the command for ${c.name}`} onClick={() => { navigator.clipboard.writeText(c.connect); say(`Copied. Run it in a terminal to connect ${c.name}.`); }}><Copy size={13} /></button>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : <p class="quiet">Looking…</p>}
          <p class="quiet">Batches of a few seconds run here. Longer ones go to the connected cluster with the most free cores.</p>
        </div>
      )}
    </Pop>
  );
}

const Entry = ({ e, close }: { e: Overview["recent"][number]; close?: () => void }) => (
  <div class="entry"><i class={`who ${e.who}`} title={e.who === "user" ? "you" : e.who}>{e.who === "user" ? "You" : e.who === "AI" ? "AI" : "·"}</i><span>{e.what} {e.path && <button type="button" class="link" onClick={() => { close?.(); go(e.path); }}>{nameOf(e.path)}</button>} {e.note && <small>{e.note}</small>}</span><time>{ago(e.time)}</time></div>
);

function Log({ all }: { all: Overview }) {
  const [list, setList] = useState<Overview["recent"]>(all.recent);
  return (
    <Pop align="right" wide={440} onOpen={() => attempt(async () => setList((await act("activity", { count: 150 })).entries))} button={(o, t) => <button type="button" class={`icon ${o ? "on" : ""}`} title="Who changed what" aria-label="Who changed what" onClick={t}><Activity size={16} /></button>}>
      {(close) => <div class="log"><h5>Who changed what</h5>{list.map((e, i) => <Entry key={i} e={e} close={close} />)}</div>}
    </Pop>
  );
}

function Start({ all }: { all: Overview }) {
  const seen = new Set<string>();
  const last = all.recent.filter((e) => e.path && all.documents.some((d) => d.path === e.path) && !seen.has(e.path) && seen.add(e.path)).slice(0, 6);
  return (
    <div class="start">
      <h1>Shoal</h1>
      <p class="lead">Controllers, tasks, experiments and models for robot swarms.</p>
      <div class="begin">
        {([["controllers", 0, "program", "Write a controller", "States in Python"], ["controllers", 1, "assembly", "Wire controllers", "Modules joined by wires"], ["tasks", 0, "task", "Set a task", "An arena and what is measured"], ["experiments", 0, "experiment", "Run an experiment", "One trial or a batch"], ["experiments", 1, "evolution", "Evolve a controller", "By lexicase selection"], ["models", 0, "model", "Write a model", "Equations in LaTeX"]] as [string, number, string, string, string][]).map(([s, k, icon, a, b]) => (
          <button type="button" key={a} onClick={() => create(s, k)}><Icon kind={icon} size={20} /><b>{a}</b><small>{b}</small></button>
        ))}
      </div>
      {last.length > 0 && <><h3>Lately</h3><div class="lately">{last.map((e) => { const d = all.documents.find((x) => x.path === e.path)!; return <button type="button" key={e.path} onClick={() => go(e.path)}><Icon kind={d.kind} /><span><b>{d.title}</b><small>{d.description || folderOf(d.path)}</small></span><time>{ago(e.time)}</time></button>; })}</div></>}
      <p class="quiet">Every change is saved at once in the folders you see on the left. A commit gives a version number to everything that changed.</p>
    </div>
  );
}

render(<App />, document.getElementById("app")!);
