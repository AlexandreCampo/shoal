import { useEffect, useMemo, useState } from "preact/hooks";
import { Dices, Eye, Play, Plus, Save, X } from "lucide-preact";
import { act, fmt, go, type Live, nameOf, type Overview, type Params, span } from "./api";
import { Arena, type Recording } from "./arena";
import { Editor, Problems } from "./editor";
import { Figure } from "./figures";
import { caseWords } from "./fitness";
import { Icon } from "./icons";
import { Chooser, JobLine, useTypes } from "./pages";
import { bundle, SensePicker } from "./senses";
import { ask, attempt, Button, Line, Num, Picker, PickList, Pop, say, Segments } from "./ui";

type Evolve = { weights?: true | string[]; parameters?: Record<string, [number, number]>; wiring?: boolean; senses?: string[]; switches?: boolean };

/** Evolution of a controller: where it is judged, what may change, how long, and what came out. */
export function EvolutionPage({ live, all, onAsk }: { live: Live; all: Overview; onAsk: (t: string) => void }) {
  const doc = live.doc!;
  const [mode, setMode] = useState<"plan" | "text">("plan");
  const [place, setPlace] = useState("auto");
  const [can, setCan] = useState<{ kind_of_controller: string; networks: string[]; parameters: Params; switches: boolean; regulators: string[]; wiring: boolean; senses: string[] } | null>(null);
  const [task, setTask] = useState<any>(null);
  const palette = useTypes();
  const [found, setFound] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [seen, setSeen] = useState<{ run: number; seed: number; rec: Recording } | null>(null);
  const d = useMemo(() => { try { return JSON.parse(doc.text); } catch { return null; } }, [doc.text]);
  const news = JSON.stringify([doc.results, all.jobs.filter((j) => j.path === doc.path).map((j) => [j.state, j.done])]);
  const [tick, setTick] = useState(0);
  const job = doc.running?.[0];
  const known = all.documents.map((x) => x.path + x.version + x.changed).join();
  useEffect(() => { let off = false; setCan(null); if (d?.controller?.path) act("evolvable", { controller: d.controller }).then((r) => !off && setCan(r)).catch(() => {}); return () => void (off = true); }, [JSON.stringify(d?.controller), known]);
  useEffect(() => { let off = false; if (d?.task?.path) act("read", { path: d.task.path }).then((r) => !off && setTask(r)).catch(() => {}); else setTask(null); return () => void (off = true); }, [d?.task?.path, known]);
  useEffect(() => { if (!job) return; const t = setInterval(() => setTick((x) => x + 1), 2500); return () => clearInterval(t); }, [job?.id]);
  useEffect(() => { let off = false; act("results", { path: doc.path }).then((r) => !off && setFound(r)).catch(() => !off && setFound(null)); return () => void (off = true); }, [news, tick, doc.stamp]);
  if (!d) return <div class="edit"><Problems list={doc.problems} /><Editor label="Evolution" text={doc.text} language="json" onChange={(t) => live.save({ text: t })} /></div>;
  const put = (more: any, wait = 0) => live.save({ text: JSON.stringify({ ...d, ...more }, null, 2) }, wait);
  const e: Evolve = d.evolve || {}, change = (more: Evolve) => { const n: any = { ...e, ...more }; for (const k of Object.keys(n)) if (!n[k] || (Array.isArray(n[k]) && !n[k].length) || (typeof n[k] === "object" && !Array.isArray(n[k]) && !Object.keys(n[k]).length)) delete n[k]; put({ evolve: n }); };
  const fits: Record<string, any> = task?.info?.fitness || {}, f = fits[d.fitness];
  const info = doc.info, res = doc.results as any, par = e.parameters || {};
  const free = can ? Object.keys(can.parameters).filter((n) => !(n in par)) : [];
  const start = async (confirmed = false) => {
    setBusy(true);
    try { await live.flush(); await act("run", { path: doc.path, place, confirmed }); } catch (x: any) {
      if (/on this computer\. Open/.test(x.message)) { setBusy(false); if (await ask({ title: "A long run on this computer?", text: x.message, yes: "Run here" })) return start(true); } else say(x.message, { bad: true });
    }
    setBusy(false);
  };
  const watch = (run: number, seed: number) => attempt(async () => setSeen({ run, seed, rec: await act("replay_evolved", { path: doc.path, run, seed }) }));
  const keep = async (run: number) => {
    const n = await ask({ title: `Keep the controller of run ${run}`, text: onlyValues ? `It becomes a configuration of ${nameOf(d.controller.path)}.` : `It becomes a new controller beside ${nameOf(d.controller.path)}.`, field: "Name", value: `${nameOf(d.controller.path)} evolved`.replace(onlyValues ? `${nameOf(d.controller.path)} ` : "", ""), yes: "Keep" });
    if (!n) return;
    const r = await attempt(() => act("keep_evolved", { path: doc.path, run, name: n }));
    if (r) say(r.kept === "configuration" ? `Kept as the configuration ${n} of ${nameOf(r.controller)}.` : `Kept as ${nameOf(r.controller)}.`);
  };
  const onlyValues = !e.weights && !e.wiring && !e.switches;
  const range = (n: string): [number, number] => { const p = can!.parameters[n], v = p.value ?? 1; return p.low != null && p.high != null && p.high > p.low ? [p.low, p.high] : v > 0 ? [+(v / 4).toPrecision(2), +(v * 4).toPrecision(2)] : v < 0 ? [v * 4, 0] : [0, 1]; };
  const rows = found?.runs || [], best = rows.length ? [...rows].sort((a: any, b: any) => (b.counts ? b.successes - a.successes : 0))[0].run : null;
  return (
    <div class="page">
      <Line many class="lead" value={d.description || ""} placeholder="What should evolution improve?" onSave={(v) => put({ description: v })} />
      <div class="setup">
        <div class="card grow">
          <h4>Controller to evolve</h4>
          <Chooser docs={all.documents} section="controllers" choice={d.controller?.path ? d.controller : null} onChange={(c) => put({ controller: c, ...(c.path !== d.controller?.path ? { evolve: {} } : {}) })} placeholder="Choose a controller…" />
        </div>
        <div class="card grow">
          <h4>Judged on</h4>
          <div class="row">
            <Chooser docs={all.documents} section="tasks" choice={d.task?.path ? d.task : null} onChange={(c) => put({ task: c, ...(c.path !== d.task?.path ? { fitness: "" } : {}) })} placeholder="Choose a task…" />
            {d.task?.path && <Picker value={d.fitness} placeholder="Choose a fitness function…" empty="This task has no fitness function yet." items={Object.entries(fits).map(([n, x]) => ({ value: n, label: n, note: x.cases.map(caseWords).join("; ") }))} onPick={(n) => put({ fitness: n })} extra={(close) => <Button kind="small quiet" onClick={() => { close(); go(d.task.path); }}><Plus size={13} />Write one in the task</Button>} />}
          </div>
          {f && <ul class="cases">{f.cases.map((c: any, k: number) => <li key={k}><Icon kind="fitness" size={12} />{caseWords(c)}</li>)}{f.conditions?.length > 0 && <li class="quiet">on {f.conditions.map((k: string) => k || "default values").join(" and ")}</li>}</ul>}
        </div>
        <Segments value={mode} onPick={setMode} options={[["plan", "Plan"], ["text", "Text"]]} />
      </div>
      {mode === "text" ? <><Problems list={doc.problems} /><Editor label="Evolution" text={doc.text} language="json" onChange={(t) => live.save({ text: t })} /></> : (
        <div class="card batch">
          <div class="batch-plan">
            <h4>What may change</h4>
            {!can && <p class="quiet">{d.controller?.path ? "Looking…" : "Choose a controller first."}</p>}
            {can && can.networks.map((n) => <label class="check wide" key={n}><input type="checkbox" checked={e.weights === true || !!(e.weights as string[] | undefined)?.includes(n)} onChange={(x) => { if (!n) return change({ weights: x.currentTarget.checked || undefined }); const now = e.weights === true ? can.networks : e.weights || []; change({ weights: x.currentTarget.checked ? [...now, n] : now.filter((q) => q !== n) }); }} />the weights of {n ? n.replace(/_/g, " ") : "the network"}</label>)}
            {can?.wiring && <label class="check wide"><input type="checkbox" checked={!!e.wiring} onChange={(x) => change({ wiring: x.currentTarget.checked || undefined })} />the wires between modules</label>}
            {can?.wiring && e.wiring && (
              <div class="also">it may also use {palette && bundle((e.senses || []).map((s) => ({ name: s, type: palette.sensors[s]?.split(":")[0] || "level" })), palette.bundles).map((r) => <span class="tag" key={r.key} title={r.key.replace(/\+/g, ", ")}>{r.label}<button type="button" class="icon tiny" aria-label={`Without ${r.label}`} onClick={() => change({ senses: e.senses!.filter((q) => !r.key.split("+").includes(q)) })}><X size={11} /></button></span>)}
                <Pop wide={300} button={(_, t) => <Button kind="small quiet" onClick={t}><Plus size={12} />sense</Button>}>{(close) => palette && <SensePicker palette={palette} without={[...(e.senses || []), ...can.senses]} onPick={(ns) => { close(); change({ senses: [...(e.senses || []), ...ns] }); }} />}</Pop></div>
            )}
            {(can?.switches || !!can?.regulators.length) && <label class="check wide"><input type="checkbox" checked={!!e.switches} onChange={(x) => change({ switches: x.currentTarget.checked || undefined })} />{can.regulators.length ? `the weights of ${can.regulators.join(" and ").replace(/_/g, " ")}${can.switches ? ", and of the wires to switches" : ""}` : "how strongly each wire switches a module"}</label>}
            {Object.entries(par).map(([n, r]) => (
              <div class="vary" key={n}>
                <b title={can?.parameters[n]?.about}>{n.replace(/_/g, " ").replace(/\./g, " › ")}</b>
                <span class="row tight">from<Num value={r[0]} onChange={(x) => change({ parameters: { ...par, [n]: [x, r[1]] } })} />to<Num value={r[1]} onChange={(x) => change({ parameters: { ...par, [n]: [r[0], x] } })} /></span>
                {can?.parameters[n] && <i>{can.parameters[n].unit ? `${can.parameters[n].unit}, ` : ""}now {fmt(can.parameters[n].value)}</i>}
                <button type="button" class="icon tiny" aria-label={`Do not change ${n}`} onClick={() => { const { [n]: _, ...rest } = par; change({ parameters: rest }); }}><X size={13} /></button>
              </div>
            ))}
            {can && free.length > 0 && <Pop wide={340} button={(o, t) => <Button kind={`small ${o ? "on" : ""}`} onClick={t}><Plus size={13} />Parameter</Button>}>{(close) => <PickList items={free.map((n) => ({ value: n, label: n.split(".").pop()!.replace(/_/g, " "), note: [can.parameters[n].about, `now ${fmt(can.parameters[n].value)}`].filter(Boolean).join(", "), group: n.includes(".") ? n.slice(0, n.lastIndexOf(".")).replace(/_/g, " ") : "" }))} onPick={(n) => { close(); change({ parameters: { ...par, [n]: range(n) } }); }} />}</Pop>}
          </div>
          <div class="batch-want">
            <h4>How</h4>
            <div class="fields">
              <label title="Where the first generation comes from">Start from<select value={d.start || "current"} onChange={(x) => put({ start: x.currentTarget.value })}><option value="current">the controller as it is</option><option value="random">random values</option></select></label>
              {([["population", "Controllers", "Controllers in each generation"], ["generations", "Generations", "Most generations of a run. A run ends sooner when its best succeeds on every trial and on 10 new ones."], ["trials", "Trials each", "New trials at each generation, the same for all controllers"], ["runs", "Independent runs", "Each gives one evolved controller"], ["test_trials", "Test trials", "Trials no run has seen, for the final comparison"]] as [string, string, string][]).map(([k, l, a]) => <label key={k} title={a}>{l}<Num whole value={d[k]} onChange={(v) => put({ [k]: Math.max(1, v) })} /></label>)}
            </div>
            <Problems list={doc.problems} />
            {info && <p class="facts"><b>{info.trials_per_run.toLocaleString("en")}</b> trials in each run at most. About {span(info.cost / 20 + 1)} on this computer{res?.done ? `, ${res.done} of ${res.wanted} runs done` : ""}.</p>}
            {job ? <JobLine job={job} onStop={() => attempt(() => act("stop", { id: job.id }))} /> : (
              <div class="row">
                <Button kind="main" busy={busy} disabled={!info || res?.done >= res?.wanted} onClick={() => start()}><Play size={14} />Evolve</Button>
                <Button onClick={async () => { await live.flush(); onAsk("Help me with this evolution: check that the fitness function separates good from bad controllers, set what may change and for how long, run it, and tell me what evolved."); }}>Let the assistant do it</Button>
                <select aria-label="Where to run" title="Where to run" value={place} onChange={(x) => setPlace(x.currentTarget.value)}><option value="auto">where it is best</option><option value="here">this computer</option>{all.clusters.map((c) => <option key={c}>{c}</option>)}</select>
              </div>
            )}
          </div>
        </div>
      )}
      {(rows.length > 0 || Object.values(found?.under_way || {}).some((n: any) => n > 0)) && (
        <section class="results">
          <h3>Results</h3>
          {found && !found.of_present_settings && <p class="stale">These runs were made with earlier settings. Evolve again to see the present ones.</p>}
          <div class="figures">
            <Figure path={doc.path} index={0} spec={{ kind: "", title: "Over the generations" }} stamp={`${tick}/${news}`} fields={() => []} onChange={() => {}} fixed />
            {rows.length > 0 && (
              <div class="figure">
                <h4>Tested on new trials</h4>
                <table class="runs">
                  <thead><tr><th>Run</th><th>{rows[0].counts ? "Success" : "Case"}</th><th>Before</th><th /></tr></thead>
                  <tbody>{rows.map((r: any) => (
                    <tr key={r.run} class={r.run === best && rows.length > 1 && r.counts ? "best" : ""} title={r.conditions.flatMap((q: any) => q.cases.map((c: any) => `${q.name ? q.name + ", " : ""}${c.case}: ${fmt(c.mean)}, before ${fmt(c.mean_before)}`)).join("\n")}>
                      <td>{r.run}</td>
                      <td>{r.counts ? <><b>{r.successes}</b> of {r.trials}</> : r.conditions[0].cases.map((c: any) => <b key={c.case}>{fmt(c.mean)} </b>)}<small>{r.generations} generation{r.generations > 1 ? "s" : ""}{r.stopped_early ? ", solved" : ""}</small></td>
                      <td>{r.counts ? r.before : r.conditions[0].cases.map((c: any) => fmt(c.mean_before)).join(", ")}</td>
                      <td><span class="row tight"><Button kind="small quiet" onClick={() => watch(r.run, 1001)}><Eye size={13} />Watch</Button><Button kind="small" onClick={() => keep(r.run)}><Save size={13} />Keep…</Button></span></td>
                    </tr>
                  ))}</tbody>
                </table>
                {f && <p class="quiet">Each case, mean over the test trials of the {rows.length > 1 ? "best run" : "run"}: {rows.find((r: any) => r.run === best)?.conditions.map((q: any) => q.cases.map((c: any) => `${c.case.split(":")[0]} ${fmt(c.mean)} (before ${fmt(c.mean_before)})`).join("; ")).join(" · ")}.</p>}
              </div>
            )}
            {seen && <div class="figure"><div class="row between"><h4>Run {seen.run}, seed {seen.seed}</h4><span class="row tight"><button type="button" class="icon" title="Another trial" aria-label="Another trial" onClick={() => watch(seen.run, seen.seed + 1)}><Dices size={15} /></button><button type="button" class="icon" title="Close" aria-label="Close" onClick={() => setSeen(null)}><X size={15} /></button></span></div><Arena rec={seen.rec} /></div>}
          </div>
          <h3>Notes</h3>
          <Line many class="notes-text" value={d.notes || ""} placeholder="What did you learn?" onSave={(v) => put({ notes: v })} />
        </section>
      )}
    </div>
  );
}
