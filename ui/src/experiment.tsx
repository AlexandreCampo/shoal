import { useEffect, useMemo, useState } from "preact/hooks";
import { MessageCircle, Play, Plus, X } from "lucide-preact";
import { act, type Choice, fmt, type Live, nameOf, type Overview, span } from "./api";
import { Editor, Problems } from "./editor";
import { AddFigure, Figure, type Fields, nameParam, Numbers, type Spec, Values } from "./figures";
import { Chooser, JobLine, Try } from "./pages";
import { refer, useView } from "./point";
import { ask, attempt, Button, Line, Num, PickList, Pop, Segments } from "./ui";

type Vary = { parameter: string; values?: number[]; from?: number; to?: number; steps?: number; scale?: string };
const KINDS: [string, string, string][] = [
  ["curve", "Curve", "Mean and SD against a varied parameter"], ["distribution", "Distribution", "One dot per trial, for results that may split in groups"], ["histogram", "Histogram", "How trials are spread"],
  ["bars", "Bars", "Mean and SD for a few conditions"], ["map", "Map", "Two varied parameters, colour for the mean"], ["time", "Over time", "Mean and SD during the trial"], ["scatter", "One measure against another", "One point per trial"],
];

/** An experiment: what is compared, what is varied, what is wanted, and what came out. */
export function ExperimentPage({ live, all, onAsk }: { live: Live; all: Overview; onAsk: (text: string) => void }) {
  const doc = live.doc!, info = doc.info;
  const [mode, setMode] = useState<"batch" | "one" | "text">("batch");
  const [place, setPlace] = useState("auto");
  const [which, setWhich] = useState(0);
  const [table, setTable] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [parameters, setParameters] = useState<any>({});
  const d = useMemo(() => { try { return JSON.parse(doc.text); } catch { return null; } }, [doc.text]);
  useEffect(() => { if (info) setParameters(info.parameters); }, [info]);
  const done = doc.results?.done ?? 0, wanted = doc.results?.wanted ?? 0, stamp = `${done}/${doc.results?.kept}/${doc.stamp}`;
  useEffect(() => {
    let off = false;
    if (done) act("results", { path: doc.path }).then((t) => !off && setTable(t)).catch(() => {});
    else setTable(null);
    return () => void (off = true);
  }, [stamp]);
  useView(() => d && `Shown: ${mode === "batch" ? "the plan of the batch" : mode === "one" ? "one trial" : "its text"}${done ? `, and its results (${done} of ${wanted} trials, ${(d.plots || []).length} figure${(d.plots || []).length === 1 ? "" : "s"})` : ", no results yet"}.`);
  if (!d) return <div class="edit"><Problems list={doc.problems} /><Editor label="Experiment" text={doc.text} language="json" onChange={(t) => live.save({ text: t })} /></div>;
  const put = (more: any, wait = 0) => live.save({ text: JSON.stringify({ ...d, ...more }, null, 2) }, wait);
  const controllers: Choice[] = d.controllers?.length ? d.controllers : [];
  const vary: Vary[] = d.vary || [], plots: Spec[] = d.plots || [];
  const job = doc.running?.[0];
  const ready = !!info && !job;
  const start = async (confirmed = false) => {
    setBusy(true);
    try {
      await live.flush();
      await act("run", { path: doc.path, place, confirmed });
    } catch (e: any) {
      if (/on this computer\. Open/.test(e.message)) {
        setBusy(false);
        if (await ask({ title: "A long run on this computer?", text: e.message, yes: "Run here" })) return start(true);
      } else await attempt(async () => { throw e; });
    }
    setBusy(false);
  };
  const measures: string[] = info?.measures || table?.measures || [];
  const varied: string[] = info?.varied || [];
  const free = Object.keys(parameters).filter((n) => !vary.some((v) => v.parameter === n));
  const axes: [string, string][] = [...(controllers.length > 1 ? [["controller", "controller"] as [string, string]] : []), ...varied.map((v) => [v, nameParam(v, {})] as [string, string])];
  const fields = (s: Spec): Fields => {
    const k = s.kind, none: [string, string] = ["", "none"];
    const over = k === "time" && table;
    return [
      { name: "title", label: "Title", kind: "text", wide: true },
      { name: "kind", label: "Kind", kind: "choice", options: KINDS.map(([a, b]) => [a, b]) },
      { name: "y", label: k === "histogram" ? "Measure" : "Vertical axis", kind: "text", about: `A measure or a formula with names in quotes. Measures: ${measures.join("; ")}${over ? "" : ""}`, wide: true },
      ...(k === "scatter" ? [{ name: "x_measure", label: "Horizontal axis", kind: "choice", options: measures.map((m) => [m, m]) } as Fields[number]] : k === "histogram" || k === "time" ? [] : [{ name: "x", label: "Horizontal axis", kind: "choice", options: axes } as Fields[number]]),
      ...(k === "map" ? [{ name: "y_axis", label: "Second parameter", kind: "choice", options: axes } as Fields[number]] : [{ name: "group", label: "Colours", kind: "choice", options: [none, ...axes] } as Fields[number]]),
      { name: "panel", label: "Panels", kind: "choice", options: [none, ...axes] },
      ...(["curve", "bars", "time", "distribution"].includes(k) ? [{ name: "spread", label: "Bars show", kind: "choice", options: [["sd", "± SD"], ["ci", "95% interval"], ["none", "nothing"]] } as Fields[number]] : []),
      { name: "y_label", label: "Name of the axis", kind: "text", wide: true },
      { name: "y_from", label: "From", kind: "number" }, { name: "y_to", label: "To", kind: "number" },
      ...(k === "curve" ? [{ name: "log_x", label: "Logarithmic", kind: "check" } as Fields[number], { name: "model.path", label: "Curve of a model", kind: "choice", options: [none, ...all.documents.filter((x) => x.kind === "model").map((x) => [x.path, x.title] as [string, string])] } as Fields[number]] : []),
      ...(k === "curve" && s.model?.path ? [{ name: "model.y", label: "its quantity", kind: "text" } as Fields[number], { name: "model.x", label: "its symbol for the axis", kind: "text" } as Fields[number]] : []),
    ];
  };
  const clean = (s: Spec) => { const n = { ...s }; if (n.model && !n.model.path) delete n.model; return n; };
  return (
    <div class="page">
      <Line many class="lead" value={d.description || ""} placeholder="What do you want to find out?" onSave={(v) => put({ description: v })} />
      <div class="setup">
        <div class="card">
          <h4>Task</h4>
          <Chooser docs={all.documents} section="tasks" choice={d.task?.path ? d.task : null} onChange={(c) => put({ task: tidy(c) })} placeholder="Choose a task…" />
        </div>
        <div class="card grow">
          <h4>{controllers.length > 1 ? "Controllers compared" : "Controller"}</h4>
          {controllers.map((c, k) => (
            <div class="row" key={k}>
              <Chooser docs={all.documents} section="controllers" choice={c} onChange={(n) => put({ controllers: controllers.map((x, j) => (j === k ? { ...tidy(n), ...(c.name && n.path === c.path ? { name: c.name } : {}) } : x)) })} placeholder="Choose a controller…" />
              {controllers.length > 1 && <input class="label" placeholder="name in figures" title="How it is called in figures" key={c.name} defaultValue={c.name || ""} onBlur={(e) => { const v = e.currentTarget.value.trim(); if (v !== (c.name || "")) put({ controllers: controllers.map((x, j) => { if (j !== k) return x; const { name: _, ...r } = x; return v ? { ...r, name: v } : r; }) }); }} />}
              {controllers.length > 1 && <button type="button" class="icon tiny" aria-label="Remove this controller" onClick={() => put({ controllers: controllers.filter((_, j) => j !== k) })}><X size={13} /></button>}
            </div>
          ))}
          {!controllers.length ? <Chooser docs={all.documents} section="controllers" choice={null} onChange={(c) => put({ controllers: [tidy(c)] })} placeholder="Choose a controller…" /> : <Button kind="small quiet" onClick={() => put({ controllers: [...controllers, { ...controllers[controllers.length - 1] }] })}><Plus size={13} />Compare with another</Button>}
        </div>
        <Segments value={mode} onPick={setMode} options={[["batch", "Batch"], ["one", "One trial"], ["text", "Text"]]} />
      </div>
      {mode === "text" && <><Problems list={doc.problems} /><Editor label="Experiment" text={doc.text} language="json" onChange={(t) => live.save({ text: t })} /></>}
      {mode === "one" && <div class="card">{controllers.length > 1 && <div class="which"><Segments value={String(Math.min(which, controllers.length - 1))} onPick={(k) => setWhich(Number(k))} options={controllers.map((c, k) => [String(k), info?.labels?.[k] || c.name || nameOf(c.path)] as [string, string])} /></div>}<Try tall docs={all.documents} controller={controllers[Math.min(which, controllers.length - 1)] || null} task={d.task?.path ? d.task : null} before={live.flush} /></div>}
      {mode === "batch" && (
        <div class="card batch">
          <div class="batch-plan">
            <h4>What to vary</h4>
            {vary.map((v, k) => <VaryRow key={v.parameter} v={v} label={nameParam(v.parameter, parameters)} unit={parameters[v.parameter]?.unit} onChange={(n) => put({ vary: vary.map((x, j) => (j === k ? n : x)) })} onRemove={() => put({ vary: vary.filter((_, j) => j !== k) })} />)}
            {!vary.length && <p class="quiet">Nothing yet: the batch repeats the same condition{controllers.length > 1 ? "s" : ""}.</p>}
            <Pop wide={360} button={(o, t) => <Button kind={`small ${o ? "on" : ""}`} disabled={!free.length} onClick={t}><Plus size={13} />Parameter</Button>}>
              {(close) => <PickList items={free.map((n) => ({ value: n, label: n.replace(/^(task|controller)\./, "").replace(/_/g, " "), note: [parameters[n]?.about, `now ${fmt(parameters[n]?.value)}${parameters[n]?.unit ? " " + parameters[n].unit : ""}`].filter(Boolean).join(", "), group: n.startsWith("task.") ? "Task" : "Controller" }))} onPick={(n) => {
                close();
                const p = parameters[n], x = p?.value ?? 1;
                put({ vary: [...vary, p?.low != null && p?.high != null && n !== "task.robots" ? { parameter: n, from: p.low, to: p.high, steps: 5 } : { parameter: n, values: n === "task.robots" ? [10, 20, 50] : [...new Set([+(x / 2).toPrecision(3), x, x * 2])] }] });
              }} />}
            </Pop>
            <div class="fields">
              <label title="Trials for each condition. 30 or more to compare means, 100 or more when trials may split in groups.">Trials per condition<Num whole value={d.trials ?? 1} low={1} high={200} onChange={(v) => put({ trials: Math.max(1, v) })} /></label>
              <label title="All conditions use the same seeds, from this one on.">First seed<Num whole value={d.first_seed ?? 1} onChange={(v) => put({ first_seed: Math.max(1, v) })} /></label>
              <label title="Errors of sensors and wheels">Noise<select value={d.noise || "standard"} onChange={(e) => put({ noise: e.currentTarget.value })}><option value="standard">standard</option><option value="hard">hard</option><option value="none">none</option></select></label>
              <label title="Needed for figures over time. Leave empty otherwise.">Record over time, every<span class="row tight"><Num value={d.series || null} placeholder="never" onChange={(v) => put({ series: v > 0 ? v : undefined })} />s{d.series ? <button type="button" class="icon tiny" aria-label="Do not record" onClick={() => put({ series: undefined })}><X size={12} /></button> : null}</span></label>
            </div>
          </div>
          <div class="batch-want">
            <h4>What you want to see</h4>
            <textarea class="want" placeholder="In your words: which figure, which comparison, which numbers. The assistant completes the plan, runs it and draws the figures." key={doc.path} defaultValue={d.wanted || ""} onBlur={(e) => e.currentTarget.value !== (d.wanted || "") && put({ wanted: e.currentTarget.value })} />
            <Problems list={doc.problems} />
            {info && <p class="facts"><b>{info.conditions}</b> condition{info.conditions > 1 ? "s" : ""}, <b>{info.trials.toLocaleString("en")}</b> trials{done ? <>, {done.toLocaleString("en")} done{done < wanted ? "" : " (all)"}</> : null}. {done < wanted && <>About {span((info.cost * (1 - done / (wanted || 1))) / 20 + 0.5)} on this computer.</>}</p>}
            {job ? <JobLine job={job} onStop={() => attempt(() => act("stop", { id: job.id }))} /> : (
              <div class="row">
                <Button kind="main" disabled={!d.task?.path || !controllers.length} onClick={async () => { await live.flush(); onAsk("Prepare this batch from what I want to see, run it, draw the figures and tell me what comes out."); }}><MessageCircle size={14} />Let the assistant do it</Button>
                <Button busy={busy} disabled={!ready || done >= wanted} onClick={() => start()} title={done >= wanted && wanted ? "Every trial is done. Change the plan to run more." : ""}><Play size={14} />Run as it is</Button>
                <select aria-label="Where to run" title="Where to run" value={place} onChange={(e) => setPlace(e.currentTarget.value)}><option value="auto">where it is best</option><option value="here">this computer</option>{all.clusters.map((c) => <option key={c}>{c}</option>)}</select>
              </div>
            )}
          </div>
        </div>
      )}
      {(done > 0 || plots.length > 0) && (
        <section class="results">
          <div class="row between"><h3>Results</h3><AddFigure kinds={KINDS} onAdd={(kind) => put({ plots: [...plots, { kind, title: "" }] })} /></div>
          <div class="figures">
            {done > 0 && plots.map((p, k) => <Figure key={k} path={doc.path} index={k} spec={p} stamp={stamp} fields={fields} onChange={(s) => put({ plots: plots.map((x, j) => (j === k ? clean(s) : x)) }, 200)} onRemove={() => put({ plots: plots.filter((_, j) => j !== k) })} />)}
            {!done && <p class="quiet">{plots.length} figure{plots.length > 1 ? "s" : ""} will be drawn when there are results.</p>}
          </div>
          {table && <details><summary>All numbers</summary><Numbers columns={["controller", ...table.varied, "n", ...table.measures.flatMap((m: string) => [m, "SD", "p"])]} rows={table.rows.map((r: any) => [r.controller, ...table.varied.map((v: string) => r.settings[v]), Math.max(...table.measures.map((m: string) => r.measures[m].n)), ...table.measures.flatMap((m: string) => [r.measures[m].mean, r.measures[m].sd, r.measures[m].p ?? null])])} /><p class="quiet">p: Mann-Whitney test against {controllers.length > 1 ? "the first controller at the same settings" : "the first row"}, not corrected for the number of comparisons.</p></details>}
          <h3>Notes</h3>
          <Line many class="notes-text" value={d.notes || ""} placeholder="What did you learn?" onSave={(v) => put({ notes: v })} />
        </section>
      )}
    </div>
  );
}

const tidy = (c: Choice): Choice => ({ path: c.path, ...(c.configuration ? { configuration: c.configuration } : {}), ...(c.values && Object.keys(c.values).length ? { values: c.values } : {}), ...(c.name ? { name: c.name } : {}) });

function VaryRow({ v, label, unit, onChange, onRemove }: { v: Vary; label: string; unit?: string; onChange: (v: Vary) => void; onRemove: () => void }) {
  const range = !v.values;
  return (
    <div class="vary" {...refer(`vary ${label}`, `what the batch varies: ${JSON.stringify(v)}`)}>
      <b title={v.parameter}>{label}</b>
      {range ? (
        <span class="row tight">from<Num value={v.from} onChange={(x) => onChange({ ...v, from: x })} />to<Num value={v.to} onChange={(x) => onChange({ ...v, to: x })} />in<Num whole value={v.steps} onChange={(x) => onChange({ ...v, steps: Math.max(1, x) })} />steps
          <select aria-label="Spacing" value={v.scale || "linear"} onChange={(e) => onChange({ ...v, scale: e.currentTarget.value === "log" ? "log" : undefined })}><option value="linear">evenly</option><option value="log">by ratio</option></select></span>
      ) : <Values value={v.values!} onChange={(x) => onChange({ parameter: v.parameter, values: x })} />}
      {unit && <i>{unit}</i>}
      <button type="button" class="link" onClick={() => onChange(range ? { parameter: v.parameter, values: list(v) } : { parameter: v.parameter, from: Math.min(...v.values!), to: Math.max(...v.values!), steps: v.values!.length })}>{range ? "as a list" : "as a range"}</button>
      <button type="button" class="icon tiny" aria-label={`Do not vary ${label}`} onClick={onRemove}><X size={13} /></button>
    </div>
  );
}
const list = (v: Vary) => { const n = Math.max(1, v.steps || 1), a = v.from ?? 0, b = v.to ?? 1; return [...new Set(Array.from({ length: n }, (_, i) => +(n === 1 ? a : v.scale === "log" && a > 0 ? a * Math.pow(b / a, i / (n - 1)) : a + ((b - a) * i) / (n - 1)).toPrecision(4)))]; };
