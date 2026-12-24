import { useEffect, useMemo, useState } from "preact/hooks";
import { ChevronRight, GraduationCap, Plus, X } from "lucide-preact";
import { bundle, SensePicker } from "./senses";
import { act, type Choice, fmt, type Job, type Live, nameOf, type Overview, useKept, useNews } from "./api";
import { Editor, Problems } from "./editor";
import { Chooser, evolve, JobLine, Stretched, Try, useTypes } from "./pages";
import { Icon } from "./icons";
import { Ports } from "./ports";
import { refer } from "./point";
import { ask, attempt, Button, Line, Num, PickList, Pop, Segments } from "./ui";
import { ROBOT } from "./wiring";

const ACTS = ["tanh", "sigmoid", "relu", "linear", "on/off", "gauss", "dead zone", "multiply", "accumulate"];
type Neuron = { bias: number; act: string; w: number[]; w_in?: number[]; scale?: number };

/** A network: its structure as a drawing one can change, its weights, and how to teach it. */
export function NetworkPage({ live, all }: { live: Live; all: Overview }) {
  const doc = live.doc!;
  const [task, setTask] = useKept<Choice | null>("task:" + doc.path, null);
  const [mode, setMode] = useState<"structure" | "text">("structure");
  const [unfolded, setUnfolded] = useState<string[]>([]);
  const palette = useTypes();
  const [at, setAt] = useState<{ layer: number; n: number } | null>(null); // layer -1: outputs
  useEffect(() => setAt(null), [doc.path]);
  const d = useMemo(() => { try { return JSON.parse(doc.text); } catch { return null; } }, [doc.text]);
  if (!d) return <div class="edit"><Problems list={doc.problems} /><Editor label="Network" text={doc.text} language="json" onChange={(t) => live.save({ text: t })} /></div>;
  const layers: any[] = d.layers || [], w = d.weights;
  const put = (n: any, wait = 0) => live.save({ text: JSON.stringify(n) }, wait);
  /** A change of structure: the weights no longer fit. */
  const rebuild = async (n: any) => {
    if (w && !(await ask({ title: "Change the structure?", text: "The weights belong to the present structure and will be cleared. Commit first if you want to come back to them.", yes: "Clear the weights", danger: true }))) return;
    const { weights: _, training: __, ...rest } = n;
    setAt(null);
    put(rest);
  };
  const neuron: Neuron | undefined = at && w ? (at.layer < 0 ? w.outputs[at.n] : w.layers[at.layer]?.[at.n]) : undefined;
  const from = at ? (at.layer < 0 ? (layers.length ? names(layers.length - 1, layers[layers.length - 1].neurons) : []) : at.layer === 0 ? d.inputs.map((i: any) => i.name) : names(at.layer - 1, layers[at.layer - 1].neurons)) : [];
  const setNeuron = (n: Neuron) => {
    const c = structuredClone(d);
    if (at!.layer < 0) c.weights.outputs[at!.n] = n;
    else c.weights.layers[at!.layer][at!.n] = n;
    put(c, 300);
  };
  const count = doc.info?.weights;
  return (
    <div class="split">
      <div class="edit">
        <div class="row between">
          <Segments value={mode} onPick={setMode} options={[["structure", "Structure"], ["text", "Text"]]} />
          {d.stretched && <Stretched />}
          <span class="quiet">{count != null && `${count.toLocaleString("en")} weights, ${w ? (d.evolved ? "evolved" : "trained") : "not trained yet"}`}<Button kind="quiet" onClick={() => evolve({ path: doc.path }, task)} title="Improve this network by evolution"><Icon kind="evolution" size={14} />Evolve…</Button></span>
        </div>
        <Problems list={doc.problems} />
        {mode === "text" ? <Editor label="Network" text={doc.text} language="json" onChange={(t) => live.save({ text: t })} /> : (
          <>
            <Line many class="lead" value={d.description || ""} placeholder="What is this network for?" onSave={(v) => put({ ...d, description: v })} />
            {palette && doc.info && <Ports name={doc.title} inputs={doc.info.inputs} outputs={doc.info.outputs} types={palette.wire_types} />}
            <Drawing d={d} at={at} onPick={setAt} />
            <div class="columns">
              <div class="card">
                <h4>Inputs</h4>
                {bundle<any>(d.inputs.map((i: any) => ({ type: "level", ...i })), palette?.bundles).map((r) => {
                  const line = (i: any, inner = false) => <div class={`chip ${inner ? "inner" : ""}`} key={i.name} title={palette?.sensors[i.reads?.source] || i.about}><span>{i.name.replace(/_/g, " ")}</span>{i.reads && i.reads.source !== i.name && <small>{i.reads.source}</small>}<button type="button" class="icon tiny" aria-label={`Remove ${i.name}`} onClick={() => rebuild({ ...d, inputs: d.inputs.filter((x: any) => x.name !== i.name) })}><X size={12} /></button></div>;
                  if (r.port) return line(r.port);
                  const open = unfolded.includes(r.key);
                  return <div key={r.key}><div class="chip"><button type="button" class="icon tiny" aria-label={`${open ? "Fold" : "Unfold"} ${r.label}`} onClick={() => setUnfolded(open ? unfolded.filter((k) => k !== r.key) : [...unfolded, r.key])}><ChevronRight size={12} class={open ? "down" : ""} /></button><span>{r.label}</span><button type="button" class="icon tiny" aria-label={`Remove ${r.label}`} title="Remove all of them" onClick={() => rebuild({ ...d, inputs: d.inputs.filter((x: any) => !r.members!.some((m) => m.name === x.name)) })}><X size={12} /></button></div>{open && r.members!.map((m) => line(m, true))}</div>;
                })}
                <Pop wide={300} button={(_, t) => <Button kind="small" onClick={t}><Plus size={13} />Sense</Button>}>
                  {(close) => palette && <SensePicker palette={palette} without={d.inputs.map((i: any) => i.name)} onPick={(ns) => { close(); rebuild({ ...d, inputs: [...d.inputs, ...ns.map((n) => ({ name: n, type: palette.sensors[n].split(":")[0], reads: { source: n } }))] }); }} />}
                </Pop>
              </div>
              <div class="card">
                <h4>Hidden layers</h4>
                {layers.map((l, k) => (
                  <div class="chip" key={k}>
                    <Num whole title="Neurons" value={l.neurons} low={1} high={64} onChange={(v) => rebuild({ ...d, layers: layers.map((x, j) => (j === k ? { ...x, neurons: Math.min(256, Math.max(1, v)) } : x)) })} />
                    <select aria-label="Activation" value={l.activation || "tanh"} onChange={(e) => rebuild({ ...d, layers: layers.map((x, j) => (j === k ? { ...x, activation: e.currentTarget.value } : x)) })}>{ACTS.map((a) => <option key={a}>{a}</option>)}</select>
                    <label class="check" title="Neurons also read their own values of the step before. Such a network has memory and cannot be distilled."><input type="checkbox" checked={!!l.recurrent} onChange={(e) => rebuild({ ...d, layers: layers.map((x, j) => (j === k ? { ...x, recurrent: e.currentTarget.checked } : x)) })} />memory</label>
                    <button type="button" class="icon tiny" aria-label="Remove this layer" onClick={() => rebuild({ ...d, layers: layers.filter((_, j) => j !== k) })}><X size={12} /></button>
                  </div>
                ))}
                {layers.length < 3 && <Button kind="small" onClick={() => rebuild({ ...d, layers: [...layers, { neurons: 8, activation: "tanh" }] })}><Plus size={13} />Layer</Button>}
              </div>
              <div class="card">
                <h4>Outputs</h4>
                {d.outputs.map((o: any, k: number) => <div class="chip" key={o.name} title={ROBOT[o.name]?.[1]}><span>{o.name}</span><button type="button" class="icon tiny" aria-label={`Remove ${o.name}`} onClick={() => rebuild({ ...d, outputs: d.outputs.filter((_: any, j: number) => j !== k) })}><X size={12} /></button></div>)}
                <Pop wide={260} button={(_, t) => <Button kind="small" onClick={t}><Plus size={13} />Order</Button>}>
                  {(close) => <PickList items={Object.entries(ROBOT).filter(([n]) => !d.outputs.some((o: any) => o.name === n)).map(([n, [, a]]) => ({ value: n, label: n, note: a }))} onPick={(n) => { close(); rebuild({ ...d, outputs: [...d.outputs, { name: n, type: ROBOT[n][0] }] }); }} />}
                </Pop>
              </div>
            </div>
            {neuron && at && (
              <div class="card">
                <h4>{at.layer < 0 ? `Output ${d.outputs[at.n].name}` : `Neuron ${at.n + 1} of layer ${at.layer + 1}`}</h4>
                <div class="weights">
                  <label>bias<Num by={0.1} value={neuron.bias} onChange={(v) => setNeuron({ ...neuron, bias: v })} /></label>
                  {neuron.w.map((x, k) => <label key={k}>{from[k]?.replace(/_/g, " ")}<Num by={0.1} value={x} onChange={(v) => setNeuron({ ...neuron, w: neuron.w.map((y, j) => (j === k ? v : y)) })} /></label>)}
                  {(neuron.w_in || []).map((x, k) => <label key={"i" + k}>{d.inputs[k].name.replace(/_/g, " ")}<Num by={0.1} value={x} onChange={(v) => setNeuron({ ...neuron, w_in: neuron.w_in!.map((y, j) => (j === k ? v : y)) })} /></label>)}
                </div>
              </div>
            )}
            {!w && <p class="quiet">Teach it on the right, or <button type="button" class="link" onClick={() => attempt(async () => { const r = await act("blank_weights", { path: doc.path }); put({ ...d, weights: r.weights }); })}>start from zero weights</button> and set them by hand.</p>}
          </>
        )}
      </div>
      <div class="side">
        <Teach live={live} all={all} d={d} />
        <Try docs={all.documents} controller={{ path: doc.path }} task={task} onTask={setTask} before={live.flush} broken={!doc.info || !w} />
      </div>
    </div>
  );
}

const names = (k: number, n: number) => Array.from({ length: n }, (_, i) => `neuron ${k + 1}.${i + 1}`);

function Teach({ live, all, d }: { live: Live; all: Overview; d: any }) {
  const doc = live.doc!, news = useNews();
  const [teacher, setTeacher] = useKept<Choice | null>("teacher:" + doc.path, null);
  const [task, setTask] = useKept<Choice | null>("lesson:" + doc.path, null);
  const [o, setO] = useKept("options:" + doc.path, { rounds: 8, trials: 10, epochs: 20 });
  const [job, setJob] = useState<Job | null>(null);
  const running = doc.running?.[0];
  useEffect(() => {
    if (running) act("job", { id: running.id }).then(setJob).catch(() => {});
    else setJob(null);
  }, [running?.id, news]);
  useEffect(() => {
    if (!running) return;
    const t = setInterval(() => act("job", { id: running.id }).then(setJob).catch(() => {}), 1000);
    return () => clearInterval(t);
  }, [running?.id]);
  const start = () => attempt(async () => { await live.flush(); await act("distil", { network: doc.path, teacher, task, options: { ...o, start: "scratch" } }); });
  return (
    <div class="card teach">
      <h4><GraduationCap size={16} />Teach it from another controller</h4>
      {d.evolved && <p>Evolved from {nameOf(d.evolved.from)} for <b>{d.evolved.fitness}</b> on {nameOf(d.evolved.task)}: success on {d.evolved.tested}.</p>}
      {d.training && <p>Learnt from <b>{nameOf(d.training.from)}</b> on {nameOf(d.training.task)}, {d.training.time}. Error {fmt(d.training.error)}: the mean squared difference between its orders and the teacher’s, each counted from −1 to 1.</p>}
      <div class="fields">
        <label>Teacher<Chooser docs={all.documents.filter((x) => x.path !== doc.path)} section="controllers" choice={teacher} onChange={setTeacher} placeholder="Choose a controller…" /></label>
        <label>On the task<Chooser docs={all.documents} section="tasks" choice={task} onChange={setTask} placeholder="Choose a task…" /></label>
      </div>
      <div class="row">
        <label class="seed" title="How many times it practises, corrected by the teacher">rounds<Num whole value={o.rounds} onChange={(v) => setO({ ...o, rounds: v })} /></label>
        <label class="seed">trials per round<Num whole value={o.trials} onChange={(v) => setO({ ...o, trials: v })} /></label>
        <span class="gap" />
        <Button kind="main" disabled={!teacher?.path || !task?.path || !!running || !doc.info} onClick={start}>{d.weights ? "Teach again" : "Teach"}</Button>
      </div>
      {job && <JobLine job={job} onStop={() => attempt(() => act("stop", { id: job.id }))} />}
    </div>
  );
}

/** Layers from left to right. Blue adds, orange takes away, and the thicker the stronger. */
function Drawing({ d, at, onPick }: { d: any; at: { layer: number; n: number } | null; onPick: (a: { layer: number; n: number } | null) => void }) {
  const layers: any[] = d.layers || [], w = d.weights, many = 16;
  const cols: { labels: string[]; n: number }[] = [{ labels: d.inputs.map((i: any) => i.name), n: d.inputs.length }, ...layers.map((l) => ({ labels: [], n: l.neurons })), { labels: d.outputs.map((o: any) => o.name), n: d.outputs.length }];
  const H = Math.max(150, Math.min(many, Math.max(...cols.map((c) => c.n))) * 21 + 20), L = 118, R = 72, W = 640;
  const x = (c: number) => L + (c * (W - L - R)) / (cols.length - 1);
  const y = (c: number, i: number) => { const n = Math.min(many, cols[c].n); return H / 2 + (i - (n - 1) / 2) * Math.min(21, (H - 24) / n); };
  const lines: any[] = [];
  const neurons = (c: number): Neuron[] => (w ? (c === cols.length - 1 ? w.outputs : w.layers[c - 1]) || [] : []);
  let top = 0.01;
  for (let c = 1; c < cols.length; c++) for (const n of neurons(c)) for (const v of [...n.w, ...(n.w_in || [])]) top = Math.max(top, Math.abs(v));
  for (let c = 1; c < cols.length; c++)
    for (let i = 0; i < Math.min(many, cols[c].n); i++) {
      const n = neurons(c)[i], on = at && (at.layer < 0 ? cols.length - 1 : at.layer + 1) === c && at.n === i;
      const link = (c0: number, j: number, v: number | null) => {
        if (j >= many) return;
        const s = v == null ? 0.25 : Math.abs(v) / top;
        if (v != null && s < 0.03) return;
        lines.push(<line key={`${c0}-${j}-${c}-${i}`} x1={x(c0)} y1={y(c0, j)} x2={x(c)} y2={y(c, i)} class={v == null ? "none" : v > 0 ? "plus" : "minus"} style={{ strokeWidth: v == null ? 0.6 : 0.4 + 3 * s, opacity: at ? (on ? 0.95 : 0.06) : v == null ? 0.5 : 0.15 + 0.7 * s }} />);
      };
      if (!n) for (let j = 0; j < cols[c - 1].n; j++) link(c - 1, j, null);
      else {
        n.w.forEach((v, j) => link(c - 1, j, v));
        (n.w_in || []).forEach((v, j) => link(0, j, v));
      }
    }
  return (
    <svg class="network" viewBox={`0 0 ${W} ${H}`} onClick={(e) => e.target === e.currentTarget && onPick(null)}>
      {lines}
      {cols.map((c, k) => Array.from({ length: Math.min(many, c.n) }, (_, i) => {
        const layer = k === 0 ? null : k === cols.length - 1 ? -1 : k - 1, on = at && layer != null && at.layer === layer && at.n === i;
        return (
          <g key={`${k}-${i}`} {...refer(k === 0 || k === cols.length - 1 ? `${k ? "output" : "input"} ${c.labels[i]}` : `neuron ${k}.${i + 1}`, k === 0 ? `the input ${c.labels[i]} of the network` : k === cols.length - 1 ? `the output ${c.labels[i]} of the network` : `neuron ${i + 1} of layer ${k} of the network`)} class={`${layer == null ? "" : "pick"} ${on ? "on" : ""}`} onClick={() => layer != null && onPick(on ? null : { layer, n: i })}>
            <circle cx={x(k)} cy={y(k, i)} r={6} />
            {c.labels[i] && <text x={x(k) + (k === 0 ? -12 : 12)} y={y(k, i) + 4} text-anchor={k === 0 ? "end" : "start"}>{c.labels[i].replace(/_/g, " ")}</text>}
          </g>
        );
      }))}
      {cols.map((c, k) => c.n > many && <text key={k} class="more" x={x(k)} y={H - 1} text-anchor="middle">and {c.n - many} more</text>)}
    </svg>
  );
}
