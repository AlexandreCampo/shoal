import { useState } from "preact/hooks";
import { Clock3, Plus, Repeat2, X } from "lucide-preact";
import { fmt } from "./api";
import { STATE_COLOURS } from "./arena";
import { refer } from "./point";
import { bundle } from "./senses";
import { StateMap } from "./states";
import { ask, Button, Line, Menu, Num, say } from "./ui";
import { type Assembly, loops, type Wire } from "./wiring";

/** In a network: what a neuron or a switch adds up, and how it answers. In a state machine, a switch has a gain for each state. */
type Node = { bias?: number; weights?: Record<string, number>; activation?: string; slope?: number; memory?: Record<string, number>; gains?: Record<string, number> };
type Exit = { to: string; when: string };
type Parameter = number | { value: number; about?: string };
/** Part of an assembly: it reads signals, and decides how much passes of a module, of one of its outputs, or of the wires of a gate. */
export type Regulator = { id: string; reads?: string[]; delayed?: string[]; neurons?: Record<string, Node>; switches?: Record<string, Node>; states?: Record<string, Exit[]>; parameters?: Record<string, Parameter> };

const node = (s: string) => s.slice(0, s.indexOf(".")), port = (s: string) => s.slice(s.indexOf(".") + 1);
const SIGNAL = /(?<![\w.])[A-Za-z_]\w*\.[A-Za-z_]\w*/g;
const unique = <T,>(l: T[]) => [...new Set(l)];

/** A signal or a target in words: “prox max”, “avoid, in state clear”, “taxis · turn”. */
export const naming = (s: string) => {
  if (!s.includes(".")) return s.replace(/_/g, " ");
  const n = node(s), p = port(s).replace(/_/g, " ");
  return n === "sensor" ? p : n === "in" ? `input ${p}` : p.startsWith("at ") ? `${n.replace(/_/g, " ")}, in state ${p.slice(3)}` : `${n.replace(/_/g, " ")} · ${p}`;
};
/** What a regulator controls, in words. A gate is named by its wires: “prox 0–7 → avoid”. */
export const controlled = (a: Assembly, t: string) => {
  const held = t.startsWith("gate.") ? a.wires.filter((w) => w.gate === port(t)) : [];
  if (!held.length) return naming(t);
  const from = unique(held.map((w) => node(w.from))).flatMap((n) => bundle(unique(held.filter((w) => node(w.from) === n).map((w) => port(w.from))).map((name): { name: string; type: string } => ({ name, type: "" }))).map((r) => (r.port ? naming(`${n}.${r.key}`) : n === "sensor" ? r.label : `${n.replace(/_/g, " ")} · ${r.label}`)));
  return `${from.join(", ")} → ${unique(held.map((w) => (node(w.to) === "out" ? port(w.to) : node(w.to)).replace(/_/g, " "))).join(", ")}`;
};

/** Where the conditions of a state machine use a signal: “from walk to stand”. */
export const usesOf = (r: Regulator, s: string) => Object.entries(r.states || {}).flatMap(([from, l]) => l.filter((x) => ((x.when.match(SIGNAL) || []) as string[]).includes(s)).map((x) => `from ${from} to ${x.to}`));
/** All that a regulator reads: what is listed, what has a weight, and what is in a condition. The names of neurons have no dot. */
export const signals = (r: Regulator) => unique([...(r.reads || []), ...[...Object.values(r.neurons || {}), ...Object.values(r.switches || {})].flatMap((n) => Object.keys(n?.weights || {})), ...Object.values(r.states || {}).flat().flatMap((x) => String(x?.when ?? "").match(SIGNAL) || [])]).filter((s) => s.includes("."));

/** For the canvas, what a regulator reads and what it controls are wires like the others. They come after them. */
export function opened(a: Assembly): Assembly {
  if (!a.regulators?.length) return a;
  const more = a.regulators.flatMap((r): Wire[] => [...signals(r).map((s) => ({ from: s, to: `${r.id}.${s}`, ...(r.delayed?.includes(s) ? { delayed: true } : {}) })), ...Object.keys(r.switches || {}).map((t) => ({ from: `${r.id}.${t}`, to: `${t}.active` }))]);
  return { ...a, wires: [...a.wires, ...more] };
}

/** The document again, from the canvas. A signal or a target that took the place of another keeps its weights. A gate that no wire has any more is left out. */
export function closed(a: Assembly): Assembly {
  if (!a.regulators?.length) { const { regulators: _, ...rest } = a; return rest; }
  const ids = new Set(a.regulators.map((r) => r.id)), gates = new Set(a.wires.map((w) => w.gate && `gate.${w.gate}.active`));
  /** Old names, each with what it is now, then the new ones. */
  const follow = (was: string[], ends: { place: string; is: string }[]) => {
    const now = new Map<string, string>();
    for (const s of was) { const e = ends.find((e) => e.place === s && e.is === s) || ends.find((e) => e.place === s); if (e) now.set(s, e.is); }
    return { now, all: unique([...now.values(), ...ends.map((e) => e.is)]) };
  };
  const regulators = a.regulators.map((r): Regulator => {
    const mine = a.wires.filter((w) => node(w.to) === r.id), late = mine.filter((w) => w.delayed).map((w) => w.from);
    const read = follow(signals(r), mine.map((w) => ({ place: port(w.to), is: w.from })));
    const turn = follow(Object.keys(r.switches || {}), a.wires.filter((w) => node(w.from) === r.id && (!w.to.startsWith("gate.") || gates.has(w.to))).map((w) => ({ place: port(w.from), is: w.to.replace(/\.active$/, "") })));
    const again = (n: Node): Node => {
      if (r.states) return n;
      const weights: Record<string, number> = {};
      for (const [k, x] of Object.entries(n.weights || {})) { const to = k.includes(".") ? read.now.get(k) : k; if (to) weights[to] = (weights[to] || 0) + x; }
      return { ...n, weights };
    };
    const old = new Map([...turn.now].map(([was, is]) => [is, r.switches![was]]));
    const { delayed: _, ...rest } = r;
    return {
      ...rest, reads: read.all, ...(late.length ? { delayed: unique(late) } : {}),
      ...(r.neurons ? { neurons: Object.fromEntries(Object.entries(r.neurons).map(([k, n]) => [k, again(n)])) } : {}),
      ...(r.states ? { states: Object.fromEntries(Object.entries(r.states).map(([s, l]) => [s, l.map((x) => ({ ...x, when: String(x.when).replace(SIGNAL, (q) => read.now.get(q) ?? q) }))])) } : {}),
      switches: Object.fromEntries(turn.all.map((t) => [t, old.has(t) ? again(old.get(t)!) : fresh(r)])),
    };
  });
  return { ...a, wires: a.wires.filter((w) => !ids.has(node(w.from)) && !ids.has(node(w.to))), regulators };
}
/** A new switch lets everything pass. */
const fresh = (r: Regulator): Node => (r.states ? { gains: Object.fromEntries(Object.keys(r.states).map((s) => [s, 1])) } : { bias: 1, weights: {} });

export const newRegulator = (id: string, kind: "network" | "states"): Regulator => ({ id, reads: [], ...(kind === "states" ? { states: { start: [] } } : {}), switches: {} });
/** The same signals and the same controls, decided the other way. Everything passes until it is set. */
export const otherKind = (r: Regulator): Regulator => {
  const n: Regulator = { ...newRegulator(r.id, r.states ? "network" : "states"), reads: signals(r), ...(r.delayed ? { delayed: r.delayed } : {}) };
  return { ...n, switches: Object.fromEntries(Object.keys(r.switches || {}).map((t) => [t, fresh(n)])) };
};
/** Whether something would be lost by changing the kind. */
export const isSet = (r: Regulator) => !!r.neurons || Object.keys(r.states || {}).length > 1 || Object.values(r.switches || {}).some((n) => Object.keys(n.weights || {}).length || (n.bias ?? 1) !== 1 || Object.values(n.gains || {}).some((x) => x !== 1));

const NEURON = ["sigmoid", "relu", "tanh", "linear", "gauss", "dead zone", "multiply"];
/** The stops of the slider; any other slope can be typed. The last is a step: on/off. */
const SLOPES = [1, 2, 4, 8, 16, 32, Infinity];
const steepness = (n: Node) => ((n.activation || "on/off") === "on/off" ? Infinity : n.slope ?? 1);
const gain = (n: Node, s: number) => { const k = steepness(n); return n.activation === "relu" ? Math.max(0, s) : k === Infinity ? Number(s > 0) : 1 / (1 + Math.exp(-k * s)); };

/** What passes, against the weighted signals added up without the bias: the bias slides the curve. The picture spans all
 *  that these weights can give with signals up to 1, so a flat line is a gain that never changes. */
function Response({ n }: { n: Node }) {
  const bias = n.bias || 0, weights = Object.entries(n.weights || {}).filter(([, w]) => w), wide = Math.max(1.5, weights.reduce((a, [, w]) => a + Math.abs(w), 0));
  const x = (s: number) => 36 + (s * 36) / wide, y = (g: number) => 31 - g * 19, points = Array.from({ length: 289 }, (_, i) => (i / 144 - 1) * wide);
  const [s, w] = weights.length === 1 ? weights[0] : ["", 1], at = -bias / w || 0, name = s ? `${naming(s)} =` : "the weighted signals add up to";
  return (
    <svg class="response" viewBox="0 0 72 34" width={72} height={34} role="img">
      <title>{`${n.activation === "relu" ? "Opens where" : (n.activation || "on/off") === "on/off" ? "Switches where" : "Half open where"} ${name} ${fmt(at)}. The curve goes from ${fmt(-wide)} to ${fmt(wide)}; the vertical line is no signal.`}</title>
      <path class="grid" d="M0,31 H72 M36,34 V2" /><path class="one" d="M0,12 H72" />
      <path class="g" d={"M" + points.map((s) => `${x(s).toFixed(1)},${y(Math.min(9, gain(n, bias + s))).toFixed(1)}`).join(" L")} />
    </svg>
  );
}

type PanelProps = { value: Assembly; id: string; near?: string[]; onChange: (a: Assembly, wait?: number) => void };
type Put = (more: Partial<Regulator>, wait?: number) => void;

/** What a regulator does, and everything that can be changed in it. */
export function RegulatorPanel({ value, id, near, onChange }: PanelProps) {
  const r = value.regulators!.find((x) => x.id === id)!, reads = signals(r), empty = !Object.keys(r.switches || {}).length;
  const put: Put = (more, wait = 0) => onChange({ ...value, regulators: value.regulators!.map((x) => (x.id === id ? { ...x, reads, ...more } : x)) }, wait);
  const later = (s: string) => {
    const on = !r.delayed?.includes(s), delayed = on ? [...(r.delayed || []), s] : r.delayed!.filter((x) => x !== s);
    const next = { ...value, regulators: value.regulators!.map((x) => (x.id === id ? { ...x, delayed } : x)) };
    if (!on && loops(opened(next).wires, next.regulators)) return say("Without the delay this signal closes a loop.", { bad: true });
    put({ delayed: delayed.length ? delayed : undefined });
  };
  const delay = (s: string) => <button type="button" class={`icon tiny later ${r.delayed?.includes(s) ? "on" : ""}`} aria-pressed={!!r.delayed?.includes(s)} title={r.delayed?.includes(s) ? "Read as it was one step before (0.1 s). Click to read it as it is." : "Click to read it as it was one step before (0.1 s)."} aria-label={`Read ${naming(s)} one step later`} onClick={() => later(s)}><Clock3 size={12} /></button>;
  const Inner = r.states ? Machine : Network;
  return (
    <div class="panel regulator">
      <h4>{id.replace(/_/g, " ")} <small>{r.states ? "state machine" : "neural network"}, decides how much passes</small></h4>
      {(!reads.length || empty) && <p class="quiet">{[!reads.length && "Drag a signal to it: a sense, an output, or a state of a module.", empty && "Drag from “+ control” to a module, to the diamond beside one output, or to any wire."].filter(Boolean).join(" ")} {empty && "Until you set it, everything passes."}</p>}
      <Inner {...{ value, r, reads, near, put, delay }} />
    </div>
  );
}
type InnerProps = { value: Assembly; r: Regulator; reads: string[]; near?: string[]; put: Put; delay: (s: string) => any };

/** A network: a column for each thing it computes, a line for each signal. */
function Network({ value, r, reads, near, put, delay }: InnerProps) {
  const neurons = Object.entries(r.neurons || {}), switches = Object.entries(r.switches || {}), id = r.id;
  const [memory, setMemory] = useState(false), remembers = (n: Node) => Object.keys(n.memory || {}).length > 0, showMemory = neurons.length > 0 && (memory || neurons.some(([, n]) => remembers(n)));
  type Group = "neurons" | "switches";
  const called = (g: Group, k: string) => (g === "switches" ? controlled(value, k) : naming(k));
  const set = (g: Group, k: string, more: Node, wait = 250) => { const n: any = { ...r[g]![k], ...more }; for (const x of ["slope", "memory"]) if (n[x] === undefined) delete n[x]; put({ [g]: { ...r[g], [k]: n } }, wait); };
  const weigh = (g: Group, k: string, s: string, x: number) => { const { [s]: _, ...rest } = r[g]![k].weights || {}; set(g, k, { weights: x ? { ...rest, [s]: x } : rest }); };
  const remember = (k: string, s: string, x: number) => { const { [s]: _, ...rest } = r.neurons![k].memory || {}, m = x ? { ...rest, [s]: x } : rest; set("neurons", k, { memory: Object.keys(m).length ? m : undefined }); };
  const addNeuron = () => { let k = 1; while (r.neurons?.[`h${k}`]) k++; put({ neurons: { ...r.neurons, [`h${k}`]: { activation: "on/off", bias: 0, weights: {} } } }); };
  /** Change a name wherever it is used, or take it out. */
  const renamed = (from: string, to?: string) => {
    const keys = (o?: Record<string, number>) => Object.fromEntries(Object.entries(o || {}).filter(([k]) => to || k !== from).map(([k, x]) => [k === from ? to! : k, x]));
    const all = Object.fromEntries(neurons.filter(([k]) => to || k !== from).map(([k, n]) => { const m = keys(n.memory), { memory: _, ...rest } = n; return [k === from ? to! : k, { ...rest, ...(Object.keys(m).length ? { memory: m } : {}) }]; }));
    put({ neurons: Object.keys(all).length ? all : undefined, switches: Object.fromEntries(switches.map(([k, n]) => [k, { ...n, weights: keys(n.weights) }])) });
  };
  const rename = async (k: string) => {
    const n = await ask({ title: `Rename the neuron ${k}`, field: "Name (lowercase letters, digits and _)", value: k, yes: "Rename" });
    if (!n || n === k) return;
    if (!/^[a-z][a-z0-9_]*$/.test(n) || r.neurons![n]) return say(`“${n}” cannot be used.`, { bad: true });
    renamed(k, n);
  };
  const columns: [Group, string, Node][] = [...neurons.map(([k, n]): [Group, string, Node] => ["neurons", k, n]), ...switches.map(([k, n]): [Group, string, Node] => ["switches", k, n])];
  const cell = (g: Group, k: string, n: Node, s: string) => (
    <td key={g + k} class={n.weights?.[s] ? "" : "none"} {...refer(`${naming(s)} → ${called(g, k)}`, `the weight ${n.weights?.[s] || 0} of ${s} in ${g === "neurons" ? "the neuron" : "the switch of"} ${k}, in the regulator ${id}`)}>
      <Num by={0.1} label={`Weight of ${naming(s)} for ${called(g, k)}`} value={n.weights?.[s] || 0} onChange={(x) => weigh(g, k, s, x)} />
    </td>
  );
  if (!columns.length) return null;
  return (
    <>
      <p class="quiet">Each column adds up its bias and its weights times the signals. Its response turns the sum into a gain, and what passes is the gain times the signal. A positive weight lets more pass, a negative one less. States and most senses go from 0 to 1.</p>
      <div class="weights-of">
        <table>
          <thead>
            <tr><th />{neurons.length > 0 && <th colSpan={neurons.length}>neurons</th>}{switches.length > 0 && <th colSpan={switches.length} class="first">how much passes</th>}</tr>
            <tr><th />{columns.map(([g, k, n]) => <th key={g + k} title={called(g, k)} class={`${g} ${near?.includes(k) ? "near" : ""}`}>{g === "neurons" ? <button type="button" class="link" title="Rename this neuron" onClick={() => rename(k)}>{naming(k)}</button> : <span class="target">{called(g, k)}</span>}{remembers(n) && <span title="It has a memory: it reads values of the step before."><Repeat2 size={12} /></span>}{g === "neurons" && <button type="button" class="icon tiny" title={`Remove the neuron ${k}`} aria-label={`Remove the neuron ${k}`} onClick={() => renamed(k)}><X size={11} /></button>}</th>)}</tr>
          </thead>
          <tbody>
            <tr class="bias"><th title="Added whatever the signals">bias</th>{columns.map(([g, k, n]) => <td key={g + k}><Num by={0.1} label={`Bias of ${called(g, k)}`} value={n.bias || 0} onChange={(x) => set(g, k, { bias: x })} /></td>)}</tr>
            {reads.map((s) => <tr key={s} class={near?.includes(s) ? "near" : ""}><th title={s}>{naming(s)}{delay(s)}</th>{columns.map(([g, k, n]) => cell(g, k, n, s))}</tr>)}
            {neurons.map(([h]) => <tr key={h}><th>{naming(h)}</th>{columns.map(([g, k, n]) => (g === "neurons" ? <td key={g + k} /> : cell(g, k, n, h)))}</tr>)}
            {showMemory && neurons.map(([h]) => <tr key={"before " + h} class="memory"><th title={`What ${h} gave one step before`}><Repeat2 size={12} />{naming(h)}, step before</th>{columns.map(([g, k, n]) => (g === "switches" ? <td key={g + k} /> : (
              <td key={g + k} class={n.memory?.[h] ? "" : "none"} {...refer(`${h}, step before → ${k}`, `the weight ${n.memory?.[h] || 0} of the value of the neuron ${h} one step before, in the neuron ${k} of the regulator ${id}`)}><Num by={0.1} label={`Memory of ${naming(h)} in ${naming(k)}`} value={n.memory?.[h] || 0} onChange={(x) => remember(k, h, x)} /></td>
            )))}</tr>)}
            <tr class="kind"><th>response</th>{columns.map(([g, k, n]) => {
              const now = (n.activation || "on/off").replace("on/off", "sigmoid"), list = g === "neurons" ? NEURON : ["sigmoid", "relu"];
              return <td key={g + k}><select aria-label={`Response of ${called(g, k)}`} value={now} onChange={(e) => { const v = e.currentTarget.value; set(g, k, { activation: v, slope: v === "sigmoid" ? 4 : undefined }, 0); }}>{unique([...list, now]).map((x) => <option key={x} value={x}>{x === "relu" ? "ReLU" : x}</option>)}</select></td>;
            })}</tr>
            <tr><th title="How sharply a sigmoid goes from closed to open around a sum of 0">slope</th>{columns.map(([g, k, n]) => {
              const q = steepness(n), at = SLOPES.reduce((b, x, i) => (Math.abs(Math.log2(Math.min(x, 64) / Math.min(q, 64))) < Math.abs(Math.log2(Math.min(SLOPES[b], 64) / Math.min(q, 64))) ? i : b), 0);
              const slope = (s: number) => set(g, k, s === Infinity ? { activation: "on/off", slope: undefined } : { activation: "sigmoid", slope: s === 1 ? undefined : s });
              const typed = (s: number) => (s > 0 && s <= 1000 ? slope(s) : say(s > 0 ? "The slope is at most 1000. For a step, slide to on/off." : "The slope is above 0. For a gain that falls when the signal rises, give the signal a negative weight.", { bad: true }));
              return <td key={g + k}>{["sigmoid", "on/off"].includes(n.activation || "on/off") && <div class="slope"><input type="range" min={0} max={SLOPES.length - 1} step={1} value={at} aria-label={`Slope of ${called(g, k)}`} onInput={(e) => slope(SLOPES[Number(e.currentTarget.value)])} /><Num positive value={q === Infinity ? null : q} placeholder="on/off" label={`Slope of ${called(g, k)}, as a number`} title="Any number above 0, up to 1000. The larger, the sharper." onChange={typed} /></div>}</td>;
            })}</tr>
            {switches.length > 0 && <tr class="curves"><th title="The gain, against the weighted signals added up. The bias slides the curve. The vertical line is no signal, the dashed line is 1: all of it passes.">gain</th>{columns.map(([g, k, n]) => <td key={g + k}>{g === "switches" && <Response n={n} />}</td>)}</tr>}
          </tbody>
        </table>
      </div>
      <div class="row">
        {switches.length > 0 && <Button kind="small quiet" onClick={addNeuron} title="A neuron combines signals before the switches: for “both at once”, or “one but not the other”"><Plus size={13} />Neuron</Button>}
        {neurons.length > 0 && !showMemory && <Button kind="small quiet" onClick={() => setMemory(true)} title="Let neurons read their own value, and that of the others, one step before: to hold a decision, or to let it fade"><Repeat2 size={13} />Memory</Button>}
      </div>
    </>
  );
}

const valueOf = (p: Parameter) => (typeof p === "number" ? p : p.value);

/** A state machine: a line for each state, with what passes in it and what ends it. */
function Machine({ value, r, reads, near, put, delay }: InnerProps) {
  const states = Object.keys(r.states!), switches = Object.entries(r.switches || {}), parameters = Object.entries(r.parameters || {}), id = r.id;
  const [draft, setDraft] = useState<{ from: string; to: string } | null>(null); // a transition without a condition yet: not in the document
  const word = (s: string) => s.replace(/_/g, " ");
  const name = async (title: string, now = "") => {
    const n = await ask({ title, field: "Name (lowercase letters, digits and _)", value: now, yes: now ? "Rename" : "Add" });
    if (!n || n === now) return null;
    if (!/^[a-z][a-z0-9]*(_[a-z0-9]+)*$/.test(n) || states.includes(n) || r.parameters?.[n] != null) return say(`“${n}” cannot be used.`, { bad: true }), null;
    return n;
  };
  const exits = (s: string, l: Exit[]) => put({ states: { ...r.states, [s]: l } });
  /** The states in this order, under these names; one that is left out takes the transitions to it along. */
  const reshape = (order: string[], to = (s: string): string => s) => {
    const kept = new Set(order);
    put({
      states: Object.fromEntries(order.map((s) => [to(s), (r.states![s] || []).filter((x) => kept.has(x.to)).map((x) => ({ ...x, to: to(x.to) }))])),
      switches: Object.fromEntries(switches.map(([k, n]) => [k, { ...n, gains: Object.fromEntries(Object.entries(n.gains || {}).filter(([s]) => kept.has(s)).map(([s, x]) => [to(s), x])) }])),
    });
  };
  const addState = async () => { const n = await name("New state"); if (n) put({ states: { ...r.states, [n]: [] } }); };
  const renameState = async (s: string) => { const n = await name(`Rename the state ${s}`, s); if (n) reshape(states, (x) => (x === s ? n : x)); };
  const tune = (k: string, x: number) => { const p = r.parameters![k]; put({ parameters: { ...r.parameters, [k]: typeof p === "number" ? x : { ...p, value: x } } }, 250); };
  const addNumber = async () => { const n = await name("New number, to use in conditions"); if (n) put({ parameters: { ...r.parameters, [n]: 0.5 } }); };
  const removeNumber = (k: string) => {
    const used = Object.values(r.states!).flat().some((x) => new RegExp(`(?<![\\w.])${k}(?!\\w)`).test(x.when));
    if (used) return say(`${k} is used in a condition. Change that first.`, { bad: true });
    const { [k]: _, ...rest } = r.parameters!;
    put({ parameters: Object.keys(rest).length ? rest : undefined });
  };
  /** Put a word where the cursor is, in the condition being written. */
  const insert = (e: Event, s: string) => {
    e.preventDefault();
    const t = document.activeElement as HTMLTextAreaElement | null;
    if (!t?.closest(".when")) return say("Click in a condition first: what you choose here is written there.");
    t.setRangeText(s, t.selectionStart, t.selectionEnd, "end");
    t.dispatchEvent(new Event("input", { bubbles: true }));
  };
  const exit = (s: string, x: { to: string; when?: string }, k: number, save: (n: Exit | null) => void, onTo: (to: string) => void) => (
    <div key={k} class="when" {...refer(`${s} → ${x.to}`, `the transition from the state ${s} to ${x.to} when ${x.when || "(nothing yet)"}, in the regulator ${id}`)}>
      to <select aria-label={`Where ${s} leads, ${k + 1}`} value={x.to} onChange={(e) => onTo(e.currentTarget.value)}>{states.filter((q) => q !== s).map((q) => <option key={q} value={q}>{word(q)}</option>)}</select>
      when <Line class="condition" value={x.when || ""} placeholder={reads[0] ? `${reads[0]} > 0.5` : "sensor.prox_max > 0.5"} onSave={(when) => save(when ? { to: x.to, when } : null)} />
      <button type="button" class="icon tiny" title="Remove this transition" aria-label={`Remove the transition from ${s} to ${x.to}`} onClick={() => save(null)}><X size={11} /></button>
    </div>
  );
  return (
    <>
      <p class="quiet">In each state, what passes is the gain times the signal: 0 is nothing, 1 is all of it. A condition that holds changes the state at once.</p>
      <StateMap info={{ states, transitions: states.flatMap((s) => r.states![s].map((x) => ({ from: s, to: x.to }))) }} onGo={() => {}} />
      <div class="weights-of">
        <table class="machine">
          <thead>
            <tr><th />{switches.length > 0 && <th colSpan={switches.length} class="first">how much passes</th>}<th /></tr>
            <tr><th>in state</th>{switches.map(([k]) => <th key={k} title={controlled(value, k)} class={`switches ${near?.includes(k) ? "near" : ""}`}><span class="target">{controlled(value, k)}</span></th>)}<th class="exits">until</th></tr>
          </thead>
          <tbody>
            {states.map((s, i) => (
              <tr key={s} {...refer(`state ${s}`, `the state ${s} of the regulator ${id}`)}>
                <th><i class="dot" style={{ background: STATE_COLOURS[i % 8] }} />{word(s)}{i === 0 && <small> start</small>}<Menu label="⋯" title={`Actions for the state ${s}`} align="left" items={[{ label: "Rename…", run: () => renameState(s) }, { label: "Start here", run: () => reshape([s, ...states.filter((q) => q !== s)]), disabled: i === 0 }, { label: "Remove", danger: true, disabled: states.length === 1, run: () => reshape(states.filter((q) => q !== s)) }]} /></th>
                {switches.map(([k, n]) => <td key={k} class={n.gains?.[s] ? "" : "none"}><Num by={0.1} label={`Gain of ${controlled(value, k)} in state ${word(s)}`} value={n.gains?.[s] || 0} onChange={(x) => put({ switches: { ...r.switches, [k]: { gains: { ...n.gains, [s]: Math.min(10, Math.max(0, x)) } } } }, 250)} /></td>)}
                <td class="exits">
                  {r.states![s].map((x, k) => exit(s, x, k, (n) => exits(s, n ? r.states![s].map((y, q) => (q === k ? n : y)) : r.states![s].filter((_, q) => q !== k)), (to) => exits(s, r.states![s].map((y, q) => (q === k ? { ...y, to } : y)))))}
                  {draft?.from === s && states.includes(draft.to) && exit(s, draft, r.states![s].length, (n) => { setDraft(null); if (n) exits(s, [...r.states![s], n]); }, (to) => setDraft({ from: s, to }))}
                  {states.length > 1 && draft?.from !== s && <Button kind="small quiet" title={`Add what ends the state ${s}`} aria-label={`Add a transition from ${s}`} onClick={() => setDraft({ from: s, to: states.find((q) => q !== s)! })}><Plus size={12} />transition</Button>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div class="row words">
        <Button kind="small quiet" onClick={addState}><Plus size={13} />State</Button>
        <Button kind="small quiet" onClick={addNumber} title="A number with a name, to use in conditions. It can be set in configurations, varied and evolved."><Plus size={13} />Number</Button>
        {parameters.map(([k, p]) => <span key={k} class="tag number" title={typeof p === "number" ? undefined : p.about}><button type="button" class="link" onPointerDown={(e) => insert(e, k)}>{k}</button><Num label={`Value of ${k}`} value={valueOf(p)} onChange={(x) => tune(k, x)} /><button type="button" class="icon tiny" aria-label={`Remove the number ${k}`} onClick={() => removeNumber(k)}><X size={11} /></button></span>)}
      </div>
      {reads.length > 0 && <div class="row words"><small>Signals, to click while writing a condition:</small>{reads.map((s) => <span key={s} class={`tag ${near?.includes(s) ? "near" : ""}`} title={naming(s)}><button type="button" class="link" onPointerDown={(e) => insert(e, s)}>{s}</button>{delay(s)}</span>)}{["time_in_state", "chance(0.1)"].map((s) => <span key={s} class="tag" title={s === "time_in_state" ? "Seconds since this state began" : "True at random, on average 0.1 times per second"}><button type="button" class="link" onPointerDown={(e) => insert(e, s)}>{s}</button></span>)}</div>}
    </>
  );
}
