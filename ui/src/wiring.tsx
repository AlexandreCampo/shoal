import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { ChevronDown, ChevronRight, Maximize, Plus, Redo2, Sparkles, ToggleRight, Trash2, Undo2, X } from "lucide-preact";
import { Icon } from "./icons";
import { act, type DocEntry, folderOf, fmt, go, nameOf, useNews } from "./api";
import { refer } from "./point";
import { closed, controlled, isSet, naming, newRegulator, opened, otherKind, type Regulator, signals, usesOf } from "./regulator";
import { bundle, type Palette, type Row, SensePicker } from "./senses";
import { ask, attempt, Button, Menu, Num, PickList, Pop, say } from "./ui";

export type Module = { id: string; controller: string; values?: Record<string, number> };
/** `gate`: a name by which a regulator controls what passes. Several wires can share it. */
export type Wire = { from: string; to: string; gain?: number; shift?: number; delayed?: boolean; gate?: string };
export type Assembly = { description?: string; stretched?: boolean; inputs?: any[]; outputs: { name: string; type?: string }[]; modules: Module[]; wires: Wire[]; regulators?: Regulator[]; senses?: string[]; layout?: Record<string, [number, number]> };
/** A module or a regulator, or wires: several when they go together. */
export type Selection = { module: string } | { wires: number[] } | null;
type Port = { name: string; type: string; about?: string };
type Info = { inputs: Port[]; outputs: Port[]; state_outputs: Port[]; parameters: any; description: string; kind: string; problem?: string };
type End = { node: string; port: string };
/** A place one can wire: a port, or a folded bundle of ports (`members`). `top`: on the upper edge, reached from above. */
type Spot = End & { x: number; y: number; type: string; side: "in" | "out"; about?: string; label: string; members?: string[]; open?: boolean; inner?: boolean; top?: boolean; wires?: number[] };
type Link = { ids: number[]; a: Spot; b: Spot; w: Wire };
type Box = { id: string; x: number; y: number; h: number; title: string; kind: string; ins: Spot[]; outs: Spot[]; sw?: Spot; states: number; open: boolean; rows: number };
export type WireTypes = Record<string, { about?: string; colour: string; accepts?: string[] }>;

const W = 196, HEAD = 40, ROW = 24, FOOT = 8;
export const ROBOT: Record<string, [string, string]> = { speed: ["motor", "forward speed, −1 to 1"], turn: ["motor", "turning rate, −1 to 1, positive to the left"], deposit: ["level", "pheromone left, 0 to 1"], led: ["level", "colour of the LED, 0 to 3"], grip: ["level", "gripper, closed at 1"], msg: ["level", "message sent, −1 to 1"] };
const split = (s: string): End => ({ node: s.slice(0, s.indexOf(".")), port: s.slice(s.indexOf(".") + 1) });
const join = (e: End) => `${e.node}.${e.port}`;
/** The switch of a module, of one of its outputs, or of a gate on wires (gate.NAME.active). */
const isSwitch = (e: End) => e.port === "active" || e.port.endsWith(".active");
export const regulatorOf = (a: Assembly, w: Wire) => a.regulators?.find((r) => r.id === split(w.from).node || r.id === split(w.to).node);

/** Whether modules would wait for each other. A wire that carries the value of the step before breaks a loop. */
export function loops(wires: Wire[], regulators: Regulator[] = []) {
  const needs = new Map<string, string[]>(), add = (a: string, b: string) => needs.set(a, [...(needs.get(a) || []), b]);
  const outside = (n: string) => n === "sensor" || n === "in" || n === "out";
  for (const w of wires) {
    const a = split(w.from), b = split(w.to);
    if (w.gate && !outside(b.node)) add(b.node, `switch gate.${w.gate}`); // what the wire feeds waits for its gate
    if (outside(a.node) || outside(b.node)) continue;
    if (isSwitch(b)) add("switch " + (b.node === "gate" ? w.to.slice(0, -7) : b.node), a.node); // what reads the module waits for its switch
    else if (regulators.some((r) => r.id === b.node)) { if (!w.delayed) add(b.node, a.node); } // read as it is before any switch
    else if (!w.delayed) add(b.node, a.node), add(b.node, "switch " + a.node);
  }
  const state = new Map<string, number>();
  const visit = (n: string): boolean => {
    if (state.get(n) === 1) return true;
    if (state.get(n) === 2) return false;
    state.set(n, 1);
    const bad = (needs.get(n) || []).some(visit);
    state.set(n, 2);
    return bad;
  };
  return [...needs.keys()].some(visit);
}

/** What each controller of an assembly offers. Kept, so that a mistake somewhere never empties the canvas. */
function useInfos(paths: string[]) {
  const news = useNews();
  const [infos, set] = useState<Record<string, Info>>({});
  useEffect(() => {
    let off = false;
    for (const p of new Set(paths))
      act("read", { path: p })
        .then((d) => !off && set((o) => ({ ...o, [p]: d.info ? { ...d.info, kind: d.kind } : { ...(o[p] || { inputs: [], outputs: [], state_outputs: [], parameters: {}, description: "" }), kind: d.kind, problem: d.problems[0]?.message } })))
        .catch((e) => !off && set((o) => ({ ...o, [p]: { ...(o[p] || { inputs: [], outputs: [], state_outputs: [], parameters: {}, description: "", kind: "program" }), problem: e.message } })));
    return () => void (off = true);
  }, [[...new Set(paths)].sort().join("|"), news]);
  return infos;
}

export function Wiring({ value: doc, onChange, library, palette, selection, onSelect, problem }: {
  value: Assembly; onChange: (a: Assembly) => void; library: DocEntry[]; palette: Palette; selection: Selection; onSelect: (s: Selection) => void; problem?: string;
}) {
  const { sensors, wire_types: types } = palette;
  const value = useMemo(() => opened(doc), [doc]);
  const regulators = value.regulators || [], regs = new Set(regulators.map((r) => r.id));
  const infos = useInfos(value.modules.map((p) => p.controller));
  const [folds, setFolds] = useState<Record<string, boolean>>({}); // bundles unfolded or folded by hand
  const [open, setOpen] = useState<Record<string, boolean>>({});
  const extra = value.senses || []; // senses put on the canvas and not wired yet: saved too
  const [view, setView] = useState({ x: 0, y: 0, z: 1 });
  const [drag, setDrag] = useState<any>(null); // what the pointer is doing
  const [over, setOver] = useState<Spot | null>(null);
  const [adding, setAdding] = useState<{ x: number; y: number; from?: Spot; back?: Wire } | null>(null);
  const root = useRef<HTMLDivElement>(null);
  const live = useRef<any>(null);
  const past = useRef<string[]>([]), future = useRef<string[]>([]);
  const zoomed = useRef(false);

  // -------------------------------------------------------------- where everything is

  const sensorType = (n: string) => (sensors[n] || "level").split(":")[0];
  const used = [...new Set([...value.wires.filter((w) => w.from.startsWith("sensor.")).map((w) => split(w.from).port), ...extra])];
  const portsOf = (id: string, side: "in" | "out"): Port[] => {
    if (id === "sensor") return side === "out" ? used.map((n) => ({ name: n, type: sensorType(n), about: sensors[n]?.replace(/^\w+: /, "") })) : [];
    if (id === "in") return side === "out" ? (value.inputs || []).map((i) => ({ type: "level", ...i })) : [];
    if (id === "out") return side === "in" ? value.outputs.map((o) => ({ name: o.name, type: o.type || ROBOT[o.name]?.[0] || "level", about: ROBOT[o.name]?.[1] })) : [];
    const r = regulators.find((r) => r.id === id);
    if (r) return side === "in" ? signals(r).map((s) => ({ name: s, type: typeOf(s), about: `${s}, read by ${id}` })) : Object.keys(r.switches || {}).map((t) => ({ name: t, type: "switch", about: `Controls ${controlled(value, t)}` }));
    const i = infos[value.modules.find((p) => p.id === id)?.controller || ""];
    return (side === "in" ? i?.inputs : i?.outputs) || [];
  };
  const typeOf = (from: string): string => { const { node, port } = split(from); return portsOf(node, "out").find((p) => p.name === port)?.type || "level"; };
  /** The lines of a box: ports, those that go together on one. A regulator switches each thing on its own. */
  const rowsOf = (id: string, side: "in" | "out"): Row<Port>[] => (regs.has(id) && side === "out" ? portsOf(id, side).map((p) => ({ key: p.name, label: p.name, type: p.type, about: p.about, port: p })) : bundle(portsOf(id, side), palette.bundles));
  /** The bundle a port is in, and its place there. */
  const inBundle = (id: string, side: "in" | "out", port: string): [Row<Port>, number] | null => {
    for (const r of rowsOf(id, side)) { const k = r.members?.findIndex((m) => m.name === port) ?? -1; if (k >= 0) return [r, k]; }
    return null;
  };
  /** The wires that together join a whole bundle to a whole bundle, by the first of them. */
  const whole = useMemo(() => {
    const out = new Map<number, number[]>();
    value.wires.forEach((w, i) => {
      const a = split(w.from), b = split(w.to), p = inBundle(a.node, "out", a.port), q = inBundle(b.node, "in", b.port);
      if (!p || !q || p[1] !== 0 || q[1] !== 0 || p[0].members!.length !== q[0].members!.length) return;
      const ids = p[0].members!.map((m, k) => value.wires.findIndex((x) => x.from === `${a.node}.${m.name}` && x.to === `${b.node}.${q[0].members![k].name}` && x.gain === w.gain && x.shift === w.shift && !!x.delayed === !!w.delayed && x.gate === w.gate));
      if (ids.every((k) => k >= 0)) out.set(i, ids);
    });
    return out;
  }, [value, infos, extra.join(), palette]);
  /** A bundle is folded, unless one of its ports is wired on its own, or one asked otherwise. */
  const isOpen = (id: string, side: "in" | "out", r: Row<Port>) => {
    const by = folds[`${id}:${side}:${r.key}`];
    if (by != null) return by;
    const together = new Set([...whole.values()].flat());
    return value.wires.some((w, i) => { const e = split(side === "in" ? w.to : w.from); return (!together.has(i) && e.node === id && r.members!.some((m) => m.name === e.port)) || (side === "out" && r.members!.some((m) => w.to === `${id}.${m.name}.active`)); });
  };
  const drawn = useMemo(() => {
    const auto = tidy(value, infos, bundle(portsOf("sensor", "out"), palette.bundles).length);
    const at = (id: string) => value.layout?.[id] || auto[id] || [0, 0];
    const make = (id: string, title: string, kind: string, states: Port[], sw: boolean, place?: [number, number]): Box => {
      const [x, y] = place || at(id);
      const shown = open[id] ? states : states.filter((s) => value.wires.some((w) => w.from === `${id}.${s.name}`));
      const reg = regs.has(id), called = (s: string) => (reg ? s.split(", ").map((q) => controlled(value, q)).join(", ") : s);
      const list = (side: "in" | "out", after = 0): Spot[] => {
        const out: Spot[] = [], place = () => ({ node: id, side, x: x + (side === "in" ? 0 : W), y: y + HEAD + ROW * (after + out.length + 0.5) });
        for (const r of rowsOf(id, side)) {
          const unfolded = !!r.members && isOpen(id, side, r);
          out.push({ ...place(), port: r.key, type: r.type, about: r.about, label: called(r.port ? r.key : r.label), members: r.members?.map((m) => m.name), open: unfolded });
          if (unfolded) for (const m of r.members!) out.push({ ...place(), port: m.name, type: m.type, about: m.about, label: reg ? naming(m.name) : m.name.replace(/_/g, " "), inner: true });
        }
        if (reg) out.push({ ...place(), port: "+", type: side === "in" ? "any" : "switch", label: side === "in" ? "+ signal" : "+ control", about: side === "in" ? "Drag any signal here, or drag from here to choose a sense." : "Drag from here to what it should control: a module, the diamond beside one of its outputs, or any wire." });
        return out;
      };
      const ins = list("in"), outs = list("out", reg ? ins.length : 0), rows = reg ? ins.length + outs.length : Math.max(ins.length, outs.length);
      return {
        id, x, y, title, kind, rows, states: states.length, open: !!open[id], ins,
        outs: [...outs, ...shown.map((p, i): Spot => ({ node: id, port: p.name, type: p.type, about: p.about, label: p.name.replace(/^at_/, "").replace(/_/g, " "), side: "out", x: x + W, y: y + HEAD + ROW * (rows + (states.length ? 1 : 0) + i + 0.5) }))],
        sw: sw ? { node: id, port: "active", type: "level", side: "in", label: "", x: x + W - 16, y, top: true, about: "Switches this module on and off. Nothing wired: always on." } : undefined,
        h: HEAD + ROW * (rows + (states.length ? 1 + shown.length : 0) + (id === "sensor" || id === "out" ? 1 : 0)) + FOOT,
      };
    };
    const boxes = [make("sensor", "Robot senses", "robot", [], false)];
    if (value.inputs?.length) boxes.push(make("in", "Inputs", "robot", [], false));
    for (const p of value.modules) {
      const i = infos[p.controller];
      boxes.push(make(p.id, p.id, i?.problem ? "broken" : i?.kind || "program", (i?.state_outputs || []).length > 1 ? i.state_outputs : [], true));
    }
    boxes.push(make("out", "Robot does", "robot", [], false));
    for (const r of regulators) boxes.push(make(r.id, r.id, "regulator", [], false, value.layout?.[r.id] || below(boxes)));
    return boxes;
  }, [value, infos, open, extra.join(), palette, folds]);
  const boxes = drag?.kind === "node" ? drawn.map((b) => (b.id === drag.id ? shift(b, drag.dx, drag.dy) : b)) : drawn;
  /** One output can be switched too: its diamond shows while a switch is held, and where one is wired. */
  const turning = drag?.kind === "wire" && drag.held.side === "out" && regs.has(drag.held.node);
  const gates = boxes.filter((b) => b.sw).flatMap((b) => b.outs.filter((s) => !s.members && !s.port.startsWith("at_") && (turning || value.wires.some((w) => w.to === `${join(s)}.active`))).map((s): Spot => ({ node: s.node, port: `${s.port}.active`, type: "level", side: "in", label: "", x: s.x + 17, y: s.y, about: `Switches the output ${s.label} alone` })));
  const spots = [...boxes.flatMap((b) => [...b.ins, ...b.outs, ...(b.sw ? [b.sw] : [])]), ...gates];
  /** Where a wire's end is drawn: at its port, or at the bundle that hides it. */
  const find = (text: string, side: "in" | "out") => { const e = split(text), mine = spots.filter((s) => s.node === e.node && s.side === side); return mine.find((s) => s.port === e.port) || mine.find((s) => s.members?.includes(e.port)); };
  const links: Link[] = [];
  const joinAll = (which: (w: Wire) => boolean) => {
    const done = new Set<number>();
    value.wires.forEach((w, i) => {
      if (done.has(i) || !which(w)) return;
      const ids = whole.get(i), a = find(w.from, "out"), b = find(w.to, "in");
      if (!a || !b) return;
      // one thick wire when both ends are folded, otherwise each on its own
      const mine = ids && a.members && b.members ? ids : [i];
      mine.forEach((k) => done.add(k));
      links.push({ ids: mine, a, b, w });
    });
  };
  joinAll((w) => !w.to.startsWith("gate."));
  /** The way of a wire. Those that leave the same box for switches run side by side, in the order that keeps them from crossing. */
  const wayOf = (a: Spot, b: Spot) => {
    if (!b.top) return curve(a, b, boxes);
    const up = b.y < a.y, right = b.x > a.x, mine = links.filter((l) => l.b.top && l.a.node === a.node && l.b.y < l.a.y === up);
    const rankIn = (l: Link[]) => { const ys = [...new Set(l.map((q) => q.a.y))].sort((p, q) => (up ? p - q : q - p)); return [Math.max(0, ys.indexOf(a.y)), Math.max(0, ys.length - 1)]; };
    const [rank] = rankIn(mine), [k, last] = rankIn(mine.filter((l) => l.b.x > a.x === right && Math.abs(l.b.y - b.y) < 12));
    return fromAbove(a, b, boxes, rank, (up === right ? last - k : k) * Math.min(5, 10 / (last || 1)));
  };
  /** The gates: a diamond in the middle of each wire a regulator controls, and of any wire while a control is held. */
  const gated = new Set(value.wires.filter((w) => w.to.startsWith("gate.")).map((w) => w.to.slice(5, -7)));
  const freeGate = (l: Link) => { const e = split(l.w.from), base = (e.node === "sensor" ? "" : e.node + "_") + (l.a.members ? e.port.replace(/_?[xy]$|\d+$/, "") || e.port : e.port); let n = base, k = 2; while (value.wires.some((w) => w.gate === n)) n = `${base}_${k++}`; return n; };
  const marks: Spot[] = links.filter((l) => !isSwitch(l.b) && !regs.has(l.b.node) && (turning || (l.w.gate && gated.has(l.w.gate)))).map((l) => {
    const m = wayOf(l.a, l.b).mid, name = l.w.gate || freeGate(l);
    return { node: "gate", port: `${name}.active`, type: "level", side: "in", label: "", x: m.x, y: m.y, top: true, wires: l.ids, about: `${gated.has(name) ? "Controlled by a regulator" : "Control"}: ${controlled({ ...value, wires: l.ids.map((i) => ({ ...value.wires[i], gate: name })) }, `gate.${name}`)}` };
  });
  spots.push(...marks);
  joinAll((w) => w.to.startsWith("gate."));
  const colour = (t: string) => types[t]?.colour || (t === "switch" ? "var(--ink)" : "#5b6b73");
  const sameType = (a: string, b: string) => a === b || b === "any" || !!types[b]?.accepts?.includes(a);
  /** The port of a bundle meant by a single one: of the same name, or x for x and y for y. */
  const memberFor = (s: Spot, b: Spot) => b.members!.find((m) => m === s.port) || (/[xy]$/.test(s.port) && b.members!.length === 2 ? b.members!.find((m) => m.slice(-1) === s.port.slice(-1)) : undefined);
  const switched = (s: Spot, by: (node: string) => boolean) => value.wires.some((w, i) => w.to === join(s) && !live.current?.lift?.includes(i) && by(split(w.from).node));
  /** `fixed`: b is the end that stays, where another signal is looked for. */
  const fits = (a: Spot, b: Spot, fixed = false): boolean =>
    regs.has(b.node) ? !regs.has(a.node) && (b.port === "+" || (fixed && (a.members?.length || 0) === (b.members?.length || 0)))
    : regs.has(a.node) ? isSwitch(b) && !switched(b, () => true)
    : isSwitch(b) ? b.port === "active" && !a.members && a.type === "level" && !switched(b, (n) => regs.has(n)) : sameType(a.type, b.type) && (a.members && b.members ? a.members.length === b.members.length : a.members ? false : b.members ? !!memberFor(a, b) : true);

  const selected = (l: Link) => !!selection && "wires" in selection && l.ids.some((i) => selection.wires.includes(i));

  // -------------------------------------------------------------- changing it

  /** The document of what is on the canvas. A gate that lost its control goes from its wires. */
  const settle = (a: Assembly) => {
    const d = closed(a), now = new Set((d.regulators || []).flatMap((r) => Object.keys(r.switches || {})));
    return { ...d, wires: d.wires.map((w) => { if (!w.gate || !gated.has(w.gate) || now.has(`gate.${w.gate}`)) return w; const { gate: _, ...rest } = w; return rest; }) };
  };
  const put = (a: Assembly) => {
    if (a.senses) { // those that are wired need no place of their own
      const { senses, ...rest } = a, alone = senses.filter((n) => !a.wires.some((w) => w.from === "sensor." + n));
      a = alone.length ? { ...rest, senses: alone } : rest;
    }
    past.current = [...past.current, JSON.stringify(doc)].slice(-100);
    future.current = [];
    onChange(settle(a));
  };
  const back = () => { const p = past.current.pop(); if (p) (future.current.push(JSON.stringify(doc)), onSelect(null), onChange(JSON.parse(p))); };
  const forth = () => { const p = future.current.pop(); if (p) (past.current.push(JSON.stringify(doc)), onSelect(null), onChange(JSON.parse(p))); };
  const keepPlaces = (a: Assembly): Assembly => ({ ...a, layout: { ...Object.fromEntries(drawn.map((b) => [b.id, [Math.round(b.x), Math.round(b.y)] as [number, number]])), ...a.layout } });

  /** A wire of a regulator goes to the line of its signal, or comes from the line of what it switches. */
  const settled = (w: Wire) => { const a = split(w.from), b = split(w.to); return regs.has(b.node) ? `${w.from}>${b.node}.${w.from}` : regs.has(a.node) ? `${a.node}.${w.to.replace(/\.active$/, "")}>${w.to}` : `${w.from}>${w.to}`; };
  const said = (w: Wire) => { const a = split(w.from), b = split(w.to); return regs.has(b.node) ? `${w.from} → ${b.node}` : b.node === "gate" ? `${a.node} → the wire ${controlled(value, w.to.slice(0, -7))}` : `${regs.has(a.node) ? a.node : w.from} → ${w.to.replace(/\.active$/, isSwitch(b) ? ", its switch" : "")}`; };
  /** Join two places. `old` are the wires being moved, which keep their gain. A bundle joins a bundle port by port. */
  const connect = (a: Spot, b: Spot, old: Wire[] = [], base: Wire[] = value.wires) => {
    if (b.wires) { const mine = new Set(b.wires.map((i) => value.wires[i])), gate = b.port.slice(0, -7); base = base.map((w) => (mine.has(w) ? { ...w, gate } : w)); }
    const pairs = a.members && b.members ? a.members.map((m, k) => [m, b.members![k]]) : a.members ? a.members.map((m) => [m, b.port]) : [[a.port, b.members ? memberFor(a, b)! : b.port]];
    const made = pairs.map(([m, n], k): Wire => { const w: Wire = { ...(old[k] || old[0] || {}), from: `${a.node}.${m}`, to: `${b.node}.${n}` }; if (isSwitch({ node: "", port: n })) delete w.delayed; return w; }).filter((w) => !base.some((x) => settled(x) === settled(w)));
    if (!made.length) return say(pairs.length > 1 ? "These are joined already." : "These two are joined already.");
    let next = [...base, ...made];
    if (loops(next, regulators)) {
      if (isSwitch(b)) { // a regulator can read what it needs one step later; a module that switches another cannot
        const reads = (w: Wire) => regs.has(a.node) && split(w.to).node === a.node && !w.delayed, now = next.map((w) => (reads(w) ? { ...w, delayed: true } : w));
        if (loops(now, regulators)) return say(`${a.node} already waits for ${b.node}: this switch would close a loop.`, { bad: true });
        const late: string[] = [];
        next.forEach((w, i) => { // only those of the loop
          if (!reads(w)) return;
          const before = now[i];
          now[i] = w;
          if (loops(now, regulators)) (now[i] = before), late.push(naming(w.from));
        });
        next = now;
        say(`This closes a loop, so ${a.node} now reads ${late.join(", ")} one step later (0.1 s).`);
      } else {
        made.forEach((w) => (w.delayed = true));
        next = [...base, ...made];
        if (loops(next, regulators)) return say("This wire would close a loop.", { bad: true });
        say(regs.has(b.node) ? `This closes a loop, so ${b.node} reads it as it was one step before (0.1 s).` : "This wire closes a loop, so it carries the value of the step before (0.1 s).");
      }
    }
    put({ ...value, wires: next });
    const reg = [b.node, a.node].find((n) => regs.has(n)), after = opened(closed({ ...value, wires: next })).wires;
    onSelect(reg ? { module: reg } : { wires: made.map((w) => after.findIndex((x) => x.from === w.from && x.to === w.to)) });
  };
  const removeWires = (ids: number[]) => {
    const gone = ids.map((i) => value.wires[i]).filter(Boolean);
    if (!gone.length) return;
    for (const w of gone) { // a condition is a text: it is not changed behind one's back
      const r = regulators.find((r) => r.id === split(w.to).node), uses = r ? usesOf(r, w.from) : [];
      if (uses.length) return say(`${w.from} is used in ${r!.id}, ${uses.join(" and ")}. Change that condition first.`, { bad: true });
    }
    const senses = gone.filter((w) => w.from.startsWith("sensor.")).map((w) => split(w.from).port);
    put({ ...value, ...(senses.length ? { senses: [...new Set([...extra, ...senses])] } : {}), wires: value.wires.filter((_, k) => !ids.includes(k)) });
    onSelect(null);
    say(gone.length > 1 ? `${gone.length} wires between ${split(gone[0].from).node} and ${split(gone[0].to).node} removed.` : `Wire ${said(gone[0])} removed.`, { undo: back });
  };
  const freeId = (path: string, taken = [...value.modules.map((p) => p.id), ...regs]) => {
    let base = nameOf(path).split(",")[0].toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").replace(/^(\d)/, "p$1") || "module";
    if (["in", "out", "sensor", "gate"].includes(base)) base += "_part";
    let id = base, k = 2;
    while (taken.includes(id)) id = `${base}_${k++}`;
    return id;
  };
  /** What a controller offers to a place: bundles for a bundle, single ports for a port. */
  const rowsFor = (from: Spot, info: any) => {
    const all = bundle((from.side === "out" ? info.inputs : info.outputs) as Port[]), ok = (t: string) => (from.side === "out" ? sameType(from.type, t) : sameType(t, from.type));
    return from.members ? all.filter((r) => r.members?.length === from.members!.length && ok(r.type)) : all.flatMap((r): Row<Port>[] => (r.port ? [r] : r.members!.map((m) => ({ key: m.name, label: m.name, type: m.type, port: m })))).filter((r) => ok(r.type));
  };
  const addModule = async (path: string, x: number, y: number, from?: Spot) => {
    const d = await attempt(() => act("read", { path }));
    if (!d) return;
    if (!d.info) return say(`${nameOf(path)} has a problem: ${d.problems[0]?.message}`, { bad: true });
    const id = freeId(path), a = keepPlaces(value);
    const next: Assembly = { ...a, modules: [...a.modules, { id, controller: path }], layout: { ...a.layout, [id]: [Math.round(x), Math.round(y)] } };
    if (from) {
      const mine = rowsFor(from, d.info), p = mine.find((r) => r.key === from.port) || mine[0];
      const pairs = !p ? [] : from.members ? from.members.map((m, k) => [m, p.members![k].name]) : [[from.port, p.port!.name]];
      next.wires = [...next.wires, ...pairs.map(([m, n]) => (from.side === "out" ? { from: `${from.node}.${m}`, to: `${id}.${n}` } : { from: `${id}.${n}`, to: `${from.node}.${m}` }))];
    }
    put(next);
    onSelect({ module: id });
  };
  /** A new regulator. It changes nothing until it is set. */
  const addRegulator = (kind: "network" | "states") => {
    const id = freeId("regulator"), a = keepPlaces(value);
    zoomed.current = false; // it must be seen
    put({ ...a, regulators: [...regulators, newRegulator(id, kind)], layout: { ...a.layout, [id]: below(drawn) } });
    onSelect({ module: id });
  };
  const changeKind = async (id: string) => {
    const r = regulators.find((r) => r.id === id)!, to = r.states ? "neural network" : "state machine";
    if (isSet(r) && !(await ask({ title: `Make ${id} a ${to}?`, text: `Its signals and what it controls stay. Its ${r.states ? "states, conditions and numbers" : "weights and neurons"} are left out. Undo brings them back.`, yes: `Make it a ${to}` }))) return;
    put({ ...value, regulators: regulators.map((x) => (x.id === id ? otherKind(x) : x)) });
    onSelect({ module: id });
  };
  const removeModule = (id: string) => {
    put({ ...value, modules: value.modules.filter((p) => p.id !== id), regulators: regulators.filter((r) => r.id !== id), wires: value.wires.filter((w) => split(w.from).node !== id && split(w.to).node !== id) });
    onSelect(null);
    say(`${id} removed, with its wires.`, { undo: back });
  };
  const renameModule = async (id: string) => {
    const n = await ask({ title: `Rename ${id}`, field: "Name (lowercase letters, digits and _)", value: id, yes: "Rename" });
    if (!n || n === id) return;
    if (!/^[a-z][a-z0-9_]*$/.test(n) || ["in", "out", "sensor", "gate"].includes(n) || value.modules.some((p) => p.id === n) || regs.has(n)) return say(`“${n}” cannot be used.`, { bad: true });
    const r = (s: string) => (split(s).node === id ? `${n}.${split(s).port}` : s);
    const { [id]: place, ...rest } = keepPlaces(value).layout!;
    put({ ...value, modules: value.modules.map((p) => (p.id === id ? { ...p, id: n } : p)), regulators: regulators.map((x) => (x.id === id ? { ...x, id: n } : x)), wires: value.wires.map((w) => ({ ...w, from: r(w.from), to: r(w.to) })), layout: { ...rest, [n]: place } });
    onSelect({ module: n });
  };
  const swapModule = async (id: string, path: string) => {
    const d = await attempt(() => act("read", { path }));
    if (!d?.info) return;
    const has = (l: Port[], n: string) => l.some((p) => p.name === n);
    const ok = (w: Wire) => {
      const a = split(w.from), b = split(w.to);
      return (a.node !== id || has(d.info.outputs, a.port) || has(d.info.state_outputs || [], a.port)) && (b.node !== id || b.port === "active" || (isSwitch(b) ? has(d.info.outputs, b.port.slice(0, -7)) : has(d.info.inputs, b.port)));
    };
    const wires = value.wires.filter(ok), lost = value.wires.length - wires.length;
    const known = new Set([...Object.keys(d.info.parameters), ...d.info.inputs.map((i: Port) => i.name)]);
    put({ ...keepPlaces(value), modules: value.modules.map((p) => (p.id === id ? { id, controller: path, ...(p.values ? { values: Object.fromEntries(Object.entries(p.values).filter(([k]) => known.has(k))) } : {}) } : p)), wires });
    say(`${id} is now ${nameOf(path)}.${lost ? ` ${lost} wire${lost > 1 ? "s" : ""} had no matching port and ${lost > 1 ? "were" : "was"} removed.` : " All its wires fit."}`, { undo: back });
  };

  // -------------------------------------------------------------- the pointer

  const world = (e: { clientX: number; clientY: number }) => {
    const r = root.current!.getBoundingClientRect();
    return { x: (e.clientX - r.left - view.x) / view.z, y: (e.clientY - r.top - view.y) / view.z };
  };
  /** The port a wire would go to if it were let go here: the nearest that fits, or the best one of the box below. */
  const targetAt = (p: { x: number; y: number }, held: Spot): Spot | null => {
    const good = spots.filter((s) => s.side !== held.side && !(s.node === held.node && s.port === held.port) && (held.side === "out" ? fits(held, s) : fits(s, held, true)));
    let best: Spot | null = null, d = 30 / view.z;
    for (const s of good) { const q = Math.hypot(s.x - p.x, s.y - p.y); if (q < d) (d = q), (best = s); }
    if (best) return best;
    const b = boxes.find((b) => p.x > b.x - 6 && p.x < b.x + W + 6 && p.y > b.y - 6 && p.y < b.y + b.h + 6);
    if (!b) return null;
    const inside = good.filter((s) => s.node === b.id && (held.side === "out" && regs.has(held.node) ? s.port === "active" : !isSwitch(s)));
    const free = inside.filter((s) => !links.some((l) => l.b === s || l.a === s));
    return (inside.find((s) => s.port === held.port) || (free.length ? free : inside).sort((s, t) => Math.abs(s.y - p.y) - Math.abs(t.y - p.y))[0]) ?? null;
  };
  const begin = (e: PointerEvent, d: any) => {
    e.preventDefault();
    e.stopPropagation();
    root.current!.focus({ preventScroll: true });
    root.current!.setPointerCapture(e.pointerId);
    live.current = { ...d, x0: e.clientX, y0: e.clientY, moved: false };
    setAdding(null);
    if (d.kind === "wire" && !d.lift) setDrag({ ...live.current, p: world(e) });
  };
  const onPort = (e: PointerEvent, s: Spot) => {
    if (e.button) return;
    if (live.current?.sticky) { e.stopPropagation(); return finish(e, world(e)); } // the second click of click-click
    if (s.side === "out") return begin(e, { kind: "wire", held: s });
    const mine = links.filter((l) => l.b === s);
    if (!mine.length) return begin(e, { kind: "wire", held: s });
    // an input that has a wire: take this end of the wire
    const chosen = mine.find((l) => selected(l)) || mine[mine.length - 1];
    begin(e, { kind: "wire", held: chosen.a, lift: chosen.ids });
  };
  const onMove = (e: PointerEvent) => {
    const d = live.current;
    if (!d) return;
    const dx = e.clientX - d.x0, dy = e.clientY - d.y0;
    if (!d.moved && Math.hypot(dx, dy) < 4 && !d.sticky) return;
    d.moved = true;
    if (d.kind === "pan") return setView({ ...d.view, x: d.view.x + dx, y: d.view.y + dy });
    if (d.kind === "node") return setDrag({ ...d, dx: dx / view.z, dy: dy / view.z });
    const p = world(e);
    setDrag({ ...d, p });
    setOver(targetAt(p, d.held));
  };
  const finish = (e: PointerEvent, p: { x: number; y: number }) => {
    const d = live.current;
    live.current = null;
    setDrag(null);
    setOver(null);
    if (!d) return;
    if (d.kind === "pan") return d.moved ? undefined : onSelect(null);
    if (d.kind === "node") {
      if (!d.moved) return onSelect({ module: d.id });
      const b = drawn.find((x) => x.id === d.id)!, g = 8;
      const dx = (e.clientX - d.x0) / view.z, dy = (e.clientY - d.y0) / view.z;
      const a = keepPlaces(value);
      return put({ ...a, layout: { ...a.layout, [d.id]: [Math.round((b.x + dx) / g) * g, Math.round((b.y + dy) / g) * g] } });
    }
    if (!d.moved && d.lift) return onSelect({ wires: d.lift });
    if (!d.moved && !d.sticky) {
      // a click on a port: the wire follows the pointer until the next click
      live.current = { ...d, sticky: true };
      setDrag({ ...live.current, p });
      return;
    }
    const t = targetAt(p, d.held), lift: number[] = d.lift || [], old = lift.map((i) => value.wires[i]);
    const base = value.wires.filter((_, i) => !lift.includes(i));
    if (t) {
      const [a, b] = d.held.side === "out" ? [d.held, t] : [t, d.held];
      if (lift.length && links.some((l) => l.ids[0] === lift[0] && l.a === a && l.b === b)) return onSelect({ wires: lift });
      return connect(a, b, old, base);
    }
    const under = boxes.find((b) => p.x > b.x && p.x < b.x + W && p.y > b.y && p.y < b.y + b.h);
    if (under) {
      // on a module where nothing fits: say so, and leave the wire where it was
      if (under.id !== d.held.node && d.held.side === "out" && regs.has(d.held.node)) say(under.sw ? `${under.title.replace(/_/g, " ")} is switched by something else already. Remove that first.` : "A regulator controls modules, single outputs, or wires.", { bad: true });
      else if (under.id !== d.held.node) say(`${under.title.replace(/_/g, " ")} has no ${d.held.side === "out" ? "input" : "output"} ${d.held.members ? `for ${d.held.label} together. Unfold it to wire one by one` : `of type ${d.held.type}`}.`, { bad: true });
      return lift.length ? onSelect({ wires: lift }) : undefined;
    }
    if (lift.length) return removeWires(lift);
    if (d.held.side === "out" && regs.has(d.held.node)) return;
    setAdding({ ...p, from: d.held });
  };
  const onUp = (e: PointerEvent) => { if (live.current && !live.current.sticky) finish(e, world(e)); };
  const fit = (list = drawn) => {
    const r = root.current?.getBoundingClientRect();
    if (!r || !list.length || !r.width) return;
    const x0 = Math.min(...list.map((b) => b.x)) - 24, y0 = Math.min(...list.map((b) => b.y)) - 24, x1 = Math.max(...list.map((b) => b.x + W + (regs.has(b.id) ? 40 : 0))) + 24, y1 = Math.max(...list.map((b) => b.y + b.h)) + 24;
    const z = Math.min(1.1, Math.max(0.35, Math.min(r.width / (x1 - x0), (r.height - 44) / (y1 - y0))));
    setView({ z, x: (r.width - (x1 - x0) * z) / 2 - x0 * z, y: 44 + (r.height - 44 - (y1 - y0) * z) / 2 - y0 * z });
  };
  const known = value.modules.every((p) => infos[p.controller]);
  useLayoutEffect(() => {
    if (known && !zoomed.current) { zoomed.current = true; fit(); }
  }, [known, drawn]);
  useEffect(() => {
    // the wheel must not scroll the page, so it cannot be a passive listener
    const el = root.current!;
    const wheel = (e: WheelEvent) => {
      if ((e.target as HTMLElement).closest(".pop-card, .quick")) return;
      e.preventDefault();
      const r = el.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
      setView((v) => {
        if (!e.ctrlKey && (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY))) return { ...v, x: v.x - (e.deltaX || e.deltaY) };
        const z = Math.min(2, Math.max(0.3, v.z * Math.exp(-e.deltaY * 0.0014)));
        return { z, x: mx - ((mx - v.x) * z) / v.z, y: my - ((my - v.y) * z) / v.z };
      });
    };
    el.addEventListener("wheel", wheel, { passive: false });
    const o = new ResizeObserver(() => { if (!past.current.length) fitting.current(); });
    o.observe(el);
    return () => { el.removeEventListener("wheel", wheel); o.disconnect(); };
  }, []);
  const fitting = useRef(() => fit());
  fitting.current = () => known && fit();

  const onKey = (e: KeyboardEvent) => {
    if ((e.target as HTMLElement).closest("input, textarea")) return;
    const k = e.key.toLowerCase(), mod = e.ctrlKey || e.metaKey;
    if (k === "escape") { live.current = null; setDrag(null); setOver(null); setAdding(null); onSelect(null); }
    else if ((k === "delete" || k === "backspace") && selection) { e.preventDefault(); "wires" in selection ? removeWires(selection.wires) : removeModule(selection.module); }
    else if (mod && k === "z") { e.preventDefault(); e.shiftKey ? forth() : back(); }
    else if (mod && k === "y") { e.preventDefault(); forth(); }
  };

  // -------------------------------------------------------------- drawing

  const chosen = links.find((l) => selected(l));
  const ends = chosen && !drag ? [chosen.a, chosen.b] : null;
  const cut = ends?.[0] && ends[1] ? wayOf(ends[0], ends[1]).mid : null;
  const held: Spot | null = drag?.kind === "wire" ? drag.held : null;
  const dim = (s: Spot) => (held ? !(s === held || (s.side !== held.side && (held.side === "out" ? fits(held, s) : fits(s, held, true)))) : false);
  const groups = (list: DocEntry[]) => list.map((d) => ({ value: d.path, label: d.title, note: d.description, group: folderOf(d.path).replace("controllers/", "").replace("controllers", "top folder") }));
  const [quick, setQuick] = useState<DocEntry[] | null>(null);
  useEffect(() => {
    // after a wire is let go in the open: only the controllers it could go to
    if (!adding?.from) return setQuick(null);
    let off = false;
    const f = adding.from;
    Promise.all(library.map((d) => act("read", { path: d.path }).catch(() => null))).then((all) => {
      if (off) return;
      setQuick(library.filter((_, i) => {
        const info = all[i]?.info;
        return info && rowsFor(f, info).length > 0;
      }));
    });
    return () => void (off = true);
  }, [adding]);

  return (
    <div class={`wiring ${held ? "joining" : ""}`} ref={root} tabIndex={0} onKeyDown={onKey} onPointerMove={onMove} onPointerUp={onUp} aria-label="Wiring"
      onPointerCancel={() => { live.current = null; setDrag(null); setOver(null); }}
      onPointerDown={(e) => {
        if ((e.target as HTMLElement).closest(".pop, .quick, button, input")) return;
        if (live.current?.sticky) return finish(e, world(e));
        begin(e, { kind: "pan", view });
      }}
      onDragOver={(e) => { if (e.dataTransfer?.types.includes("text/shoal")) e.preventDefault(); }}
      onDrop={(e) => {
        const path = e.dataTransfer?.getData("text/shoal");
        if (!path?.startsWith("controllers/")) return;
        e.preventDefault();
        const p = world(e);
        addModule(path, p.x - W / 2, p.y - 20);
      }}>
      <div class="wiring-bar">
        <Pop wide={340} button={(o, t) => <Button kind={o ? "on" : ""} onClick={t}><Plus size={14} />Module</Button>}>
          {(close) => <PickList items={groups(library)} empty="No other controller yet." onPick={(v) => { close(); const r = root.current!.getBoundingClientRect(); const p = world({ clientX: r.left + r.width / 2, clientY: r.top + r.height / 2 }); addModule(v, p.x - W / 2 + value.modules.length * 12, p.y - 60 + value.modules.length * 12); }} />}
        </Pop>
        <Pop wide={330} button={(o, t) => <Button kind={o ? "on" : ""} onClick={t} title="Add a regulator: it reads signals and decides how much of others passes"><ToggleRight size={14} />Regulator</Button>}>
          {(close) => (
            <div class="kinds">
              <button type="button" onClick={() => { close(); addRegulator("network"); }}><Icon kind="network" size={22} /><span><b>Neural network</b><small>Weights: each signal lets more or less pass. Can hold a decision with a memory.</small></span></button>
              <button type="button" onClick={() => { close(); addRegulator("states"); }}><Icon kind="program" size={22} /><span><b>State machine</b><small>States: what passes in each, and the condition that ends it.</small></span></button>
            </div>
          )}
        </Pop>
        <span class="gap" />
        <button type="button" class="icon" title="Undo (Ctrl+Z)" aria-label="Undo" disabled={!past.current.length} onClick={back}><Undo2 size={16} /></button>
        <button type="button" class="icon" title="Redo (Ctrl+Shift+Z)" aria-label="Redo" disabled={!future.current.length} onClick={forth}><Redo2 size={16} /></button>
        <button type="button" class="icon" title="Arrange the modules" aria-label="Arrange the modules" onClick={() => { const { layout: _, ...a } = value; zoomed.current = false; put(a as Assembly); }}><Sparkles size={16} /></button>
        <button type="button" class="icon" title="See everything" aria-label="See everything" onClick={() => fit()}><Maximize size={15} /></button>
      </div>
      <div class="world" style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.z})` }}>
        <svg class="wires">
          {links.map((l) => {
            const { a, b, w } = l, many = l.ids.length > 1;
            if (drag?.moved && drag.lift?.includes(l.ids[0])) return null;
            const on = selected(l), sw = isSwitch(b), reg = regs.has(b.node);
            const near = selection && "module" in selection && (a.node === selection.module || b.node === selection.module);
            const way = wayOf(a, b), name = many ? `${join(a)}>${join(b)}` : `${w.from}>${w.to}`;
            return (
              <g key={name} class={`wire ${on ? "on" : ""} ${near ? "near" : ""} ${sw ? "switch" : ""} ${reg ? "read" : ""} ${w.delayed ? "later" : ""} ${many ? "cable" : ""}`} style={{ "--c": sw ? "var(--ink)" : colour(a.type) } as any}>
                <path class="hit" d={way.d} data-wire={name} {...refer(many ? `wires ${a.node} → ${b.node}` : `wire ${said(w)}`, `the wire${many ? "s" : ""} ${l.ids.map((i) => said(value.wires[i])).join(", ")}${w.gain != null ? `, multiplied by ${w.gain}` : ""}${w.delayed ? ", one step later" : ""}`)} onPointerDown={(e) => {
                  if (e.button || live.current?.sticky) return;
                  e.stopPropagation();
                  root.current!.focus({ preventScroll: true });
                  // near one of its ends, that end comes along; elsewhere the wire is selected
                  const p = world(e), da = Math.hypot(p.x - a.x, p.y - a.y), db = Math.hypot(p.x - b.x, p.y - b.y);
                  if (Math.min(da, db) < 46) begin(e, { kind: "wire", held: da < db ? b : a, lift: l.ids });
                  else onSelect({ wires: l.ids });
                }}><title>{many ? `${a.node} · ${a.label} → ${b.node} · ${b.label}, ${l.ids.length} wires together` : said(w)}{w.gain != null ? `, × ${w.gain}` : ""}</title></path>
                <path class="thread" d={way.d} />
                {(w.gain != null || w.shift || w.delayed) && <text x={way.mid.x} y={way.mid.y - (marks.some((m) => m.wires === l.ids) ? 15 : 6)}>{[w.gain != null ? `× ${fmt(w.gain)}` : "", w.shift ? `+ ${fmt(w.shift)}` : "", w.delayed ? "one step later" : ""].filter(Boolean).join(", ")}</text>}
              </g>
            );
          })}
        </svg>
        {boxes.map((b) => {
          const module = value.modules.find((p) => p.id === b.id);
          return (
            <div key={b.id} data-node={b.id} {...refer(b.kind === "robot" ? b.title : b.kind === "regulator" ? b.title : `module ${b.id}`, b.kind === "regulator" ? `the regulator ${b.id}, which reads ${signals(regulators.find((r) => r.id === b.id)!).join(", ") || "nothing yet"} and controls ${Object.keys(regulators.find((r) => r.id === b.id)!.switches || {}).map((t) => (t.startsWith("gate.") ? `${t} (${controlled(value, t)})` : t)).join(", ") || "nothing yet"}` : b.id === "sensor" ? `the senses of the robot (${used.join(", ") || "none chosen"})` : b.id === "out" ? `what the robot does (${value.outputs.map((o) => o.name).join(", ")})` : b.id === "in" ? "the inputs of the assembly" : `the module ${b.id}, which is ${value.modules.find((m) => m.id === b.id)?.controller}`)} class={`node ${b.kind} ${selection && "module" in selection && selection.module === b.id ? "on" : ""} ${held && over?.node === b.id ? "over" : ""}`} style={{ transform: `translate(${b.x}px, ${b.y}px)`, width: W, height: b.h }}
              onPointerDown={(e) => { if (e.button || (e.target as HTMLElement).closest("button, .pop") || live.current?.sticky) return; begin(e, { kind: "node", id: b.id, dx: 0, dy: 0 }); }}
              onDblClick={() => module && go(module.controller)}>
              <header title={module ? `${module.controller}\n${infos[module.controller]?.problem || infos[module.controller]?.description || ""}` : ""}>
                <b>{b.title.replace(/_/g, " ")}</b>
                {module && <small>{infos[module.controller]?.problem ? "has a problem" : nameOf(module.controller)}</small>}
                {b.kind === "regulator" && <small>{regulators.find((r) => r.id === b.id)?.states ? <><Icon kind="program" size={11} /> state machine</> : <><Icon kind="network" size={11} /> neural network</>}</small>}
              </header>
              {b.kind === "regulator" && <div class="node-menu"><Menu label="⋯" title={`Actions for ${b.id}`} items={[{ label: "Rename…", run: () => renameModule(b.id) }, { label: regulators.find((r) => r.id === b.id)?.states ? "Make it a neural network…" : "Make it a state machine…", run: () => changeKind(b.id) }, null, { label: "Remove", danger: true, run: () => removeModule(b.id) }]} /></div>}
              {module && (
                <div class="node-menu">
                  <Menu label="⋯" title={`Actions for ${b.id}`} items={[
                    { label: "Open its document", run: () => go(module.controller) }, { label: "Replace with…", run: () => setAdding({ x: b.x + W + 12, y: b.y, back: { from: b.id, to: "" } }) }, { label: "Rename…", run: () => renameModule(b.id) }, null,
                    { label: "Remove", danger: true, run: () => removeModule(b.id) },
                  ]} />
                </div>
              )}
              {[...(b.sw ? [b.sw] : []), ...b.ins, ...b.outs, ...gates.filter((s) => s.node === b.id)].map((s) => {
                const mine = links.filter((l) => (s.side === "in" ? l.b : l.a) === s), joined = mine.length > 0, state = s.port.startsWith("at_");
                return (
                  <div key={s.side + s.port} class={`port ${s.side} ${isSwitch(s) ? "switch" : ""} ${s.port === "+" ? "more" : ""} ${state ? "state" : ""} ${s.members ? "many" : ""} ${s.inner ? "inner" : ""} ${joined ? "joined" : ""} ${dim(s) ? "dim" : held && s !== held ? "fits" : ""} ${over === s ? "over" : ""}`}
                    style={{ top: s.y - b.y - ROW / 2, ...(isSwitch(s) ? { left: s.x - b.x - 9 } : {}), "--c": isSwitch(s) ? "var(--ink)" : colour(s.type) } as any} title={s.port === "+" || isSwitch(s) || b.kind === "regulator" ? s.about : `${s.members ? s.members.join(", ") : s.port.replace(/^at_/, "in state ")} · ${s.type}${s.about ? `\n${s.about}` : ""}`} data-port={`${join(s)}:${s.side}`} {...refer(isSwitch(s) ? `switch of ${s.port === "active" ? b.id : join(s).slice(0, -7)}` : `${b.id} · ${s.label}`, b.kind === "regulator" ? `${s.side === "in" ? "the signal" : "the switch of"} ${s.label} in the regulator ${b.id}` : s.port !== "active" && isSwitch(s) ? `the switch of the single output ${join(s).slice(0, -7)}` : s.port === "active" ? `the switch of the module ${b.id} (${b.id}.active)` : `the ${s.side === "in" ? "input" : "output"}${s.members ? "s" : ""} ${(s.members || [s.port]).map((p) => `${b.id}.${p}`).join(", ")} (${s.type})${s.about ? `: ${s.about}` : ""}`)} onPointerDown={(e) => { if (!(e.target as HTMLElement).closest(".fold")) onPort(e, s); }}>
                    <i />
                    {!isSwitch(s) && <span>{s.label}</span>}
                    {s.members && <button type="button" class="fold" title={s.open ? "Fold: wire them together" : "Unfold: wire them one by one"} aria-label={`${s.open ? "Fold" : "Unfold"} ${s.label}`} aria-expanded={s.open} onPointerDown={(e) => e.stopPropagation()} onClick={() => setFolds({ ...folds, [`${b.id}:${s.side}:${s.port}`]: !s.open })}><ChevronRight size={11} class={s.open ? "down" : ""} /></button>}
                    {b.id === "sensor" && !(s.members || [s.port]).some((n) => value.wires.some((w) => w.from === `sensor.${n}`)) && <button type="button" class="fold off" title="Take it off the canvas" aria-label={`Remove ${s.label}`} onPointerDown={(e) => e.stopPropagation()} onClick={() => put({ ...value, senses: extra.filter((n) => !(s.members || [s.port]).includes(n)) })}><X size={11} /></button>}
                  </div>
                );
              })}
              {b.states > 0 && (
                <button type="button" class="states" style={{ top: HEAD + ROW * b.rows }} onClick={() => setOpen({ ...open, [b.id]: !b.open })} title="Each state is an output: 1 while the module is in it. Wire one to the switch of another module.">
                  {b.open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}while in state…
                </button>
              )}
              {(b.id === "sensor" || b.id === "out") && (
                <div class="node-add" style={{ top: b.h - ROW - 4 }}>
                  <Pop wide={300} button={(_, t) => <button type="button" class="states" onClick={t}><Plus size={12} />{b.id === "sensor" ? "sense" : "order"}</button>}>
                    {(close) => b.id === "sensor"
                      ? <SensePicker palette={palette} without={used} onPick={(ns) => { close(); put({ ...value, senses: [...extra, ...ns] }); }} />
                      : <PickList items={Object.entries(ROBOT).filter(([n]) => !value.outputs.some((o) => o.name === n)).map(([n, [t, a]]) => ({ value: n, label: n, note: `${t}: ${a}` }))} empty="All of them are here." onPick={(n) => { close(); put({ ...value, outputs: [...value.outputs, { name: n, type: ROBOT[n][0] }] }); }} />}
                  </Pop>
                </div>
              )}
            </div>
          );
        })}
        {marks.map((s) => (
          <div key={s.port + s.wires} class={`port in switch gate ${gated.has(s.port.slice(0, -7)) ? "joined" : ""} ${dim(s) ? "dim" : held && s !== held ? "fits" : ""} ${over?.port === s.port && over.node === "gate" ? "over" : ""}`} style={{ left: s.x - 9, top: s.y - ROW / 2, "--c": "var(--ink)" } as any} title={s.about} data-port={`gate.${s.port}:in`} {...refer(`control of a wire`, `the gate ${s.port.slice(0, -7)}, by which a regulator controls ${s.wires!.map((i) => said(value.wires[i])).join(", ")}`)}
            onPointerDown={(e) => onPort(e, links.find((l) => l.b.node === "gate" && l.b.port === s.port)?.b || s)}><i /></div>
        ))}
        <svg class="wires above">
          {held && drag.p && <path class="thread held" style={{ "--c": over && isSwitch(over) ? "var(--ink)" : colour(held.type) } as any} d={(held.side === "out" ? (over?.top ? fromAbove(held, over, [], 2) : curve(held, over || drag.p)) : held.top ? fromAbove(over || drag.p, held) : curve(over || drag.p, held)).d} />}
          {ends?.[0] && ends[1] && (
            <>
              {ends.map((s, k) => <circle key={k} class="handle" data-handle={k ? "to" : "from"} cx={s!.x} cy={s!.y} r={7} onPointerDown={(e) => begin(e, { kind: "wire", held: ends[1 - k], lift: chosen!.ids })}><title>Drag this end to another port</title></circle>)}
            </>
          )}
        </svg>
        {ends?.[0] && ends[1] && (
          <button type="button" class="cut" style={{ transform: `translate(${cut!.x - 13}px, ${cut!.y + (marks.some((m) => Math.hypot(m.x - cut!.x, m.y - cut!.y) < 20) ? 13 : -13)}px)` }} title="Remove this wire (Delete)" aria-label="Remove this wire" onClick={() => removeWires(chosen!.ids)}><Trash2 size={13} /></button>
        )}
      </div>
      {adding && (
        <div class="quick" style={{ left: Math.min(adding.x * view.z + view.x, (root.current?.clientWidth || 600) - 310), top: Math.max(48, Math.min(adding.y * view.z + view.y, (root.current?.clientHeight || 400) - 260)) }}>
          {adding.back ? (
            <>
              <h5>Replace {adding.back.from} with</h5>
              <PickList items={groups(library)} onPick={(v) => { const id = adding.back!.from; setAdding(null); swapModule(id, v); }} />
            </>
          ) : (
            <>
              <h5>{adding.from!.side === "out" ? `Send ${adding.from!.label} to` : `Where ${adding.from!.port === "+" ? "the signal" : adding.from!.label} comes from`}</h5>
              {adding.from!.side === "in" && <SensePicker palette={palette} without={[]} fits={(type, n) => (adding.from!.port === "+" ? true : adding.from!.port === "active" ? type === "level" && n === 1 : sameType(type, adding.from!.type) && n === (adding.from!.members?.length || 1))} onPick={(ns) => {
                const f = adding.from!;
                setAdding(null);
                connect({ node: "sensor", port: ns.join("+"), label: ns[0], type: sensorType(ns[0]), side: "out", x: 0, y: 0, ...(ns.length > 1 ? { members: ns } : {}) }, f);
              }} />}
              <PickList empty={quick ? "No controller fits." : "Looking…"} items={[
                ...(adding.from!.side === "out" && !adding.from!.members ? Object.entries(ROBOT).filter(([n, [t]]) => t === adding.from!.type && !value.outputs.some((o) => o.name === n)).map(([n, [, a]]) => ({ value: "out." + n, label: n, note: a, group: "Robot does" })) : []),
                ...groups(quick || []),
              ]} onPick={(v) => {
                const f = adding.from!, p = adding;
                setAdding(null);
                if (v.startsWith("out.")) put({ ...value, outputs: [...value.outputs, { name: v.slice(4), type: ROBOT[v.slice(4)][0] }], wires: [...value.wires, { from: join(f), to: v }] });
                else addModule(v, f.side === "out" ? p.x : p.x - W, p.y - 50, f);
              }} />
            </>
          )}
        </div>
      )}
      {!value.modules.length && !adding && <p class="hint">Add a module, or drag a controller here from the list on the left.</p>}
      {held && <p class="tip">{drag.sticky ? "Click a port to join it. Escape to cancel." : drag.lift != null ? "Let go on another port to move the wire, or in the open to remove it." : turning ? "Let go on what it should control: a module, the diamond beside one of its outputs, or a wire." : "Let go on a port, or in the open to add something."}</p>}
      {problem && !held && <p class="tip bad">{problem}</p>}
    </div>
  );
}

/** What is known of the selected wire, and what can be changed in it. */
export function WirePanel({ value, ids, onChange, onRegulator }: { value: Assembly; ids: number[]; onChange: (a: Assembly) => void; onRegulator: (id: string) => void }) {
  const mine = ids.map((i) => value.wires[i]).filter(Boolean), w = mine[0];
  if (!w) return null;
  const set = (more: Partial<Wire>) => onChange({ ...value, wires: value.wires.map((x, i) => {
    if (!ids.includes(i)) return x;
    const n: any = { ...x, ...more };
    if (n.gain === 1) delete n.gain;
    if (!n.shift) delete n.shift;
    if (!n.delayed) delete n.delayed;
    return n;
  }) });
  const regulator = w.gate && value.regulators?.find((r) => r.switches?.[`gate.${w.gate}`]);
  const sw = w.to.endsWith(".active"), end = (k: "from" | "to") => { const e = split(w[k]); return `${e.node.replace(/_/g, " ")}${e.port === "active" ? " (switch)" : e.port.startsWith("at_") ? `, state ${e.port.slice(3).replace(/_/g, " ")}` : ` · ${mine.map((x) => split(x[k]).port).join(", ").replace(/_/g, " ")}`}`; };
  return (
    <div class="panel">
      <h4>{end("from")} <span class="arrow">→</span> {end("to")}</h4>
      {mine.length > 1 && <p class="quiet">{mine.length} wires together. What you set here holds for all of them. Unfold a port to wire them one by one.</p>}
      {sw && <p class="quiet">The module is on while the sum of what arrives at its switch is at least 0.5. A negative gain switches it off.</p>}
      {regulator && <p class="quiet">What passes is multiplied by the gain that the regulator <button type="button" class="link" onClick={() => onRegulator(regulator.id)}>{regulator.id.replace(/_/g, " ")}</button> gives.</p>}
      <div class="fields">
        <label>Multiply by<Num by={0.1} value={w.gain ?? 1} onChange={(v) => set({ gain: v })} /></label>
        {!sw && <label>Add<Num by={0.1} value={w.shift ?? 0} onChange={(v) => set({ shift: v })} /></label>}
        {!sw && !w.from.startsWith("sensor.") && !w.to.startsWith("out.") && <label class="check"><input type="checkbox" checked={!!w.delayed} onChange={(e) => { const on = e.currentTarget.checked; if (loops(value.wires.map((x, i) => (ids.includes(i) ? { ...x, delayed: on } : x)), value.regulators)) return say("Without the delay this wire closes a loop.", { bad: true }); set({ delayed: on }); }} />One step later</label>}
      </div>
    </div>
  );
}

function shift(b: Box, dx: number, dy: number): Box {
  const m = (s: Spot) => ({ ...s, x: s.x + dx, y: s.y + dy });
  return { ...b, x: b.x + dx, y: b.y + dy, ins: b.ins.map(m), outs: b.outs.map(m), sw: b.sw && m(b.sw) };
}

type P = { x: number; y: number };
/** A line through points with rounded corners. */
function rounded(pts: P[], r = 11) {
  let d = `M${pts[0].x},${pts[0].y}`;
  for (let i = 1; i < pts.length - 1; i++) {
    const a = pts[i - 1], b = pts[i], c = pts[i + 1];
    const la = Math.hypot(b.x - a.x, b.y - a.y), lc = Math.hypot(c.x - b.x, c.y - b.y), q = Math.min(r, la / 2, lc / 2);
    if (!q) continue;
    d += ` L${b.x + ((a.x - b.x) / la) * q},${b.y + ((a.y - b.y) / la) * q} Q${b.x},${b.y} ${b.x + ((c.x - b.x) / lc) * q},${b.y + ((c.y - b.y) / lc) * q}`;
  }
  const e = pts[pts.length - 1];
  return `${d} L${e.x},${e.y}`;
}

/** The way of a wire: a plain curve when nothing is in between, otherwise around the boxes, never behind them. */
function curve(a: P, b: P, boxes: Box[] = []): { d: string; mid: P } {
  if (b.x >= a.x + 16) {
    const r = Math.max(24, Math.min(110, (b.x - a.x) * 0.5));
    const at = (t: number) => { const u = 1 - t; return { x: u * u * u * a.x + 3 * u * u * t * (a.x + r) + 3 * u * t * t * (b.x - r) + t * t * t * b.x, y: u * u * u * a.y + 3 * u * u * t * a.y + 3 * u * t * t * b.y + t * t * t * b.y }; };
    const path = Array.from({ length: 41 }, (_, i) => at(i / 40));
    const inWay = boxes.filter((q) => path.some((p) => p.x > q.x - 3 && p.x < q.x + W + 3 && p.y > q.y - 5 && p.y < q.y + q.h + 5) && !(Math.abs(q.x + W - a.x) < 1 && a.y > q.y && a.y < q.y + q.h) && !(Math.abs(q.x - b.x) < 1 && b.y > q.y && b.y < q.y + q.h));
    if (!inWay.length) return { d: `M${a.x},${a.y} C${a.x + r},${a.y} ${b.x - r},${b.y} ${b.x},${b.y}`, mid: at(0.5) };
    const x0 = Math.min(...inWay.map((q) => q.x)) - 15, x1 = Math.max(...inWay.map((q) => q.x + W)) + 15;
    const over = boxes.filter((q) => q.x < x1 && q.x + W > x0); // everything the lane passes by
    const clear = (y: number) => !over.some((q) => y > q.y - 8 && y < q.y + q.h + 8);
    const lanes = over.flatMap((q) => [q.y - 16, q.y + q.h + 16]).filter(clear).sort((p, q) => Math.abs(p - a.y) + Math.abs(p - b.y) - Math.abs(q - a.y) - Math.abs(q - b.y));
    const y = lanes[0] ?? a.y, xa = Math.max(a.x + 9, x0), xb = Math.min(b.x - 9, x1);
    return { d: rounded([a, { x: xa, y: a.y }, { x: xa, y }, { x: xb, y }, { x: xb, y: b.y }, b]), mid: { x: (xa + xb) / 2, y } };
  }
  // backwards: out to the right, across between the two boxes, and in from the left
  const own = boxes.filter((q) => (Math.abs(q.x + W - a.x) < 1 && a.y > q.y - 1 && a.y < q.y + q.h + 1) || (Math.abs(q.x - b.x) < 1 && b.y > q.y - 1 && b.y < q.y + q.h + 1));
  const inside = (y: number) => own.some((q) => y > q.y - 6 && y < q.y + q.h + 6);
  const ys = [(a.y + b.y) / 2, ...own.flatMap((q) => [q.y - 13, q.y + q.h + 13])].filter((y) => !inside(y)).sort((p, q) => Math.abs(p - a.y) + Math.abs(p - b.y) - Math.abs(q - a.y) - Math.abs(q - b.y));
  const y = ys[0] ?? (a.y + b.y) / 2;
  return { d: rounded([a, { x: a.x + 20, y: a.y }, { x: a.x + 20, y }, { x: b.x - 20, y }, { x: b.x - 20, y: b.y }, b]), mid: { x: (a.x + b.x) / 2, y } };
}

/** The way to the switch of a module: up beside what it leaves, along above the module, and down into it. Around the boxes, never behind them. */
function fromAbove(a: P, b: P, boxes: Box[] = [], rank = 0, higher = 0): { d: string; mid: P } {
  const y = b.y - 10 - higher, first = a.x + 30 + 7 * rank;
  const free = (p: P, q: P) => !boxes.some((o) => Math.max(p.x, q.x) > o.x - 5 && Math.min(p.x, q.x) < o.x + W + 5 && Math.max(p.y, q.y) > o.y - 5 && Math.min(p.y, q.y) < o.y + o.h + 5);
  const long = (l: P[]) => l.slice(1).reduce((n, p, i) => n + Math.abs(p.x - l[i].x) + Math.abs(p.y - l[i].y), 0), shortest = (l: P[][]) => l.sort((p, q) => long(p) - long(q))[0];
  const xs = [first, ...boxes.flatMap((o) => [o.x - 14, o.x + W + 14])], starts = xs.filter((x) => x >= a.x + 10 && free({ x: a.x + 6, y: a.y }, { x, y: a.y }));
  const straight = (x: number): P[] => [a, { x, y: a.y }, { x, y }, { x: b.x, y }, b];
  const ends = (x: number, from: number) => free({ x, y: from }, { x, y }) && free({ x, y }, { x: b.x, y });
  const simple = starts.filter((x) => ends(x, a.y));
  let pts = simple[0] === first ? straight(first) : shortest(simple.map(straight));
  if (!pts) {
    const two: P[][] = [];
    for (const x of starts) for (const h of boxes.flatMap((o) => [o.y - 16, o.y + o.h + 16])) {
      if (!free({ x, y: a.y }, { x, y: h })) continue;
      for (const x2 of xs) if (free({ x, y: h }, { x: x2, y: h }) && ends(x2, h)) two.push([a, { x, y: a.y }, { x, y: h }, { x: x2, y: h }, { x: x2, y }, { x: b.x, y }, b]);
    }
    pts = shortest(two) || straight(first);
  }
  const k = pts.slice(1).map((p, i) => Math.hypot(p.x - pts[i].x, p.y - pts[i].y)).reduce((best, l, i, all) => (l > all[best] ? i : best), 0);
  return { d: rounded(pts), mid: { x: (pts[k].x + pts[k + 1].x) / 2, y: (pts[k].y + pts[k + 1].y) / 2 } };
}

/** The place of a regulator: on the left, so that its switches go straight to the modules, and below what is there. */
function below(boxes: Box[]): [number, number] {
  const x = Math.min(...boxes.map((b) => b.x));
  return [Math.round(x), Math.round(Math.max(...boxes.filter((b) => b.x < x + W + 20).map((b) => b.y + b.h)) + 34)];
}

/** Places for boxes that have none: what feeds goes left of what it feeds. */
function tidy(a: Assembly, infos: Record<string, Info>, sensors: number): Record<string, [number, number]> {
  const ids = a.modules.map((p) => p.id), depth: Record<string, number> = Object.fromEntries(ids.map((i) => [i, 0]));
  const links = a.wires.filter((w) => !w.delayed && !w.to.endsWith(".active")).map((w) => [split(w.from).node, split(w.to).node]).filter(([x, y]) => x in depth && y in depth && x !== y);
  for (let k = 0; k < ids.length; k++) for (const [x, y] of links) if (depth[y] <= depth[x] && depth[x] < ids.length) depth[y] = depth[x] + 1;
  const height = (id: string) => {
    const i = infos[a.modules.find((p) => p.id === id)!.controller];
    const st = (i?.state_outputs || []).length > 1 ? i.state_outputs : [];
    const n = (l?: Port[]) => bundle(l || []).length;
    return HEAD + ROW * (Math.max(n(i?.inputs), n(i?.outputs)) + 2 + (st.length ? 1 + st.filter((s) => a.wires.some((w) => w.from === `${id}.${s.name}`)).length : 0)) + FOOT;
  };
  const step = W + 74, cols: string[][] = [];
  for (const i of ids) (cols[depth[i]] ||= []).push(i);
  const out: Record<string, [number, number]> = {}, place: Record<string, number> = {};
  const senses = sensors > 0 || !ids.length, x0 = senses ? step : 0;
  let tall = 0;
  cols.forEach((c, k) => {
    // each module level with what feeds it
    const want = (i: string) => { const f = links.filter(([, y]) => y === i).map(([x]) => place[x]).filter((v) => v != null); return f.length ? f.reduce((p, q) => p + q, 0) / f.length : ids.indexOf(i) * 60; };
    c.sort((i, j) => want(i) - want(j));
    let y = 0;
    for (const i of c) {
      out[i] = [x0 + k * step, y];
      place[i] = y;
      y += height(i) + 26;
    }
    tall = Math.max(tall, y);
  });
  out.sensor = [senses ? 0 : -40, senses ? 0 : tall + 10];
  out.in = [0, senses ? HEAD + ROW * (sensors + 1) + 40 : 0];
  out.out = [x0 + Math.max(1, cols.length) * step, 0];
  return out;
}
