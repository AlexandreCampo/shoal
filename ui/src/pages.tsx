import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { Dices, Maximize2, Minimize2, Palette, Play, Plus, SlidersHorizontal, X } from "lucide-preact";
import { act, type Choice, configurationPath, type DocEntry, folderOf, fmt, go, type Job, type Live, nameOf, type Overview, span, useKept, useNews } from "./api";
import { Arena, type Recording, STATE_COLOURS } from "./arena";
import { Editor, Problems } from "./editor";
import { FitnessCard } from "./fitness";
import { Icon } from "./icons";
import { useView } from "./point";
import { Ports } from "./ports";
import { closed, naming, opened, RegulatorPanel } from "./regulator";
import type { Palette as Senses } from "./senses";
import { describeChoice, Settings } from "./settings";
import { StateMap } from "./states";
import { create, EVOLUTION } from "./tree";
import { ask, attempt, Button, Line, Num, Picker, Pop, say, Segments } from "./ui";
import { type Assembly, regulatorOf, ROBOT, type Selection, WirePanel, type WireTypes, Wiring } from "./wiring";

export const pick = (docs: DocEntry[], section: string, not = "") => docs.filter((d) => d.path.startsWith(section + "/") && d.path !== not).map((d) => ({ value: d.path, label: d.title, note: d.description, group: folderOf(d.path).split("/").slice(1).join(" / ") || "top folder" }));

/** Said of a controller on the stretched scale. */
export const Stretched = () => <span class="quiet" title="Orders are added and multiplied on a stretched scale, where half of full speed is still full speed. Its text says “stretched”.">stretched scale</span>;

/** A document with its values, on one line: which one, which configuration, what was changed. */
export function Chooser({ docs, section, choice, onChange, placeholder, bare }: { docs: DocEntry[]; section: string; choice: Choice | null; onChange: (c: Choice) => void; placeholder: string; bare?: boolean }) {
  const [doc, setDoc] = useState<any>(null);
  const known = docs.some((d) => d.path === choice?.path);
  const stamp = docs.map((d) => d.path + d.changed + d.version).join();
  useEffect(() => {
    let off = false;
    if (choice?.path && known) act("read", { path: choice.path }).then((d) => !off && setDoc(d)).catch(() => {});
    else setDoc(null);
    return () => void (off = true);
  }, [choice?.path, known, stamp]);
  const words = choice ? describeChoice(choice) : "";
  const parameters = doc?.info ? (section === "controllers" ? { ...doc.info.parameters } : doc.info.parameters) : null;
  return (
    <div class={`chooser ${choice?.path && !known ? "lost" : ""}`}>
      <Picker value={choice?.path} items={pick(docs, section)} placeholder={placeholder} onPick={(p) => onChange({ path: p })} />
      {!bare && parameters && Object.keys(parameters).length > 0 && (
        <Pop wide={470} align="right" button={(o, t) => <button type="button" class={`values ${o ? "on" : ""} ${words ? "set" : ""}`} onClick={t} title={words || "Values: default"}><SlidersHorizontal size={13} /><span>{words || "default values"}</span></button>}>
          {() => <Settings target={choice!.path} parameters={parameters} configs={doc.configurations || []} choice={choice!} onChange={onChange} />}
        </Pop>
      )}
      {choice?.path && !known && <em>not found</em>}
    </div>
  );
}

/** Try one trial. The same on every page: a controller, a task, a seed, and what happened. */
export function Try({ docs, controller, task, onController, onTask, before, broken, scene, tall }: {
  docs: DocEntry[]; controller: Choice | null; task: Choice | null; onController?: (c: Choice) => void; onTask?: (c: Choice) => void; before?: () => Promise<void>; broken?: boolean; scene?: any; tall?: boolean;
}) {
  const [seed, setSeed] = useState(1);
  const [rec, setRec] = useState<Recording | null>(null);
  const [asked, setAsked] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [own, setOwn] = useState<any>(null);
  const about = useRef("");
  useView(() => (rec ? asked !== what && "Something was changed since the trial shown was run." : controller?.path && task?.path && `Chosen for a trial, not run yet: ${controller.path} on ${task.path}, seed ${seed}`));
  const what = JSON.stringify([controller, task, seed]);
  const tk = JSON.stringify(task);
  useEffect(() => {
    // before a trial, the empty scene of the task
    let off = false;
    if (task?.path && !scene) act("scene", { task }).then((d) => !off && setOwn(d.scenario)).catch(() => !off && setOwn(null));
    return () => void (off = true);
  }, [tk, scene]);
  useEffect(() => setRec(null), [controller?.path, task?.path]);
  useEffect(() => {
    // nothing chosen yet: propose what suits
    const [from, set, there] = onTask && !task?.path ? [controller?.path, onTask, true] : onController && !controller?.path ? [task?.path, onController, true] : [undefined, undefined, false];
    if (there && from) act("partner", { path: from }).then((r) => r.path && set!({ path: r.path })).catch(() => {});
  }, [controller?.path, task?.path]);
  const run = async (s = seed) => {
    if (!controller?.path || !task?.path || busy) return;
    setBusy(true);
    setError("");
    try {
      await before?.();
      const r = await act("replay", { controller, task, seed: s }), words = (c: Choice) => `${c.path}${describeChoice(c) ? ` with ${describeChoice(c)}` : ""}`;
      about.current = `${words(controller)} on ${words(task)}, seed ${s}`;
      setRec(r);
      setAsked(JSON.stringify([controller, task, s]));
    } catch (e: any) {
      setError(e.message);
    }
    setBusy(false);
  };
  const latest = useRef(run);
  latest.current = run;
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); latest.current(); } };
    document.addEventListener("keydown", k);
    return () => document.removeEventListener("keydown", k);
  }, []);
  const other = () => { const s = seed + 1; setSeed(s); run(s); };
  return (
    <section class="try">
      <div class="try-bar">
        {onController && <Chooser docs={docs} section="controllers" choice={controller} onChange={onController} placeholder="Try with a controller…" />}
        {onTask && <Chooser docs={docs} section="tasks" choice={task} onChange={onTask} placeholder="Try it on a task…" />}
        <div class="row">
          <label class="seed" title="The seed decides everything random in a trial. The same seed gives the same trial.">seed<Num whole value={seed} low={1} high={1000} onChange={(v) => setSeed(Math.max(1, v))} /></label>
          <button type="button" class="icon" title="Another trial (next seed)" aria-label="Another trial" disabled={!controller?.path || !task?.path || busy || broken} onClick={other}><Dices size={16} /></button>
          <Button kind="main" busy={busy} disabled={!controller?.path || !task?.path || broken} onClick={() => run()} title="Run one trial (Ctrl+Enter)"><Play size={14} />Run</Button>
        </div>
      </div>
      {error && <div class="problems"><p>{error}</p></div>}
      {rec && asked !== what && <p class="stale">The replay shows the values before your last change. Run again to see the difference.</p>}
      {task?.path || rec || scene ? <Arena rec={rec} scene={scene || own} tall={tall} about={rec ? about.current : ""} /> : <div class="empty"><p>Choose a task, then run one trial.</p></div>}
    </section>
  );
}

/** The values a page is looked at with. The configuration is in the address, so that the list on the left shows it. */
export function useChoice(path: string, configuration?: string): [Choice, (c: Choice) => void] {
  const [values, setValues] = useState<Record<string, number>>({});
  useEffect(() => setValues({}), [path, configuration]);
  return [{ path, configuration, values }, (c) => {
    if ((c.configuration || undefined) !== configuration) go(c.configuration ? configurationPath(path, c.configuration) : path);
    setValues(c.values || {});
  }];
}

/** Open a new evolution with this controller and this task. */
export function evolve(controller: Choice, task: Choice | null) {
  return create("experiments", 1, "experiments", JSON.stringify({ ...EVOLUTION, controller: { path: controller.path, ...(controller.configuration ? { configuration: controller.configuration } : {}) }, task: task?.path ? { path: task.path, ...(task.configuration ? { configuration: task.configuration } : {}) } : {} }), `${nameOf(controller.path)}, evolved`);
}
const EvolveButton = ({ controller, task }: { controller: Choice; task: Choice | null }) => <Button kind="quiet" onClick={() => evolve(controller, task)} title="Improve this controller by evolution"><Icon kind="evolution" size={14} />Evolve…</Button>;

/** Wire types, for the colours of ports. */
export function useTypes() {
  const news = useNews();
  const [p, set] = useState<Senses | null>(null);
  useEffect(() => { let off = false; act("palette").then((r) => !off && set(r)).catch(() => {}); return () => void (off = true); }, [news]);
  return p;
}

// ------------------------------------------------------------------ a program

type PageProps = { live: Live; all: Overview; configuration?: string; versions: (path: string) => any };
export function ProgramPage({ live, all, configuration, versions }: PageProps) {
  const doc = live.doc!, info = doc.info;
  const [choice, setChoice] = useChoice(doc.path, configuration);
  const palette = useTypes();
  const [task, setTask] = useKept<Choice | null>("task:" + doc.path, null);
  const [jump, setJump] = useState<{ line: number; n: number }>();
  const last = useRef(info);
  if (info) last.current = info;
  const togo = (line: number) => setJump({ line, n: Date.now() });
  const write = (values: Record<string, number>) => {
    // new defaults go into the first argument of parameter(...)
    let t = doc.text;
    for (const [k, v] of Object.entries(values)) t = t.replace(new RegExp(`^(${k}\\s*=\\s*(?:parameter\\(|input\\([^,]*,\\s*))(?:value\\s*=\\s*)?[^,)]+`, "m"), (_, head) => head + v);
    live.save({ text: t }, 0);
  };
  const shown = last.current;
  /** A new input or output is a line among the declarations at the top. */
  const addPort = (kind: "input" | "output", name: string, type: string, about: string) => {
    const q = (x: string) => JSON.stringify(x), line = kind === "input" ? `${name} = input(${q(type)}, 0${about ? ", " + q(about) : ""})` : `${name} = output(${q(type)}${about ? ", " + q(about) : ""})`;
    const lines = doc.text.split("\n");
    let at = -1;
    lines.forEach((l, i) => { if (/^\w+\s*=\s*(parameter|input|output|variable|message)\(/.test(l) && (kind === "output" || !/=\s*output\(/.test(l))) at = i; });
    if (at < 0) at = Math.max(0, lines.findIndex((l) => /^(@state|def )/.test(l)) - 2);
    // orders used without being declared stay outputs
    const orders = kind === "output" && !info.outputs.some((o: any) => new RegExp(`^${o.name}\\s*=\\s*output\\(`, "m").test(doc.text)) ? info.outputs.map((o: any) => `${o.name} = output(${q(o.type)})`) : [];
    lines.splice(at + 1, 0, ...orders, line);
    live.save({ text: lines.join("\n") }, 0);
    togo(at + 2 + orders.length);
  };
  return (
    <div class="split">
      <div class="edit">
        {shown && palette && <Ports name={doc.title} inputs={shown.inputs} outputs={shown.outputs} states={shown.state_outputs} types={palette.wire_types} senses={shown.senses} onAdd={info ? addPort : undefined} />}
        {shown && <StateMap info={shown} onGo={(s) => togo(doc.text.split("\n").findIndex((l) => new RegExp(`^def ${s}\\(`).test(l)) + 1)} />}
        <Problems list={doc.problems} onGo={togo} />
        <Editor label="Program" text={doc.text} language="python" problems={doc.problems} goto={jump} onChange={(t) => live.save({ text: t })} />
        {info && <p class="facts">{info.senses.length ? `Senses: ${info.senses.join(", ").replace(/_/g, " ")}.` : "Uses no sense."} {info.variables.length ? `Memory: ${info.variables.join(", ")}.` : "No memory."}</p>}
      </div>
      <div class="side">
        <Try docs={all.documents} controller={choice} task={task} onTask={setTask} before={live.flush} broken={!info} />
        {shown && Object.keys(shown.parameters).length > 0 && <div class="card"><div class="row between"><h4>Parameters</h4><EvolveButton controller={choice} task={task} /></div><Settings target={doc.path} parameters={shown.parameters} configs={doc.configurations || []} choice={choice} onChange={setChoice} onDefault={write} versions={versions} /></div>}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ an assembly

export function AssemblyPage({ live, all, configuration, versions }: PageProps) {
  const doc = live.doc!, info = doc.info;
  const [choice, setChoice] = useChoice(doc.path, configuration);
  const [task, setTask] = useKept<Choice | null>("task:" + doc.path, null);
  const [selection, select] = useState<Selection>(null);
  const palette = useTypes();
  const [mode, setMode] = useState<"wiring" | "text">("wiring");
  const [read, setModule] = useState<any>(null);
  const last = useRef(info);
  const [large, setLarge] = useKept("large canvas", false);
  if (info) last.current = info;
  useEffect(() => select(null), [doc.path]);
  const value = useMemo<Assembly | null>(() => { try { const d = JSON.parse(doc.text); return { ...d, modules: d.modules || [], wires: d.wires || [], outputs: d.outputs || [] }; } catch { return null; } }, [doc.text]);
  const put = (a: Assembly, wait = 0) => live.save({ text: JSON.stringify(a, null, 2) }, wait);
  const drawn = useMemo(() => value && opened(value), [value]); // with the wires of regulators, as on the canvas
  const picked = selection && "wires" in selection ? selection.wires.map((i) => drawn?.wires[i]).filter((w) => !!w) : [];
  const regulator = selection && "module" in selection ? value?.regulators?.find((r) => r.id === selection.module) : picked[0] && value && regulatorOf(value, picked[0]);
  const chosen = selection && "module" in selection ? value?.modules.find((p) => p.id === selection.module) : undefined;
  useEffect(() => {
    let off = false; // the panel keeps its height while the next module is read
    if (chosen) act("read", { path: chosen.controller }).then((d) => !off && setModule(d)).catch(() => {});
    return () => void (off = true);
  }, [chosen?.controller, chosen?.id]);
  useView(() => value && (mode === "text" ? "It is shown as text." : `Its canvas is shown.${chosen ? ` The module ${chosen.id} (${chosen.controller}) is selected.` : regulator ? ` The regulator ${regulator.id} is selected.` : picked.length ? ` Selected: ${picked.map((w) => `the wire ${w.from} → ${w.to}`).join(", ")}.` : ""}`));
  if (!value || !palette) return value ? null : <div class="edit"><Problems list={doc.problems} /><Editor label="Assembly" text={doc.text} language="json" onChange={(t) => live.save({ text: t })} /></div>;
  const library = all.documents.filter((d) => d.path.startsWith("controllers/") && d.path !== doc.path);
  const fed = new Set(value.wires.map((w) => w.to));
  const module = read?.path === chosen?.controller ? read : null;
  const moduleParams = module?.info && chosen ? { ...module.info.parameters, ...Object.fromEntries(module.info.inputs.filter((i: any) => !fed.has(`${chosen.id}.${i.name}`) && !i.reads).map((i: any) => [i.name, { value: i.value, about: i.about || "Input, not wired" }])) } : null;
  return (
    <div class={`split wide ${large ? "large" : ""}`}>
      <div class="edit">
        <div class="row between">
          <Segments value={mode} onPick={setMode} options={[["wiring", "Wiring"], ["text", "Text"]]} />
          {value.stretched && <Stretched />}
          <span class="row tight"><WireTypesButton types={palette.wire_types} /><Button kind="quiet" onClick={() => setLarge(!large)} title={large ? "Canvas and trial side by side" : "Give the canvas the whole width"}>{large ? <Minimize2 size={14} /> : <Maximize2 size={14} />}{large ? "Side by side" : "Large"}</Button></span>
        </div>
        {mode === "text" ? (
          <><Problems list={doc.problems} /><Editor label="Assembly" text={doc.text} language="json" onChange={(t) => live.save({ text: t })} /></>
        ) : (
          <Wiring key={doc.path} value={value} onChange={put} library={library} palette={palette} selection={selection} onSelect={select} problem={doc.problems[0]?.message} />
        )}
        {mode === "wiring" && (
          <div class="card under">
            {regulator ? (
              <RegulatorPanel value={value} id={regulator.id} near={picked.flatMap((w) => [w.from, w.to.replace(/\.active$/, "")])} onChange={put} />
            ) : selection && "wires" in selection && picked.length ? (
              <WirePanel value={drawn!} ids={selection.wires} onChange={(a) => put(closed(a))} onRegulator={(id) => select({ module: id })} />
            ) : chosen ? (
              <div class="panel">
                <h4>{chosen.id.replace(/_/g, " ")} <button type="button" class="link" onClick={() => go(chosen.controller)}>{nameOf(chosen.controller)}</button></h4>
                {module?.info?.description && <p class="quiet clamp">{module.info.description}</p>}
                {(value.regulators || []).flatMap((r) => Object.keys(r.switches || {}).filter((t) => t === chosen.id || t.startsWith(chosen.id + ".")).map((t) => <p key={r.id + t} class="quiet">{t === chosen.id ? "It is" : `${naming(t)} is`} controlled by the regulator <button type="button" class="link" onClick={() => select({ module: r.id })}>{r.id.replace(/_/g, " ")}</button>.</p>))}
                {module?.info && <Ports name={chosen.id.replace(/_/g, " ")} inputs={module.info.inputs} outputs={module.info.outputs} states={module.info.state_outputs} types={palette.wire_types} senses={module.info.senses} values={chosen.values} wires={{
                  to: group(value.wires.filter((w) => w.to.startsWith(chosen.id + ".")).map((w) => [w.to.slice(chosen.id.length + 1), w.from])), from: group(drawn!.wires.filter((w) => w.from.startsWith(chosen.id + ".")).map((w) => [w.from.slice(chosen.id.length + 1), regulatorOf(value, w)?.id || w.to])),
                }} />}
                {moduleParams && <Settings inside target={chosen.controller} parameters={moduleParams} configs={module.configurations || []} choice={{ path: chosen.controller, values: chosen.values }}
                  onChange={(c) => put({ ...value, modules: value.modules.map((p) => (p.id === chosen.id ? { id: p.id, controller: p.controller, ...(c.values && Object.keys(c.values).length ? { values: c.values } : {}) } : p)) }, 300)} />}
              </div>
            ) : (
              <div class="panel">
                <Line many value={value.description || ""} placeholder="What does this assembly do?" onSave={(v) => put({ ...value, description: v })} />
                <Ports name={doc.title} inputs={(value.inputs || []).map((i) => ({ type: "level", ...i }))} outputs={value.outputs.map((o) => ({ ...o, type: o.type || ROBOT[o.name]?.[0] || "level", about: ROBOT[o.name]?.[1] }))} types={palette.wire_types}
                  onAdd={(kind, name, type, about) => { const list = kind === "input" ? value.inputs || [] : value.outputs; if (list.some((x) => x.name === name)) return say(`${name} is there already.`); put({ ...value, [kind + "s"]: [...list, { name, type, ...(about ? { about } : {}) }] }); }} />
                <p class="quiet">Drag from a port to join it. Drag the end of a wire to move it. Click a wire or a module to change it. Double-click a module to open it. A regulator decides how much of each signal passes.</p>
              </div>
            )}
          </div>
        )}
      </div>
      <div class="side">
        <Try docs={all.documents} controller={choice} task={task} onTask={setTask} before={live.flush} broken={!info} />
        {last.current && Object.keys(last.current.parameters).length > 0 && <div class="card"><div class="row between"><h4>Parameters, module by module</h4><EvolveButton controller={choice} task={task} /></div><Settings target={doc.path} parameters={last.current.parameters} configs={doc.configurations || []} choice={choice} onChange={setChoice} versions={versions} sections={Object.fromEntries(Object.entries<any>(last.current.modules || {}).map(([k, m]) => [k, m.configurations || []]))}
          onDefault={(values) => put({ ...value, modules: value.modules.map((p) => { const mine = Object.entries(values).filter(([k]) => k.startsWith(p.id + ".")).map(([k, v]) => [k.slice(p.id.length + 1), v] as const).filter(([k]) => !k.includes(".")); return mine.length ? { ...p, values: { ...(p.values || {}), ...Object.fromEntries(mine) } } : p; }), ...(value.regulators ? { regulators: value.regulators.map((r) => (r.parameters ? { ...r, parameters: Object.fromEntries(Object.entries(r.parameters).map(([k, q]) => { const v = values[`${r.id}.${k}`]; return [k, v === undefined ? q : typeof q === "number" ? v : { ...q, value: v }]; })) } : r)) } : {}) })} /></div>}
      </div>
    </div>
  );
}

const group = (pairs: string[][]) => pairs.reduce((o, [k, v]) => ({ ...o, [k]: [...(o[k] || []), v] }), {} as Record<string, string[]>);

function WireTypesButton({ types }: { types: WireTypes }) {
  const save = (t: WireTypes) => attempt(async () => { await act("set_wire_types", { types: t }); });
  const add = async () => {
    const n = await ask({ title: "New wire type", field: "Name (one lowercase word)", yes: "Add" });
    if (!n) return;
    if (!/^[a-z][a-z0-9_]*$/.test(n) || types[n]) return say(`“${n}” cannot be used.`, { bad: true });
    save({ ...types, [n]: { about: "", colour: STATE_COLOURS[Object.keys(types).length % 8], accepts: [] } });
  };
  return (
    <Pop wide={420} align="right" button={(o, t) => <Button kind={`quiet ${o ? "on" : ""}`} onClick={t}><Palette size={14} />Wire types</Button>}>
      {() => (
        <div class="types">
          <p class="quiet">A wire joins two ports of the same type. A type can also accept others.</p>
          {Object.entries(types).map(([n, d]) => (
            <div key={n} class="type">
              <input type="color" aria-label={`Colour of ${n}`} value={d.colour} onChange={(e) => save({ ...types, [n]: { ...d, colour: e.currentTarget.value } })} />
              <b>{n}</b>
              <Line value={d.about || ""} placeholder="What it carries" onSave={(v) => save({ ...types, [n]: { ...d, about: v } })} />
              <div class="accepts">accepts {Object.keys(types).filter((k) => k !== n).map((k) => <label key={k}><input type="checkbox" checked={!!d.accepts?.includes(k)} onChange={(e) => save({ ...types, [n]: { ...d, accepts: e.currentTarget.checked ? [...(d.accepts || []), k] : (d.accepts || []).filter((x) => x !== k) } })} />{k}</label>)}</div>
              {!["motor", "direction", "level"].includes(n) && <button type="button" class="icon tiny" aria-label={`Remove ${n}`} onClick={() => { const { [n]: _, ...rest } = types; save(rest); }}><X size={13} /></button>}
            </div>
          ))}
          <Button onClick={add}><Plus size={14} />Type</Button>
        </div>
      )}
    </Pop>
  );
}

// ------------------------------------------------------------------ a task

export function TaskPage({ live, all, configuration, versions }: PageProps) {
  const doc = live.doc!, info = doc.info;
  const [choice, setChoice] = useChoice(doc.path, configuration);
  const [controller, setController] = useKept<Choice | null>("controller:" + doc.path, null);
  const [scene, setScene] = useState<any>(null);
  const last = useRef(info);
  if (info) last.current = info;
  useEffect(() => {
    let off = false;
    if (info) act("scene", { task: choice }).then((d) => !off && setScene(d.scenario)).catch(() => {});
    return () => void (off = true);
  }, [doc.stamp, JSON.stringify(choice)]);
  const value = useMemo(() => { try { return JSON.parse(doc.text); } catch { return null; } }, [doc.text]);
  const write = (values: Record<string, number>) => value && live.save({ text: JSON.stringify({ ...value, parameters: Object.fromEntries(Object.entries<any>({ ...(value.parameters || {}), ...Object.fromEntries(Object.keys(values).filter((k) => !value.parameters?.[k]).map((k) => { const { always: _, ...p } = shown.parameters[k]; return [k, p]; })) }).map(([k, p]) => [k, k in values ? { ...p, value: values[k] } : p])) }, null, 2) }, 0);
  const shown = last.current;
  return (
    <div class="split">
      <div class="edit">
        {value && <Line many class="lead" value={value.description || ""} placeholder="What must the robots do?" onSave={(v) => live.save({ text: JSON.stringify({ ...value, description: v }, null, 2) }, 0)} />}
        {shown && <div class="card"><h4>Parameters</h4><Settings target={doc.path} parameters={shown.parameters} configs={doc.configurations || []} choice={choice} onChange={setChoice} onDefault={write} versions={versions} /></div>}
        {value && shown && <FitnessCard task={doc.path} value={value.fitness || {}} measures={shown.measures} configs={doc.configurations || []} controller={controller} onChange={(f) => { const { fitness: _, ...rest } = value; live.save({ text: JSON.stringify(Object.keys(f).length ? { ...rest, fitness: f } : rest, null, 2) }, 200); }} />}
        {shown && <p class="facts">Robots sense: {shown.senses.join(", ").replace(/_/g, " ") || "nothing"}. Measured: {shown.measures.join("; ") || "nothing"}.</p>}
        <Problems list={doc.problems} />
        <Editor label="Task" text={doc.text} language="json" onChange={(t) => live.save({ text: t })} />
      </div>
      <div class="side">
        <Try docs={all.documents} controller={controller} task={choice} onController={setController} before={live.flush} broken={!info} scene={scene} />
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ jobs, wherever they are shown

export function JobLine({ job, onStop }: { job: Job; onStop?: () => void }) {
  const on = job.state === "running" || job.state === "waiting", module = job.total ? job.done / job.total : 0;
  return (
    <div class={`job ${job.state}`}>
      <div class="row between">
        <span>{job.state === "waiting" ? "Waiting" : job.state === "running" ? "Running" : job.state} {job.place === "here" ? "on this computer" : `on ${job.place}`}{job.kind === "batch" && <>, <b>{job.done.toLocaleString("en")}</b> of {job.total.toLocaleString("en")} trials</>}</span>
        <span class="quiet">{span(job.seconds)}{on && onStop && <Button kind="quiet small" onClick={onStop}>Stop</Button>}</span>
      </div>
      {on && <div class={`bar ${job.kind === "training" || job.state === "waiting" ? "unknown" : ""}`}><i style={{ width: `${module * 100}%` }} /></div>}
      {job.rounds && job.rounds.length > 0 && <p class="quiet">Round {job.rounds.length}: error {fmt(job.rounds[job.rounds.length - 1].error)}</p>}
      {job.note && <p class="warn">{job.note}</p>}
      {job.error && <p class="warn">{job.error}</p>}
    </div>
  );
}
