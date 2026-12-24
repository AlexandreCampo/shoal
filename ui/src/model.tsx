import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import type { Live } from "./api";
import { useChoice } from "./pages";
import { act } from "./api";
import { Editor, Problems } from "./editor";
import { AddFigure, Figure, type Fields, type Spec } from "./figures";
import { Settings, valuesOf } from "./settings";
import { refer } from "./point";
import { Button, Num, Segments, useDelayed } from "./ui";

/** A model: LaTeX that is read by people and computed by the program. */
export function ModelPage({ live, configuration, versions }: { live: Live; configuration?: string; versions: (path: string) => any }) {
  const doc = live.doc!;
  const [mode, setMode] = useState<"read" | "both" | "write">("read");
  const [choice, setChoice] = useChoice(doc.path, configuration);
  const [steady, setSteady] = useState<any[] | null>(null);
  const [info, setInfo] = useState<any>(doc.info);
  const [jump, setJump] = useState<{ line: number; n: number }>();
  useEffect(() => { setInfo(doc.info); setMode(doc.text.trim() ? "read" : "both"); }, [doc.path]);
  useEffect(() => { if (doc.info) setInfo(doc.info); }, [doc.info]);
  // what is typed is shown at once, before it is saved
  const typed = useDelayed(doc.text, 250);
  useEffect(() => {
    let off = false;
    act("check", { path: doc.path, text: typed, settings: doc.settings || "" }).then((r) => !off && r.info && setInfo(r.info)).catch(() => {});
    return () => void (off = true);
  }, [typed]);
  const s = useMemo(() => { try { return { parameters: {}, states: {}, plots: [], ...JSON.parse(doc.settings || "{}") }; } catch { return { parameters: {}, states: {}, plots: [] }; } }, [doc.settings]);
  const latest = useRef(s);
  latest.current = s;
  const put = (more: any, wait = 0) => live.save({ settings: JSON.stringify({ ...latest.current, ...more }) }, wait);
  const values = useMemo(() => Object.fromEntries(Object.entries(valuesOf(info?.parameters || {}, choice, doc.configurations)).filter(([, v]) => v.value != null).map(([k, v]) => [k, v.value])), [info, choice, doc.configurations]);
  const plots: Spec[] = s.plots, states = Object.keys(info?.states || {}), outputs: string[] = info?.outputs || [];
  useEffect(() => {
    let off = false;
    setSteady(null);
    if (states.length && !info?.missing?.length) act("compute", { path: doc.path, what: "steady", values }).then((r) => !off && setSteady(r.steady_states)).catch(() => {});
    return () => void (off = true);
  }, [doc.stamp, JSON.stringify(values)]);
  if (!info) return <div class="edit"><Problems list={doc.problems} /><Editor label="Model" text={doc.text} language="latex" onChange={(t) => live.save({ text: t })} /></div>;
  const params: [string, string][] = Object.keys(info.parameters).map((p) => [p, p]);
  const fields = (f: Spec): Fields => [
    { name: "title", label: "Title", kind: "text", wide: true },
    { name: "kind", label: "Kind", kind: "choice", options: [["curve", "Curve"], ...(states.length ? [["time", "Over time"], ["steady", "Steady states"]] as [string, string][] : []), ["map", "Map"]] },
    ...(f.kind !== "time" ? [{ name: "x", label: "Horizontal axis", kind: "choice", options: params } as Fields[number], { name: "from", label: "From", kind: "number" } as Fields[number], { name: "to", label: "To", kind: "number" } as Fields[number]] : [{ name: "until", label: "Until (s)", kind: "number" } as Fields[number]]),
    { name: "y", label: "Quantity, or a formula", kind: "text", about: `Known: ${outputs.join(", ")}`, wide: f.kind !== "map" },
    ...(f.kind === "map" ? [{ name: "y_axis", label: "Second parameter", kind: "choice", options: params } as Fields[number]] : f.kind !== "steady" ? [{ name: "group.parameter", label: "One curve for each", kind: "choice", options: [["", "none"], ...params] } as Fields[number], ...(f.group?.parameter ? [{ name: "group.values", label: "value of", kind: "values" } as Fields[number]] : [])] : []),
    { name: "y_label", label: "Name of the axis", kind: "text", wide: true },
    ...(f.kind === "curve" || f.kind === "steady" ? [{ name: "log_x", label: "Logarithmic", kind: "check" } as Fields[number]] : []),
  ];
  const clean = (f: Spec) => { const n = { ...f }; if (typeof n.y === "string" && n.y.includes(",") && !n.y.includes("(")) n.y = n.y.split(",").map((q: string) => q.trim()).filter(Boolean); if (n.group && !n.group.parameter) delete n.group; else if (n.group && !n.group.values?.length) { const v = info.parameters[n.group.parameter]?.value || 1; n.group.values = [v / 2, v, v * 2]; } return n; };
  const changed = Object.keys(choice.values || {}).length > 0 || !!choice.configuration;
  const page = (
    <article class="paper">
      {info.html.map((h: any, i: number) => {
        if (h.html != null) return <div key={i} dangerouslySetInnerHTML={{ __html: h.html }} />;
        const e = info.equations[h.equation];
        return (
          <div key={i} class={`equation ${e.kind}`} {...refer(e.name ? `equation of ${e.name}` : "equation", `the equation of line ${e.line}: ${e.latex}`)} title={e.note || ({ definition: `defines ${e.name}`, function: `defines the function ${e.name}`, rate: `differential equation of ${e.name}`, start: `start of ${e.name}` } as any)[e.kind]} onDblClick={() => { setMode("both"); setJump({ line: e.line, n: Date.now() }); }}>
            {e.html ? <div dangerouslySetInnerHTML={{ __html: e.html }} /> : <code>{e.latex}</code>}
            {e.note && <small>{e.note}</small>}
          </div>
        );
      })}
      {!doc.text.trim() && <p class="quiet">Write the model in LaTeX, or ask the assistant to propose one.</p>}
    </article>
  );
  const about = (k: string) => {
    const p = info.parameters[k] || {};
    const set = (more: any) => { setInfo({ ...info, parameters: { ...info.parameters, [k]: { ...p, ...more } } }); put({ parameters: { ...latest.current.parameters, [k]: { ...(latest.current.parameters[k] || {}), ...more } } }, 300); };
    return (
      <div class="define" key={k}>
        <b>{k.replace(/_/g, " ")}</b>
        <input placeholder="meaning" value={p.about || ""} onInput={(e) => set({ about: e.currentTarget.value })} />
        <input class="unit" placeholder="unit" value={p.unit || ""} onInput={(e) => set({ unit: e.currentTarget.value })} />
        <Num placeholder="value" value={p.value} onChange={(v) => set({ value: v })} /><span>from</span><Num placeholder="low" value={p.low} onChange={(v) => set({ low: v })} /><span>to</span><Num placeholder="high" value={p.high} onChange={(v) => set({ high: v })} />
      </div>
    );
  };
  return (
    <div class="split model">
      <div class="edit">
        <div class="row between"><Segments value={mode} onPick={setMode} options={[["read", "Read"], ["both", "Both"], ["write", "LaTeX"]]} /></div>
        <Problems list={doc.problems} />
        <div class={`sheets ${mode}`}>
          {mode !== "read" && <Editor label="Model in LaTeX" text={doc.text} language="latex" goto={jump} onChange={(t) => live.save({ text: t })} />}
          {mode !== "write" && page}
        </div>
      </div>
      <div class="side">
        <div class="card">
          <h4>Parameters</h4>
          {info.missing.length > 0 && <p class="warn">No value yet for {info.missing.join(", ")}. Give one below.</p>}
          <Settings target={doc.path} parameters={Object.fromEntries(Object.entries<any>(info.parameters).filter(([, p]) => p.value != null))} configs={doc.configurations || []} choice={choice} onChange={setChoice} versions={versions}
            onDefault={(v) => put({ parameters: { ...s.parameters, ...Object.fromEntries(Object.entries(v).map(([k, x]) => [k, { ...(s.parameters[k] || {}), value: x }])) } })} />
          <details open={info.missing.length > 0}><summary>Meaning, unit and range of each</summary>{Object.keys(info.parameters).map(about)}
            {states.map((k) => { const st = info.states[k], set = (more: any) => put({ states: { ...s.states, [k]: { ...(s.states[k] || {}), ...more } } }, 200); return <div class="define" key={k}><b>{k}</b><span class="full">state{st.from_text ? "" : ", starts at"}</span>{!st.from_text && <Num value={st.start ?? 0} onChange={(v) => set({ start: v })} />}<span>from</span><Num value={st.low} onChange={(v) => set({ low: v })} /><span>to</span><Num value={st.high} onChange={(v) => set({ high: v })} /></div>; })}
          </details>
        </div>
        {steady && (
          <div class="card">
            <h4>Steady states</h4>
            {steady.length ? <table class="steady"><tbody>{steady.map((q, i) => <tr key={i}><td>{Object.entries(q.states).map(([k, v]) => `${k} = ${+(v as number).toPrecision(3)}`).join(", ")}</td><td class={q.stable ? "ok" : "no"}>{q.stable == null ? "unknown" : q.stable ? "stable" : "unstable"}</td></tr>)}</tbody></table> : <p class="quiet">None between the limits of the states.</p>}
          </div>
        )}
        <div class="row between"><h3>Figures</h3><AddFigure kinds={[["curve", "Curve", "A quantity against a parameter"], ...(states.length ? [["time", "Over time", "The states during time"], ["steady", "Steady states", "Stable and unstable, against a parameter"]] as [string, string, string][] : []), ["map", "Map", "A quantity for two parameters"]]}
          onAdd={(kind) => { const p = Object.keys(info.parameters); put({ plots: [...plots, { kind, title: "", ...(kind === "time" ? {} : { x: p[0], y: kind === "steady" ? states[0] : outputs[outputs.length - 1] }), ...(kind === "map" ? { y_axis: p[1] } : {}) }] }); }} /></div>
        {changed && plots.length > 0 && <p class="quiet">Drawn with the values above. <Button kind="quiet small" onClick={() => setChoice({ path: doc.path })}>Back to the saved values</Button></p>}
        <div class="figures one">
          {plots.map((p, k) => <Figure key={k} path={doc.path} index={k} spec={p} stamp={doc.stamp} extra={{ values: changed ? values : undefined }} fields={fields} onChange={(f) => put({ plots: plots.map((x, j) => (j === k ? clean(f) : x)) }, 200)} onRemove={() => put({ plots: plots.filter((_, j) => j !== k) })} />)}
        </div>
      </div>
    </div>
  );
}
