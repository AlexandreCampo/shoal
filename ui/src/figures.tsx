import { useEffect, useRef, useState } from "preact/hooks";
import { Download, Pencil, Plus, Table, Trash2 } from "lucide-preact";
import { act, fmt, type Params } from "./api";
import { refer, span, usePoint } from "./point";
import { Button, Menu, Num, Pop } from "./ui";

export type Spec = Record<string, any>;
export type Fields = { name: string; label: string; kind: "choice" | "text" | "number" | "values" | "check"; options?: [string, string][]; about?: string; wide?: boolean }[];

/** One figure: drawn by the server, with its caption, its numbers and its settings. */
export function Figure({ path, index, spec, extra, stamp, fields, onChange, onRemove, fixed }: { path: string; index: number; spec: Spec; extra?: Record<string, unknown>; stamp: string; fields: (s: Spec) => Fields; onChange: (s: Spec) => void; onRemove?: () => void; fixed?: boolean }) {
  const [f, setF] = useState<any>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [table, setTable] = useState(false);
  const [edit, setEdit] = useState(false);
  const turn = useRef(0);
  const image = usePoint<HTMLImageElement>((b, click) => {
    // a rectangle on a graph is a range of values on its axes
    const r = image.current!.getBoundingClientRect(), name = `figure ${index + 1}`, of = `${name}${f.title ? ` “${f.title}”` : ""} of ${path} (${f.spec.kind || "curve"}; ${f.caption})`;
    if (click) return { label: name, text: of, see: true };
    const X = (v: number) => (v - r.left) / r.width, Y = (v: number) => (v - r.top) / r.height;
    const inside = (f.axes || []).map((a: any) => {
      const [x, y, w, h] = a.box, x0 = (X(b.x0) - x) / w, x1 = (X(b.x1) - x) / w, y0 = 1 - (Y(b.y1) - y) / h, y1 = 1 - (Y(b.y0) - y) / h;
      if (x1 <= 0 || x0 >= 1 || y1 <= 0 || y0 >= 1) return null;
      return `${a.title ? `in the panel “${a.title}”, ` : ""}${a.x.label || "horizontal axis"}: ${span(a.x, x0, x1)}; ${a.y.label || "vertical axis"}: ${span(a.y, y0, y1)}`;
    }).filter(Boolean);
    return { label: `part of ${name}`, text: `a part of ${of}. The rectangle covers ${inside.length ? inside.join("; and ") : "no axes, only what is around them"}`, see: true };
  });
  const what = JSON.stringify([path, spec, extra, stamp]);
  useEffect(() => {
    const n = ++turn.current;
    setBusy(true);
    const t = setTimeout(async () => {
      try {
        const r = await act("plot", { path, figure: spec, ...extra });
        if (n === turn.current) setF(r), setError("");
      } catch (e: any) {
        if (n === turn.current) setError(e.message);
      }
      if (n === turn.current) setBusy(false);
    }, f ? 160 : 0);
    return () => clearTimeout(t);
  }, [what]);
  const save = (form: string) => { const a = document.createElement("a"); a.href = `/api/figure?path=${encodeURIComponent(path)}&n=${index}&form=${form}`; a.download = ""; a.click(); };
  const wide = spec.panel || (f && f.spec.panel);
  return (
    <figure class={`figure ${busy ? "busy" : ""} ${wide ? "wide" : ""}`}>
      <div class="row between">
        <h4>{spec.title || f?.title || "Figure " + (index + 1)}</h4>
        <span class="row tight">
          {!fixed && <button type="button" class={`icon ${edit ? "on" : ""}`} title="Change this figure" aria-label="Change this figure" onClick={() => setEdit(!edit)}><Pencil size={14} /></button>}
          <button type="button" class={`icon ${table ? "on" : ""}`} title="Its numbers" aria-label="Its numbers" onClick={() => setTable(!table)}><Table size={14} /></button>
          <Menu title="Save as a file" label={<Download size={14} />} items={[{ label: "PDF", run: () => save("pdf") }, { label: "SVG", run: () => save("svg") }, { label: "PNG", run: () => save("png") }]} />
          {onRemove && <button type="button" class="icon" title="Remove this figure" aria-label="Remove this figure" onClick={onRemove}><Trash2 size={14} /></button>}
        </span>
      </div>
      {edit && <Form spec={spec} fields={fields({ ...(f?.spec || {}), ...spec })} shown={f?.spec || {}} onChange={onChange} />}
      {error ? <p class="warn">{error}</p> : f && (table ? <Numbers columns={f.columns} rows={f.rows} /> : <img ref={image} alt={f.caption} src={"data:image/svg+xml;charset=utf-8," + encodeURIComponent(f.picture)} />)}
      {f && !error && <figcaption>{f.caption}</figcaption>}
    </figure>
  );
}

export function Numbers({ columns, rows }: { columns: string[]; rows: any[][] }) {
  return (
    <div class="numbers">
      <table>
        <thead><tr>{columns.map((c) => <th key={c}>{c.replace(/_/g, " ")}</th>)}</tr></thead>
        <tbody>{rows.slice(0, 400).map((r, i) => <tr key={i} {...refer(`row ${i + 1}`, `the row of numbers: ${columns.map((c, j) => `${c} = ${typeof r[j] === "number" ? fmt(r[j]) : r[j] ?? "none"}`).join(", ")}`)}>{r.map((v, j) => <td key={j} class={typeof v === "number" ? "n" : ""}>{typeof v === "number" || v == null ? fmt(v) : String(v)}</td>)}</tr>)}</tbody>
      </table>
      {rows.length > 400 && <p class="quiet">{rows.length - 400} more rows.</p>}
    </div>
  );
}

function Form({ spec, fields, shown, onChange }: { spec: Spec; fields: Fields; shown: Spec; onChange: (s: Spec) => void }) {
  const set = (k: string, v: any) => {
    const n = { ...spec };
    const parts = k.split(".");
    if (parts.length === 2) n[parts[0]] = { ...(n[parts[0]] || {}), [parts[1]]: v };
    else if (v === "" || v == null || v === false) delete n[k];
    else n[k] = v;
    onChange(n);
  };
  const get = (s: Spec, k: string) => k.split(".").reduce((o: any, p) => o?.[p], s);
  return (
    <div class="form">
      {fields.map((f) => {
        const v = get(spec, f.name), auto = get(shown, f.name);
        return (
          <label key={f.name} title={f.about} class={f.wide ? "full" : ""}>
            {f.label}
            {f.kind === "choice" ? (
              <select value={v ?? auto ?? ""} onChange={(e) => set(f.name, e.currentTarget.value)}>{f.options!.map(([a, b]) => <option key={a} value={a}>{b}</option>)}</select>
            ) : f.kind === "number" ? <Num value={v} placeholder="auto" onChange={(x) => set(f.name, x)} />
            : f.kind === "check" ? <input type="checkbox" checked={!!v} onChange={(e) => set(f.name, e.currentTarget.checked)} />
            : f.kind === "values" ? <Values value={v || []} onChange={(x) => set(f.name, x)} />
            : <input key={String(v)} defaultValue={v ?? ""} placeholder={typeof auto === "string" ? auto : ""} onBlur={(e) => e.currentTarget.value !== (v ?? "") && set(f.name, e.currentTarget.value)} onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()} />}
          </label>
        );
      })}
    </div>
  );
}

/** A list of numbers typed with commas or spaces. */
export function Values({ value, onChange, placeholder = "1, 2, 5" }: { value: number[]; onChange: (v: number[]) => void; placeholder?: string }) {
  const [t, set] = useState<string | null>(null);
  const done = () => {
    if (t === null) return;
    const v = t.split(/[\s,;]+/).filter(Boolean).map(Number).filter(isFinite);
    if (v.length) onChange(v);
    set(null);
  };
  return <input class="list" placeholder={placeholder} value={t ?? value.join(", ")} onInput={(e) => set(e.currentTarget.value)} onBlur={done} onKeyDown={(e) => e.key === "Enter" && done()} />;
}

export function AddFigure({ kinds, onAdd }: { kinds: [string, string, string][]; onAdd: (kind: string) => void }) {
  return (
    <Pop wide={330} button={(o, t) => <Button kind={o ? "on" : ""} onClick={t}><Plus size={14} />Figure</Button>}>
      {(close) => <div class="picklist"><div class="options">{kinds.map(([k, l, n]) => <button type="button" key={k} onClick={() => { close(); onAdd(k); }}><b>{l}</b><small>{n}</small></button>)}</div></div>}
    </Pop>
  );
}

export const nameParam = (n: string, p: Params) => { const s = n.replace(/^(task|controller)\./, "").replace(/_/g, " "); return p[n]?.about && p[n].about!.length < 44 ? `${s}: ${p[n].about}` : s; };
