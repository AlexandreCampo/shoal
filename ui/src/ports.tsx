import { ChevronDown, ChevronRight, Plus } from "lucide-preact";
import { useState } from "preact/hooks";
import { fmt } from "./api";
import { bundle, type Row } from "./senses";
import { refer } from "./point";
import { Button, Pop } from "./ui";

export type PortInfo = { name: string; type: string; about?: string; value?: number; reads?: { source: string } | null };
type Types = Record<string, { colour: string; about?: string }>;

/** A controller seen as a module: what goes in, what comes out, of which type, and where it is wired. */
export function Ports({ name, inputs, outputs, states, types, wires, values, senses, onAdd }: {
  name: string; inputs: PortInfo[]; outputs: PortInfo[]; states?: PortInfo[]; types: Types;
  /** Inside an assembly: the wires of this module, by port. */
  wires?: { to: Record<string, string[]>; from: Record<string, string[]> }; values?: Record<string, number>; senses?: string[]; onAdd?: (kind: "input" | "output", name: string, type: string, about: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [unfolded, setUnfolded] = useState<string[]>([]);
  const st = (states || []).length > 1 ? states! : [];
  const Port = ({ p, side }: { p: PortInfo; side: "in" | "out" }) => {
    const joined = wires ? (side === "in" ? wires.to[p.name] : wires.from[p.name]) || [] : [];
    const rest = side === "in" ? (joined.length ? "" : p.reads ? `reads ${p.reads.source.replace(/_/g, " ")}` : `${fmt(values?.[p.name] ?? p.value ?? 0)} when nothing is wired`) : "";
    return (
      <li class={side} {...refer(`${side}put ${p.name}`, `the ${side}put ${p.name} (${p.type}) of ${name}${p.about ? `: ${p.about}` : ""}${joined.length ? `, wired ${side === "in" ? "from" : "to"} ${joined.join(", ")}` : ""}`)}>
        <i style={{ "--c": types[p.type]?.colour || "#5b6b73" } as any} class={`${joined.length ? "joined" : ""} ${p.name.startsWith("at_") ? "state" : ""}`} />
        <div>
          <b>{p.name.replace(/^at_/, "").replace(/_/g, " ")}</b> <em title={types[p.type]?.about}>{p.type}</em>
          {p.about && !p.name.startsWith("at_") && <small>{p.about}</small>}
          {joined.length > 0 && <small class="to">{side === "in" ? "← " : "→ "}{joined.map((j) => j.replace(".at_", ", state ").replace(/\./, " · ").replace(/_/g, " ")).join(", ")}</small>}
          {wires && !joined.length && side === "out" && <small>not wired</small>}
          {rest && <small>{rest}</small>}
        </div>
      </li>
    );
  };
  /** Ports that go together take one line, which unfolds. */
  const Line = ({ r, side }: { r: Row<PortInfo>; side: "in" | "out" }) => {
    if (r.port) return <Port p={r.port} side={side} />;
    const k = side + r.key, shown = unfolded.includes(k), of = side === "in" ? wires?.to : wires?.from, all = r.members!.map((m) => of?.[m.name] || []);
    const nodes = [...new Set(all.flat().map((x) => x.split(".")[0]))].filter((n) => all.every((l) => l.some((x) => x.startsWith(n + "."))));
    return (
      <>
        <li class={side} {...refer(`${side}puts ${r.label}`, `the ${side}puts ${r.members!.map((m) => m.name).join(", ")} (${r.type}) of ${name}`)}>
          <i style={{ "--c": types[r.type]?.colour || "#5b6b73" } as any} class={`many ${all.some((l) => l.length) ? "joined" : ""}`} />
          <div><button type="button" class="link" aria-expanded={shown} onClick={() => setUnfolded(shown ? unfolded.filter((x) => x !== k) : [...unfolded, k])}><b>{r.label}</b><ChevronRight size={12} class={shown ? "down" : ""} /></button> <em>{r.type}</em>{!shown && r.about && <small>{r.about.replace(/^(Forward|Left) component/, "Components")}</small>}{!shown && nodes.length > 0 && <small class="to">{side === "in" ? "← " : "→ "}{nodes.map((n) => n.replace(/_/g, " ")).join(", ")}</small>}{!shown && !nodes.length && all.some((l) => l.length) && <small class="to">some of them are wired</small>}</div>
        </li>
        {shown && r.members!.map((m) => <Port key={m.name} p={m} side={side} />)}
      </>
    );
  };
  return (
    <div class="ports">
      <div>
        <h5>Inputs {onAdd && <Add kind="input" types={types} onAdd={onAdd} />}</h5>
        <ul>{bundle(inputs).map((r) => <Line key={r.key} r={r} side="in" />)}</ul>
        {!inputs.length && <p class="quiet">None{senses?.length ? `: it reads ${senses.map((s) => s.replace(/_/g, " ")).join(", ")} by itself` : ""}.</p>}
        {inputs.length > 0 && !!senses?.length && <p class="quiet">It also reads {senses.map((s) => s.replace(/_/g, " ")).join(", ")} by itself.</p>}
      </div>
      <div class="body"><b>{name}</b></div>
      <div>
        <h5>Outputs {onAdd && <Add kind="output" types={types} onAdd={onAdd} />}</h5>
        <ul>{bundle(outputs).map((r) => <Line key={r.key} r={r} side="out" />)}</ul>
        {!outputs.length && <p class="quiet">None yet.</p>}
        {st.length > 0 && <button type="button" class="link small" onClick={() => setOpen(!open)}>{open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}its {st.length} states, as switches for other modules</button>}
        {open && <ul>{st.map((p) => <Port key={p.name} p={p} side="out" />)}</ul>}
      </div>
    </div>
  );
}

function Add({ kind, types, onAdd }: { kind: "input" | "output"; types: Types; onAdd: (kind: "input" | "output", name: string, type: string, about: string) => void }) {
  const [name, setName] = useState(""), [type, setType] = useState("level"), [about, setAbout] = useState("");
  const ok = /^[a-z][a-z0-9_]*$/.test(name) && !name.includes("__");
  return (
    <Pop wide={250} button={(_, t) => <button type="button" class="icon tiny" title={`Add an ${kind}`} aria-label={`Add an ${kind}`} onClick={t}><Plus size={13} /></button>}>
      {(close) => (
        <form class="add-port" onSubmit={(e) => { e.preventDefault(); if (!ok) return; onAdd(kind, name, type, about); setName(""); setAbout(""); close(); }}>
          <label>Name<input autoFocus value={name} placeholder="lowercase, digits and _" onInput={(e) => setName(e.currentTarget.value)} /></label>
          <label>Type<select value={type} onChange={(e) => setType(e.currentTarget.value)}>{Object.keys(types).map((t) => <option key={t}>{t}</option>)}</select></label>
          <label>Meaning<input value={about} onInput={(e) => setAbout(e.currentTarget.value)} /></label>
          <Button kind="main" disabled={!ok} onClick={(e: any) => e.currentTarget.form.requestSubmit()}>Add the {kind}</Button>
        </form>
      )}
    </Pop>
  );
}
