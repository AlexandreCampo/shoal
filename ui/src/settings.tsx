import { Save } from "lucide-preact";
import type { ComponentChildren } from "preact";
import { act, type Choice, type Config, fmt, type Params } from "./api";
import { refer, useView } from "./point";
import { ask, attempt, Button, Changed, Menu, Num, Picker, say, Slider } from "./ui";

/** The values of a document: its defaults, one of its configurations on top, and changes made by hand on top of that. */
export function valuesOf(parameters: Params, choice: Choice | null | undefined, configs: Config[] = []) {
  const saved = configs.find((c) => c.name === choice?.configuration)?.values || {};
  const out: Record<string, { value: number | null; base: number | null; saved: boolean }> = {};
  for (const [k, p] of Object.entries(parameters)) {
    const base = saved[k] ?? p.value;
    out[k] = { value: choice?.values?.[k] ?? base, base, saved: k in saved };
  }
  return out;
}

/** The parameters of a controller, a task or a model with its configurations. An assembly has one section per module. */
export function Settings({ target, parameters, configs, choice, onChange, onDefault, sections, inside, versions }: {
  target: string; parameters: Params; configs: Config[]; choice: Choice; onChange: (c: Choice) => void;
  /** Write values into the document itself. */
  onDefault?: (values: Record<string, number>) => void;
  /** The configurations of each module's own controller, to fill its section from. */
  sections?: Record<string, Config[]>;
  /** The values are those of a module and are written where it is used: its configurations only fill them. */
  inside?: boolean; versions?: (path: string) => ComponentChildren;
}) {
  const v = valuesOf(parameters, choice, configs), changes = Object.keys(choice.values || {});
  const now = inside ? undefined : configs.find((c) => c.name === choice.configuration);
  const set = (k: string, x: number) => {
    const values = { ...(choice.values || {}), [k]: x };
    if (x === v[k].base) delete values[k];
    onChange({ ...choice, values });
  };
  const known = (o: Record<string, number>) => Object.fromEntries(Object.entries(o).filter(([k]) => k in parameters));
  const all = () => known({ ...(now?.values || {}), ...(choice.values || {}) });
  const lost = now ? Object.keys(now.values).filter((k) => !(k in parameters)) : [];
  const save = async (values = all(), description = "") => {
    const name = await ask({ title: "Save these values as a configuration", field: "Name", value: now ? now.name + " 2" : "", yes: "Save" });
    if (!name) return;
    await attempt(async () => {
      await act("configure", { path: target, name, values, description });
      onChange({ ...choice, configuration: name, values: {} });
      say(`Saved as ${name}.`);
    });
  };
  const update = (description = now!.description, values = all()) => attempt(async () => {
    await act("configure", { path: target, name: now!.name, values, description, replace: true });
    onChange({ ...choice, values: {} });
  });
  const rename = async () => {
    const name = await ask({ title: `Rename ${now!.name}`, field: "Name", value: now!.name, yes: "Rename" });
    if (!name || name === now!.name) return;
    await attempt(async () => { await act("move", { path: now!.path, to: now!.path.replace(/[^/]+$/, `${name}.json`) }); onChange({ ...choice, configuration: name }); });
  };
  const remove = async () => {
    const users: string[] = (await attempt(() => act("read", { path: now!.path })))?.used_by || [];
    if (await ask({ title: `Move “${now!.name}” to the trash?`, text: users.length ? `It is used by ${users.map((u) => u.split("/").pop()).join(", ")}.` : undefined, yes: "Move to the trash", danger: true }))
      await attempt(async () => { await act("delete", { path: now!.path }); onChange({ ...choice, configuration: undefined, values: {} }); });
  };
  const names = Object.keys(parameters);
  useView(() => !inside && changes.length > 0 && `Values tried and not saved, for ${target}: ${changes.map((k) => `${k} = ${fmt(choice.values![k])}`).join(", ")}`);
  const groups = new Map<string, string[]>();
  for (const n of names) {
    const g = n.includes(".") ? n.slice(0, n.lastIndexOf(".")) : "";
    groups.set(g, [...(groups.get(g) || []), n]);
  }
  const usual = names.filter((n) => (parameters[n] as any).always && !changes.includes(n) && !v[n].saved);
  return (
    <div class="settings">
      <div class="row">
        {inside ? (
          <>
            {configs.length > 0 && <Picker placeholder="Take the values of…" items={configs.map((c) => ({ value: c.name, label: c.name, note: c.description }))} onPick={(n) => onChange({ ...choice, values: known(configs.find((c) => c.name === n)!.values) })} />}
            {changes.length > 0 && <Button kind="quiet" onClick={() => onChange({ ...choice, values: {} })}>Back to its defaults</Button>}
          </>
        ) : (
          <>
            <Picker value={choice.configuration || ""} placeholder="Default values" items={[{ value: "", label: "Default values" }, ...configs.map((c) => ({ value: c.name, label: c.name, note: c.description }))]} onPick={(n) => onChange({ ...choice, configuration: n || undefined, values: {} })} />
            {changes.length > 0 ? (
              <>
                {now && <Button onClick={() => update()} title={`Write these values into ${now.name}`}>Update</Button>}
                {onDefault && !now && <Button onClick={() => { onDefault(all()); onChange({ ...choice, values: {} }); }} title="Make these the values of the document">Make default</Button>}
                <Button onClick={() => save()}><Save size={14} />Save as…</Button>
                <Button kind="quiet" onClick={() => onChange({ ...choice, values: {} })}>Undo changes</Button>
              </>
            ) : (
              <Menu label="⋯" title="Configurations" align="left" items={[
                { label: "New configuration…", run: () => save(now ? now.values : {}) },
                ...(now ? [{ label: "Rename…", run: rename }, null, { label: "Move to the trash…", danger: true, run: remove }] : []),
              ]} />
            )}
            {now && versions?.(now.path)}
          </>
        )}
      </div>
      {now && <textarea class="about whole" rows={Math.max(1, Math.ceil(now.description.length / 52))} placeholder="What is this configuration for?" key={now.name + now.description} defaultValue={now.description} onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); e.currentTarget.blur(); } }} onBlur={(e) => e.currentTarget.value !== now.description && update(e.currentTarget.value, now.values)} />}
      {lost.length > 0 && <p class="quiet">{lost.join(", ")} no longer exist{lost.length > 1 ? "" : "s"} in this document and {lost.length > 1 ? "are" : "is"} left out.</p>}
      {[...groups].map(([g, ns]) => {
        const from = sections?.[g] || [];
        return (
          <section key={g} class={g ? "module" : ""}>
            {g && (
              <header>
                <h5>{g.replace(/\./g, " › ").replace(/_/g, " ")}</h5>
                {from.length > 0 && <Picker class="small" placeholder="Take the values of…" items={from.map((c) => ({ value: c.name, label: c.name, note: c.description }))} onPick={(n) => {
                  const values = { ...(choice.values || {}) };
                  for (const [k, x] of Object.entries(from.find((c) => c.name === n)!.values)) if (`${g}.${k}` in parameters) values[`${g}.${k}`] = x;
                  for (const k of Object.keys(values)) if (values[k] === v[k]?.base) delete values[k];
                  onChange({ ...choice, values });
                }} />}
              </header>
            )}
            {ns.filter((n) => !usual.includes(n)).map((n) => <Row key={n} n={n} target={target} p={parameters[n]} x={v[n]} changed={choice.values != null && n in choice.values} set={(q) => set(n, q)} />)}
          </section>
        );
      })}
      {usual.length > 0 && <details><summary>Wheels and friction</summary>{usual.map((n) => <Row key={n} n={n} target={target} p={parameters[n]} x={v[n]} changed={false} set={(q) => set(n, q)} />)}</details>}
      {!names.length && <p class="quiet">No parameter to set.</p>}
      {!inside && changes.length > 0 && <p class="quiet">{changes.length} value{changes.length > 1 ? "s differ" : " differs"} from {now?.name || "the document"}, used for trials here and not saved.</p>}
    </div>
  );
}

function Row({ n, target, p, x, changed, set }: { n: string; target: string; p: Params[string]; x: { value: number | null; base: number | null; saved: boolean }; changed: boolean; set: (v: number) => void }) {
  const range = p.low != null && p.high != null && p.high > p.low;
  return (
    <div class={`param ${range ? "" : "free"} ${changed ? "changed" : x.saved ? "saved" : ""}`} {...refer(n.replace(/_/g, " "), `the parameter ${n} = ${fmt(x.value)}${p.unit ? " " + p.unit : ""} of ${target}${p.about ? ` (${p.about})` : ""}${changed ? `, changed here from ${fmt(x.base)} and not saved` : ""}`)}>
      <label title={n} for={`p-${target}-${n}`}><b>{n.split(".").pop()!.replace(/_/g, " ")}</b>{p.about && <small>{p.about}</small>}</label>
      {range ? <Slider value={x.value ?? p.low!} low={p.low!} high={p.high!} onChange={set} /> : null}
      <Num id={`p-${target}-${n}`} value={x.value} low={p.low} high={p.high} onChange={set} />
      <i>{p.unit || ""}</i>
      {changed ? <Changed was={x.base} onReset={() => set(x.base!)} /> : <span class="tiny" />}
    </div>
  );
}

export const describeChoice = (c: Choice) => [c.configuration, ...Object.entries(c.values || {}).map(([k, v]) => `${k} = ${fmt(v)}`)].filter(Boolean).join(", ");
