import { useState } from "preact/hooks";
import { FlaskConical, Plus, X } from "lucide-preact";
import { act, type Choice, type Config, fmt, nameOf } from "./api";
import { Icon } from "./icons";
import { refer } from "./point";
import { ask, attempt, Button, Line, Menu, Num } from "./ui";

export type Case = { measure: string; aim?: "max" | "min"; enough?: number };
export type Fitness = { description?: string; cases: Case[]; conditions?: string[] };
export const caseWords = (c: Case) => `${c.measure}: ${c.enough == null ? (c.aim === "min" ? "as little as possible" : "as much as possible") : `${c.aim === "min" ? "at most" : "at least"} ${fmt(c.enough)}`}`;

/** The fitness functions of a task: lists of cases that lexicase selection takes one by one, never added up. */
export function FitnessCard({ task, value, measures, configs, controller, onChange }: { task: string; value: Record<string, Fitness>; measures: string[]; configs: Config[]; controller: Choice | null; onChange: (f: Record<string, Fitness>) => void }) {
  const [tested, setTested] = useState<Record<string, any>>({});
  const [busy, setBusy] = useState("");
  const names = Object.keys(value);
  const set = (n: string, f: Fitness) => { onChange({ ...value, [n]: f }); setTested((t) => ({ ...t, [n]: null })); };
  const add = async () => {
    const n = await ask({ title: "New fitness function", field: "Name", yes: "Create", text: "Say what success is, for instance “choose one source”." });
    if (n && value[n]) return;
    if (n) onChange({ ...value, [n]: { cases: [{ measure: measures[0], aim: "max" }] } });
  };
  const test = (n: string) => attempt(async () => { setBusy(n); try { const r = await act("score", { controller, task: { path: task }, fitness: n, trials: 30 }); setTested((t) => ({ ...t, [n]: r })); } finally { setBusy(""); } });
  return (
    <div class="card fitness">
      <div class="row between"><h4><Icon kind="fitness" size={16} />Fitness functions</h4><Button kind="small" disabled={!measures.length} onClick={add}><Plus size={13} />Fitness function</Button></div>
      {!names.length && <p class="quiet">None yet. One is needed to evolve a controller on this task; it also gives experiments a measure of success.</p>}
      {names.map((n) => {
        const f = value[n], r = tested[n];
        return (
          <section key={n} {...refer(`fitness ${n}`, `the fitness function “${n}” of ${task}: ${JSON.stringify(f)}`)}>
            <header>
              <h5>{n}</h5>
              <Button kind="small quiet" busy={busy === n} disabled={!controller?.path} onClick={() => test(n)} title={controller?.path ? `Try ${nameOf(controller.path)}, chosen on the right, on 30 trials` : "Choose a controller on the right first"}><FlaskConical size={13} />Test {controller?.path ? nameOf(controller.path) : "a controller"}</Button>
              <Menu label="⋯" title={`Actions for ${n}`} items={[
                { label: "Rename…", run: async () => { const to = await ask({ title: `Rename ${n}`, field: "Name", value: n, yes: "Rename" }); if (to && to !== n) attempt(() => act("rename_fitness", { path: task, name: n, to })); } }, null,
                { label: "Remove", danger: true, run: () => { const { [n]: _, ...rest } = value; onChange(rest); } },
              ]} />
            </header>
            <Line many value={f.description || ""} placeholder="What does success mean here?" onSave={(v) => set(n, { ...f, description: v })} />
            {f.cases.map((c, k) => {
              const put = (more: Partial<Case>) => set(n, { ...f, cases: f.cases.map((x, j) => (j === k ? { ...x, ...more } : x)) });
              return (
                <div class="case" key={k}>
                  <select aria-label="Measure" value={c.measure} onChange={(e) => put({ measure: e.currentTarget.value })}>{!measures.includes(c.measure) && <option>{c.measure}</option>}{measures.map((m) => <option key={m}>{m}</option>)}</select>
                  <select aria-label="Aim" value={c.aim || "max"} onChange={(e) => put({ aim: e.currentTarget.value as any })}><option value="max">more is better</option><option value="min">less is better</option></select>
                  <label title="Beyond this level a trial has enough of it, and the case no longer ranks. A trial is a success when every case has enough. Leave it empty for no limit.">enough at<Num value={c.enough} placeholder="no limit" onChange={(v) => put({ enough: v })} />{c.enough != null && <button type="button" class="icon tiny" aria-label="No limit" title="No limit" onClick={() => { const { enough: _, ...x } = c; set(n, { ...f, cases: f.cases.map((y, j) => (j === k ? x : y)) }); }}><X size={12} /></button>}</label>
                  {f.cases.length > 1 && <button type="button" class="icon tiny" aria-label="Remove this case" title="Remove this case" onClick={() => set(n, { ...f, cases: f.cases.filter((_, j) => j !== k) })}><X size={13} /></button>}
                  {r && <p class="tested">{r.conditions.map((q: any) => `${r.conditions.length > 1 ? q.condition + ": " : ""}${fmt(q.cases[k]?.mean)} ± ${fmt(q.cases[k]?.sd)}${q.cases[k]?.enough != null ? `, enough in ${q.cases[k].enough} of ${q.trials}` : ""}`).join("; ")}</p>}
                </div>
              );
            })}
            <div class="row">
              <Button kind="small quiet" onClick={() => set(n, { ...f, cases: [...f.cases, { measure: measures.find((m) => !f.cases.some((c) => c.measure === m)) || measures[0], aim: "max" }] })}><Plus size={13} />Case</Button>
              {configs.length > 0 && <span class="judged" title="A controller is judged on all of these at once. None ticked: on the task as it is chosen.">judged on {["", ...configs.map((c) => c.name)].map((k) => <label key={k} class="check"><input type="checkbox" checked={(f.conditions || []).includes(k)} onChange={(e) => { const c = e.currentTarget.checked ? [...(f.conditions || []), k] : (f.conditions || []).filter((x) => x !== k); const { conditions: _, ...rest } = f; set(n, c.length ? { ...rest, conditions: c } : rest); }} />{k || "default values"}</label>)}</span>}
            </div>
            {r && f.cases.some((c) => c.enough != null) && <p class="tested"><b>{nameOf(r.controller)}: success in {r.conditions.map((q: any) => `${q.successes} of ${q.trials} trials${r.conditions.length > 1 ? ` (${q.condition})` : ""}`).join(", ")}.</b></p>}
          </section>
        );
      })}
    </div>
  );
}
