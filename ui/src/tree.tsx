import { useEffect, useState } from "preact/hooks";
import { ChevronRight, FolderPlus, Plus } from "lucide-preact";
import { Icon } from "./icons";
import { act, type DocEntry, folderOf, go, nameOf, type Overview, useKept } from "./api";
import { refer } from "./point";
import { ask, attempt, Menu, Pop, say } from "./ui";

const SECTIONS: [string, string][] = [["controllers", "Controllers"], ["tasks", "Tasks"], ["experiments", "Experiments"], ["models", "Models"]];

const PROGRAM = `"""Say in one line what the robots do."""

near = parameter(0.6, "Proximity reading above which the robot turns away", low=0.1, high=1)


@state
def go():
    speed = 1
    turn = 0
    if max(prox[7], prox[0], prox[1]) > near:
        return avoid


@state
def avoid():
    speed = 0
    turn = 1
    if max(prox[7], prox[0], prox[1]) < near:
        return go
`;
const TASK = {
  description: "", parameters: { robots: { value: 20, about: "Number of robots", low: 1, high: 200 }, duration: { value: 300, about: "Length of a trial", unit: "s" }, size: { value: 1.5, about: "Radius of the arena", unit: "m", low: 0.5, high: 5 } },
  scenario: { duration: "=duration", arena: { circle: [0, 0, "=size"] }, robots: { n: "=robots" }, senses: ["proximity"], areas: [], measures: [{ name: "visited", label: "Arena visited (share)", cell: 0.1, window: 1 }] },
};
export const EVOLUTION = { kind: "evolution", description: "", task: {}, fitness: "", controller: {}, evolve: {}, start: "current", population: 60, generations: 50, trials: 5, runs: 4, test_trials: 30, seed: 1, notes: "" };
const NEW: Record<string, { label: string; note: string; end: string; text: string }[]> = {
  controllers: [
    { label: "Program", note: "States written in Python", end: ".py", text: PROGRAM },
    { label: "Assembly", note: "Controllers wired together", end: ".assembly.json", text: JSON.stringify({ description: "", outputs: [{ name: "speed", type: "motor" }, { name: "turn", type: "motor" }], modules: [], wires: [] }) },
    { label: "Neural network", note: "Taught by another controller, or set by hand", end: ".network.json", text: JSON.stringify({ description: "", inputs: ["prox0", "prox1", "prox2", "prox6", "prox7"].map((s) => ({ name: s, type: "level", reads: { source: s } })), layers: [{ neurons: 8, activation: "tanh" }], outputs: [{ name: "speed", type: "motor" }, { name: "turn", type: "motor" }] }) },
  ],
  tasks: [{ label: "Task", note: "An arena and what is measured", end: ".json", text: JSON.stringify(TASK) }],
  experiments: [{ label: "Experiment", note: "Compare controllers: one trial or a batch", end: "", text: JSON.stringify({ description: "", task: {}, controllers: [], vary: [], trials: 30, first_seed: 1, noise: "standard", wanted: "", plots: [], notes: "" }) }, { label: "Evolution", note: "Improve a controller by lexicase selection", end: "", text: JSON.stringify(EVOLUTION) }],
  models: [{ label: "Model", note: "Equations in LaTeX", end: "", text: "\\section{Name of the model}\nSay what it describes, and what it leaves out.\n\\[ y = a x \\]\n" }],
};

export async function create(section: string, k: number, folder = section, text?: string, suggest = "") {
  const n = NEW[section][k];
  const name = await ask({ title: `New ${n.label.toLowerCase()}`, text: folder === section ? undefined : `In ${folder}`, field: "Name", value: suggest, yes: "Create" });
  if (!name) return;
  await attempt(async () => { const path = `${folder}/${name}${n.end}`; await act("write", { path, text: text ?? n.text, new: true, ...(section === "models" ? { settings: "{}" } : {}) }); go(path); });
}

/** The folders of the workspace, as they are on the disk. */
export function Tree({ all, at }: { all: Overview; at: string }) {
  const [closed, setClosed] = useKept<string[]>("closed", []);
  const [q, setQ] = useState("");
  const [over, setOver] = useState("");
  const words = q.toLowerCase().split(/\s+/).filter(Boolean);
  const [shown, setShown] = useKept<string[]>("configurations shown", []);
  const inConfig = (d: DocEntry) => (d.configurations || []).some((c) => words.every((w) => `${d.path} ${c.title}`.toLowerCase().includes(w)));
  const docs = all.documents.filter((d) => words.every((w) => `${d.path} ${d.description}`.toLowerCase().includes(w)) || inConfig(d));
  useEffect(() => {
    // the open document is always visible
    const parents = at.split("/").slice(0, -1).map((_, i, a) => a.slice(0, i + 1).join("/"));
    if (closed.some((c) => parents.includes(c))) setClosed(closed.filter((c) => !parents.includes(c)));
  }, [at]);
  const toggle = (f: string) => setClosed(closed.includes(f) ? closed.filter((c) => c !== f) : [...closed, f]);
  const move = (from: string, to: string) => attempt(async () => {
    const r = await act("move", { path: from, to });
    if (at === from || at.startsWith(from + "/")) go(to + at.slice(from.length));
    say(`Moved to ${folderOf(to)}.${r.updated.length ? ` ${r.updated.length} document${r.updated.length > 1 ? "s" : ""} that use it now point to its new place.` : ""}`);
  });
  const rename = async (p: string, folder = false) => {
    const end = folder ? "" : p.match(/((\.network|\.assembly)?\.(json|py))?$/)![0], old = folder ? p.split("/").pop()! : nameOf(p);
    const n = await ask({ title: `Rename ${old}`, field: "Name", value: old, yes: "Rename" });
    if (n && n !== old) move(p, `${folderOf(p)}/${n}${end}`);
  };
  const remove = async (p: string, label: string) => {
    const users = (await attempt(() => act("read", { path: p })))?.used_by || [];
    if (await ask({ title: `Move “${label}” to the trash?`, text: users.length ? `It is used by ${users.map(nameOf).join(", ")}, which will no longer work.` : "It stays in the folder .shoal/trash of the workspace.", yes: "Move to the trash", danger: true })) attempt(async () => { await act("delete", { path: p }); if (at === p) go(""); });
  };
  const newFolder = async (parent: string) => { const n = await ask({ title: "New folder", text: parent.includes("/") ? `In ${parent}` : undefined, field: "Name", yes: "Create" }); if (n) attempt(() => act("make_folder", { path: `${parent}/${n}` })); };
  const target = (f: string) => ({
    onDragOver: (e: DragEvent) => { if (e.dataTransfer?.types.includes("text/shoal")) { e.preventDefault(); e.stopPropagation(); setOver(f); } },
    onDragLeave: () => setOver(""),
    onDrop: (e: DragEvent) => { const p = e.dataTransfer?.getData("text/shoal"); e.preventDefault(); e.stopPropagation(); setOver(""); if (p && folderOf(p) !== f && p !== f && p.split("/")[0] === f.split("/")[0]) move(p, `${f}/${p.split("/").pop()}`); },
  });
  const lift = (p: string) => ({ draggable: true, onDragStart: (e: DragEvent) => { e.stopPropagation(); e.dataTransfer!.setData("text/shoal", p); e.dataTransfer!.effectAllowed = "copyMove"; } });

  const open = (d: DocEntry) => at === d.path || shown.includes(d.path) || (d.configurations || []).some((c) => c.path === at) || (words.length > 0 && inConfig(d));
  const level = (folder: string, depth: number) => {
    const folders = all.folders.filter((f) => folderOf(f) === folder), here = docs.filter((d) => folderOf(d.path) === folder);
    return (
      <ul>
        {folders.filter((f) => !words.length || docs.some((d) => d.path.startsWith(f + "/"))).map((f) => {
          const shut = closed.includes(f) && !words.length;
          return (
            <li key={f}>
              <div {...refer(f.split("/").pop()!, `the folder ${f}`)} class={`item folder ${over === f ? "over" : ""}`} style={{ paddingLeft: 10 + depth * 13 }} {...target(f)} {...lift(f)}>
                <button type="button" class="open" onClick={() => toggle(f)} aria-expanded={!shut}><ChevronRight size={13} class={shut ? "" : "down"} /><span>{f.split("/").pop()}</span></button>
                <Menu label="⋯" title="Actions" items={[...(NEW[folder.split("/")[0]] || []).map((n, k) => ({ label: `New ${n.label.toLowerCase()} here…`, run: () => create(folder.split("/")[0], k, f) })), { label: "New folder here…", run: () => newFolder(f) }, null, { label: "Rename…", run: () => rename(f, true) }, { label: "Move to the trash…", danger: true, run: () => remove(f, f.split("/").pop()!) }]} />
              </div>
              {!shut && level(f, depth + 1)}
            </li>
          );
        })}
        {here.map((d) => (
          <li key={d.path}>
            <div {...refer(d.title, `the document ${d.path}`)} class={`item doc ${at === d.path ? "at" : ""}`} style={{ paddingLeft: 12 + depth * 13 }} {...lift(d.path)}>
              {d.configurations?.length ? <button type="button" class="fold" style={{ left: depth * 13 }} title={`${d.configurations.length} configuration${d.configurations.length > 1 ? "s" : ""}`} aria-label={`Configurations of ${d.title}`} aria-expanded={open(d)} onClick={() => setShown(shown.includes(d.path) ? shown.filter((x) => x !== d.path) : [...shown, d.path])}><ChevronRight size={12} class={open(d) ? "down" : ""} /></button> : null}
              <a href={"#/" + d.path.split("/").map(encodeURIComponent).join("/")} title={d.description || d.path} draggable={false} onDblClick={() => rename(d.path)}><Icon kind={d.kind} /><span>{d.title}</span>{d.changed && <i class="dot" title="Changed since the last commit" />}</a>
              <Menu label="⋯" title="Actions" items={[
                { label: "Rename…", run: () => rename(d.path) },
                { label: "Duplicate", run: () => attempt(async () => { const end = d.path.slice(folderOf(d.path).length + 1 + d.title.length); let k = 2; while (all.documents.some((x) => x.path === `${folderOf(d.path)}/${d.title} ${k}${end}`)) k++; const to = `${folderOf(d.path)}/${d.title} ${k}${end}`; await act("copy", { path: d.path, to }); go(to); }) }, null,
                { label: "Move to the trash…", danger: true, run: () => remove(d.path, d.title) },
              ]} />
            </div>
            {d.configurations && open(d) && (
              <ul class="configs">
                {d.configurations.map((c) => (
                  <li key={c.path}><div {...refer(c.title, `the configuration “${c.title}” of ${d.path}`)} class={`item doc config ${at === c.path ? "at" : ""}`} style={{ paddingLeft: 34 + depth * 13 }}><a href={"#/" + c.path.split("/").map(encodeURIComponent).join("/")} title={c.description}><Icon kind="configuration" size={12} /><span>{c.title}</span>{c.changed && <i class="dot" title="Changed since the last commit" />}</a></div></li>
                ))}
              </ul>
            )}
          </li>
        ))}
        {!folders.length && !here.length && !words.length && <li class="none" style={{ paddingLeft: 26 + depth * 13 }}>empty</li>}
      </ul>
    );
  };
  return (
    <nav class="tree" aria-label="Documents">
      <input class="search" placeholder="Find a document" value={q} onInput={(e) => setQ(e.currentTarget.value)} />
      <div class="tree-body">
        {SECTIONS.map(([s, label]) => {
          const n = docs.filter((d: DocEntry) => d.path.startsWith(s + "/")).length;
          if (words.length && !n) return null;
          return (
            <section key={s} class={over === s ? "over" : ""} {...target(s)}>
              <header>
                <button type="button" class="open" onClick={() => toggle(s)} aria-expanded={!closed.includes(s)}><ChevronRight size={12} class={closed.includes(s) ? "" : "down"} /><h2>{label}</h2></button>
                <button type="button" class="icon tiny" title="New folder" aria-label={`New folder in ${label}`} onClick={() => newFolder(s)}><FolderPlus size={14} /></button>
                {NEW[s] && (NEW[s].length > 1 ? (
                  <Pop align="right" wide={260} button={(_, t) => <button type="button" class="icon tiny" title={`New in ${label}`} aria-label={`New in ${label}`} onClick={t}><Plus size={15} /></button>}>
                    {(close) => <div class="picklist"><div class="options">{NEW[s].map((x, k) => <button type="button" key={k} onClick={() => { close(); create(s, k); }}><b>{x.label}</b><small>{x.note}</small></button>)}</div></div>}
                  </Pop>
                ) : <button type="button" class="icon tiny" title={`New ${NEW[s][0].label.toLowerCase()}`} aria-label={`New ${NEW[s][0].label.toLowerCase()}`} onClick={() => create(s, 0)}><Plus size={15} /></button>)}
              </header>
              {(!closed.includes(s) || words.length > 0) && level(s, 0)}
            </section>
          );
        })}
        {words.length > 0 && !docs.length && <p class="quiet">Nothing matches “{q}”.</p>}
      </div>
    </nav>
  );
}
