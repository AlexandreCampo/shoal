import { useEffect, useRef, useState } from "preact/hooks";
import { ChevronRight } from "lucide-preact";

export type Palette = { sensors: Record<string, string>; families: Record<string, string>; bundles: { name: string; members: string[]; about: string }[]; wire_types: Record<string, { about?: string; colour: string; accepts?: string[] }> };
type Named = { name: string; type: string; about?: string };
/** One line of a list of ports: a port, or several that go together. */
export type Row<T extends Named> = { key: string; label: string; type: string; about?: string; port?: T; members?: T[] };

/** Ports that go together: NAMEx and NAMEy of one type, or NAME0, NAME1, NAME2... Others stay alone. The order is kept. */
export function bundle<T extends Named>(ports: T[], names: Palette["bundles"] = []): Row<T>[] {
  const out: Row<T>[] = [], done = new Set<string>(), by = new Map(ports.map((p) => [p.name, p]));
  for (const p of ports) {
    if (done.has(p.name)) continue;
    let members: T[] = [];
    const stem = p.name.slice(0, -1);
    if (/[xy]$/.test(p.name)) {
      const x = by.get(stem + "x"), y = by.get(stem + "y");
      if (x && y && x.type === y.type) members = [x, y];
    } else if (/\d$/.test(p.name)) {
      const root = p.name.replace(/\d+$/, "");
      const all = ports.filter((q) => q.type === p.type && q.name.startsWith(root) && /^\d+$/.test(q.name.slice(root.length)));
      if (all.length > 2) members = [...all].sort((a, b) => Number(a.name.slice(root.length)) - Number(b.name.slice(root.length)));
    }
    if (!members.length) { out.push({ key: p.name, label: p.name.replace(/_/g, " "), type: p.type, about: p.about, port: p }); done.add(p.name); continue; }
    members.forEach((m) => done.add(m.name));
    const n = members.map((m) => m.name), known = names.find((b) => b.members.length === n.length && b.members.every((m, i) => m === n[i]));
    const root = n[0].replace(/\d+$/, "");
    out.push({ key: n.join("+"), label: known?.name || (/\d$/.test(n[0]) ? `${root.replace(/_$/, "").replace(/_/g, " ")} ${n[0].slice(root.length)}–${n[n.length - 1].slice(root.length)}` : n.join(", ").replace(/_/g, " ")), type: p.type, about: known?.about || members[0].about, members });
  }
  return out;
}

/** Choose senses by kind. What goes together is added at once; unfold it to take one of them. */
export function SensePicker({ palette, without, fits, onPick }: { palette: Palette; without: string[]; fits?: (type: string, together: number) => boolean; onPick: (names: string[]) => void }) {
  const [q, setQ] = useState("");
  const [open, setOpen] = useState<string[]>([]);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => input.current?.focus({ preventScroll: true }), []);
  const free = Object.entries(palette.sensors).filter(([n]) => !without.includes(n)).map(([name, a]) => ({ name, type: a.split(":")[0], about: a.replace(/^\w+: /, "") }));
  const words = q.toLowerCase().split(/\s+/).filter(Boolean), hit = (s: string) => words.every((w) => s.toLowerCase().includes(w));
  const families = [...new Set(Object.values(palette.families))];
  let shown = 0;
  const one = (s: { name: string; type: string; about?: string }, inner = false) => {
    if (fits && !fits(s.type, 1)) return null;
    shown++;
    return <button type="button" key={s.name} class={inner ? "inner" : ""} onClick={() => onPick([s.name])}><b>{s.name.replace(/_/g, " ")}</b><small>{s.about}</small></button>;
  };
  return (
    <div class="picklist senses">
      <input ref={input} class="search" placeholder="Type to search" value={q} onInput={(e) => setQ(e.currentTarget.value)} />
      <div class="options">
        {families.map((f) => {
          const mine = free.filter((s) => palette.families[s.name] === f);
          const rows = bundle(mine, palette.bundles).map((r) => {
            if (r.port) return hit(`${f} ${r.key} ${r.about}`) ? one(r.port) : null;
            const all = hit(`${f} ${r.label} ${r.key} ${r.about}`), inside = r.members!.filter((m) => hit(`${f} ${m.name} ${m.about}`));
            if (!all && !inside.length) return null;
            const unfolded = open.includes(r.key) || (words.length > 0 && !all), together = !fits || fits(r.type, r.members!.length);
            if (together) shown++;
            return (
              <div key={r.key}>
                <div class="together">
                  <button type="button" class="icon tiny" title={unfolded ? "Fold" : "Show each"} aria-label={`${unfolded ? "Fold" : "Unfold"} ${r.label}`} aria-expanded={unfolded} onClick={() => setOpen(unfolded ? open.filter((k) => k !== r.key) : [...open, r.key])}><ChevronRight size={13} class={unfolded ? "down" : ""} /></button>
                  <button type="button" disabled={!together} onClick={() => onPick(r.members!.map((m) => m.name))}><b>{r.label}</b><small>{r.about}</small></button>
                </div>
                {(unfolded || !together) && (words.length && !all ? inside : r.members!).map((m) => one(m, true))}
              </div>
            );
          }).filter(Boolean);
          return rows.length ? <div key={f}><div class="group">{f}</div>{rows}</div> : null;
        })}
        {!shown && <p class="quiet">Nothing fits.</p>}
      </div>
    </div>
  );
}
