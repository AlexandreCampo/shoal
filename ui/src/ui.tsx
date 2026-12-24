import type { ComponentChildren, JSX } from "preact";
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { ChevronDown, RotateCcw, X } from "lucide-preact";
import { fmt } from "./api";

export function Button({ children, kind = "", busy, ...p }: { children?: ComponentChildren; kind?: string; busy?: boolean } & JSX.HTMLAttributes<HTMLButtonElement> & { disabled?: boolean; title?: string }) {
  return (
    <button type="button" {...(p as any)} class={`btn ${kind} ${busy ? "busy" : ""}`} disabled={p.disabled || busy}>
      {children}
    </button>
  );
}

/** Something that opens under its button and closes when one clicks elsewhere or presses Escape. */
export function Pop({ button, children, align = "left", wide, onOpen }: { button: (open: boolean, toggle: () => void) => ComponentChildren; children: (close: () => void) => ComponentChildren; align?: "left" | "right"; wide?: number; onOpen?: () => void }) {
  const [open, set] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const card = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    onOpen?.();
    const out = (e: Event) => !box.current?.contains(e.target as Node) && set(false);
    const esc = (e: KeyboardEvent) => e.key === "Escape" && set(false);
    document.addEventListener("pointerdown", out);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("pointerdown", out);
      document.removeEventListener("keydown", esc);
    };
  }, [open]);
  useLayoutEffect(() => {
    // never off the edge of the window
    const c = card.current;
    if (!open || !c) return;
    c.style.translate = "";
    const canvas = c.closest(".wiring")?.getBoundingClientRect();
    if (canvas) { // on a canvas, which is zoomed and cuts what leaves it: moved so that all of it is seen
      const z = c.getBoundingClientRect().width / c.offsetWidth, top = Math.max(canvas.top, 0) + 8, bottom = Math.min(canvas.bottom, innerHeight) - 8;
      c.style.maxHeight = `${Math.max(160, bottom - top) / z}px`;
      const r = c.getBoundingClientRect(), into = (a: number, b: number, low: number, high: number) => (a < low ? low - a : b > high ? Math.max(high - b, low - a) : 0);
      c.style.translate = `${into(r.left, r.right, canvas.left + 8, canvas.right - 8) / z}px ${into(r.top, r.bottom, top, bottom) / z}px`;
      return;
    }
    const r = c.getBoundingClientRect();
    const dx = r.right > innerWidth - 8 ? innerWidth - 8 - r.right : r.left < 8 ? 8 - r.left : 0;
    c.style.translate = `${dx}px 0`;
    c.style.maxHeight = `${Math.max(180, innerHeight - r.top - 12)}px`;
  });
  return (
    <div class="pop" ref={box}>
      {button(open, () => set(!open))}
      {open && (
        <div class={`pop-card ${align}`} ref={card} style={wide ? { width: wide } : undefined}>
          {children(() => set(false))}
        </div>
      )}
    </div>
  );
}

export function Menu({ label, items, title, align = "right" }: { label: ComponentChildren; title?: string; align?: "left" | "right"; items: ({ label: string; run: () => void; danger?: boolean; disabled?: boolean } | null)[] }) {
  return (
    <Pop align={align} button={(o, t) => <button type="button" class={`icon ${o ? "on" : ""}`} title={title} aria-label={title} onClick={t}>{label}</button>}>
      {(close) => (
        <div class="menu">
          {items.map((i, k) => i ? <button type="button" key={k} class={i.danger ? "danger" : ""} disabled={i.disabled} onClick={() => { close(); i.run(); }}>{i.label}</button> : <hr key={k} />)}
        </div>
      )}
    </Pop>
  );
}

/** Choose one of many by typing a few letters. */
export function Picker({ value, items, onPick, placeholder = "Choose…", empty, class: cls = "", extra }: { value?: string; items: { value: string; label: string; note?: string; group?: string }[]; onPick: (v: string) => void; placeholder?: string; empty?: string; class?: string; extra?: (close: () => void) => ComponentChildren }) {
  const now = items.find((i) => i.value === value);
  return (
    <Pop wide={330} button={(o, t) => (
      <button type="button" class={`picker ${cls} ${o ? "on" : ""} ${now ? "" : "none"}`} onClick={t} title={now?.note || value}>
        <span>{now ? now.label : value ? value : placeholder}</span>
        <ChevronDown size={14} />
      </button>
    )}>
      {(close) => <PickList items={items} onPick={(v) => { close(); onPick(v); }} empty={empty}>{extra?.(close)}</PickList>}
    </Pop>
  );
}
export function PickList({ items, onPick, empty = "Nothing here yet.", children }: { items: { value: string; label: string; note?: string; group?: string }[]; onPick: (v: string) => void; empty?: string; children?: ComponentChildren }) {
  const [q, setQ] = useState("");
  const [at, setAt] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => input.current?.focus({ preventScroll: true }), []);
  const words = q.toLowerCase().split(/\s+/).filter(Boolean);
  const found = items.filter((i) => words.every((w) => `${i.label} ${i.group || ""} ${i.note || ""}`.toLowerCase().includes(w)));
  let group = "";
  return (
    <div class="picklist">
      {items.length > 6 && (
        <input ref={input} class="search" placeholder="Type to search" value={q} onInput={(e) => { setQ(e.currentTarget.value); setAt(0); }}
          onKeyDown={(e) => {
            if (e.key === "ArrowDown") setAt(Math.min(found.length - 1, at + 1)), e.preventDefault();
            if (e.key === "ArrowUp") setAt(Math.max(0, at - 1)), e.preventDefault();
            if (e.key === "Enter" && found[at]) onPick(found[at].value);
          }} />
      )}
      <div class="options">
        {found.map((i, k) => {
          const head = i.group && i.group !== group ? (group = i.group) : null;
          return (
            <>
              {head && <div class="group">{head}</div>}
              <button type="button" key={i.value} class={k === at && q ? "at" : ""} onClick={() => onPick(i.value)}>
                <b>{i.label}</b>
                {i.note && <small>{i.note}</small>}
              </button>
            </>
          );
        })}
        {!found.length && <p class="quiet">{items.length ? "Nothing matches." : empty}</p>}
      </div>
      {children}
    </div>
  );
}

/** A number one can type, or change by dragging its name sideways. */
/** A number. The up and down keys change it by `by`, or else by a step made for its range or its size, ten times more with
 *  Shift. That step does not shrink on the way down, so that 0 is crossed; with `positive` it does, and 0 is never met. */
export function Num({ value, onChange, low, high, whole, by, positive, placeholder, title, id, label }: { value: number | null | undefined; onChange: (v: number) => void; low?: number; high?: number; whole?: boolean; by?: number; positive?: boolean; placeholder?: string; title?: string; id?: string; label?: string }) {
  const [text, setText] = useState<string | null>(null);
  const first = useRef(0), size = (v: number) => Math.pow(10, Math.floor(Math.log10(Math.abs(v) || 1)) - 1);
  const done = () => {
    if (text === null) return;
    const v = Number(text.replace(",", "."));
    if (text.trim() && isFinite(v)) onChange(whole ? Math.round(v) : v);
    setText(null);
  };
  const step = (e: KeyboardEvent, d: number) => {
    const v = text !== null ? Number(text.replace(",", ".")) : value ?? 0;
    if (!isFinite(v)) return;
    const s = whole ? 1 : by ?? (low != null && high != null ? (high - low) / 100 : positive ? size(v) : Math.max(first.current, v ? size(v) : 0));
    e.preventDefault();
    setText(null);
    onChange(+(v + d * s * (e.shiftKey ? 10 : 1)).toPrecision(6));
  };
  return (
    <input id={id} aria-label={label} class="num" inputMode="decimal" title={title} placeholder={placeholder} value={text ?? (value == null ? "" : String(+Number(value).toPrecision(5)))} onInput={(e) => setText(e.currentTarget.value)} onBlur={done}
      onFocus={(e) => { first.current = size(value ?? 0); e.currentTarget.select(); }} onKeyDown={(e) => { if (e.key === "Enter") done(); if (e.key === "ArrowUp") step(e, 1); if (e.key === "ArrowDown") step(e, -1); if (e.key === "Escape") setText(null); }} />
  );
}

export function Slider({ value, low, high, onChange }: { value: number; low: number; high: number; onChange: (v: number) => void }) {
  const part = Math.min(1, Math.max(0, (value - low) / (high - low || 1)));
  return (
    <input type="range" class="slider" aria-label="value" min={0} max={400} value={Math.round(part * 400)} style={{ "--part": `${part * 100}%` } as any}
      onInput={(e) => onChange(+(low + (Number(e.currentTarget.value) / 400) * (high - low)).toPrecision(3))} />
  );
}

/** Text one edits in place. */
export function Line({ value, onSave, placeholder, class: cls = "", many }: { value: string; onSave: (v: string) => void; placeholder: string; class?: string; many?: boolean }) {
  const [text, set] = useState(value);
  const ref = useRef<HTMLTextAreaElement>(null);
  const editing = useRef(false);
  useEffect(() => { if (!editing.current) set(value); }, [value]);
  useLayoutEffect(() => {
    const t = ref.current;
    if (t) { t.style.height = "0"; t.style.height = t.scrollHeight + "px"; }
  });
  return (
    <textarea ref={ref} rows={1} class={`line ${cls}`} placeholder={placeholder} value={text} onFocus={() => (editing.current = true)} onInput={(e) => set(e.currentTarget.value)}
      onBlur={() => { editing.current = false; if (text !== value) onSave(text.trim()); }}
      onKeyDown={(e) => { if (e.key === "Enter" && !many) { e.preventDefault(); e.currentTarget.blur(); } if (e.key === "Escape") { set(value); editing.current = false; setTimeout(() => ref.current?.blur()); } }} />
  );
}

export function Segments<T extends string>({ value, options, onPick }: { value: T; options: [T, ComponentChildren][]; onPick: (v: T) => void }) {
  return (
    <div class="segments" role="tablist">
      {options.map(([v, l]) => <button type="button" role="tab" aria-selected={v === value} key={v} class={v === value ? "on" : ""} onClick={() => onPick(v)}>{l}</button>)}
    </div>
  );
}

export function Changed({ onReset, was }: { onReset: () => void; was: number | null | undefined }) {
  return <button type="button" class="icon tiny" title={`Back to ${fmt(was)}`} aria-label={`Back to ${fmt(was)}`} onClick={onReset}><RotateCcw size={12} /></button>;
}

// ------------------------------------------------------------------ messages and questions

type Note = { id: number; text: string; bad?: boolean; undo?: () => void };
let notes: Note[] = [], tell = () => {};
export function say(text: string, more: { bad?: boolean; undo?: () => void } = {}) {
  const id = Math.random();
  // one can only undo the last thing done
  notes = [...notes.filter((n) => n.text !== text && !(more.undo && n.undo)), { id, text, ...more }].slice(-3);
  tell();
  setTimeout(() => { notes = notes.filter((n) => n.id !== id); tell(); }, more.bad ? 9000 : 5000);
}
/** Do something and say what went wrong, if anything did. */
export const attempt = async <T,>(f: () => Promise<T>): Promise<T | undefined> => {
  try {
    return await f();
  } catch (e: any) {
    say(e.message || String(e), { bad: true });
  }
};

type Question = { title: string; text?: ComponentChildren; field?: string; value?: string; yes: string; danger?: boolean; done: (v: string | null) => void };
let question: Question | null = null;
export const ask = (q: Omit<Question, "done">) => new Promise<string | null>((done) => { question = { ...q, done }; tell(); });

export function Messages() {
  const [, set] = useState(0);
  const [v, setV] = useState("");
  const input = useRef<HTMLInputElement>(null);
  tell = () => set((x) => x + 1);
  // before it is seen, so that nothing typed at once is lost
  useLayoutEffect(() => { if (question) { setV(question.value || ""); input.current?.focus(); setTimeout(() => input.current?.value && input.current.value === question?.value && input.current.select()); } }, [question]);
  const end = (r: string | null) => { const q = question; question = null; tell(); q?.done(r); };
  return (
    <>
      <div class="notes" aria-live="polite">
        {notes.map((n) => (
          <div key={n.id} class={`note ${n.bad ? "bad" : ""}`}>
            <span>{n.text}</span>
            {n.undo && <button type="button" onClick={() => { n.undo!(); notes = notes.filter((x) => x !== n); tell(); }}>Undo</button>}
            <button type="button" class="icon tiny" aria-label="Close" onClick={() => { notes = notes.filter((x) => x !== n); tell(); }}><X size={13} /></button>
          </div>
        ))}
      </div>
      {question && (
        <div class="veil" onPointerDown={(e) => e.target === e.currentTarget && end(null)} onKeyDown={(e) => e.key === "Escape" && end(null)}>
          <form class="ask" onSubmit={(e) => { e.preventDefault(); end(question!.field ? v.trim() || null : "yes"); }}>
            <h3>{question.title}</h3>
            {question.text && <p>{question.text}</p>}
            {question.field && <label>{question.field}<input ref={input} value={v} onInput={(e) => setV(e.currentTarget.value)} /></label>}
            <div class="row end">
              <Button onClick={() => end(null)}>Cancel</Button>
              <button class={`btn ${question.danger ? "danger" : "main"}`} autoFocus={!question.field}>{question.yes}</button>
            </div>
          </form>
        </div>
      )}
    </>
  );
}

/** A value that follows another one once it has rested. */
export function useDelayed<T>(value: T, ms: number) {
  const [v, set] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => set(value), ms);
    return () => clearTimeout(t);
  }, [value]);
  return v;
}
