import { useEffect, useRef, useState } from "preact/hooks";
import { fmt } from "./api";
import { type Box, camera } from "./picture";

// ------------------------------------------------------------------ what is on the screen, in words

const parts = new Map<object, () => string | null | undefined | false>();
/** Tell the assistant what this part of the page shows. The words are made when a message is sent. */
export function useView(words: () => string | null | undefined | false) {
  const latest = useRef(words);
  latest.current = words;
  useEffect(() => {
    const k = {};
    parts.set(k, () => latest.current());
    return () => void parts.delete(k);
  }, []);
}
export const view = () => [...parts.values()].map((f) => f()).filter(Boolean).join("\n");

// ------------------------------------------------------------------ pointing at something

/** Something the user points at: a short name, what it is exactly, and pictures of it. */
export type Ref = { label: string; text: string; path?: string; pictures?: string[]; wait?: Promise<void> };
/** What an element answers when one points at it. `box`: the part of it that is meant. `see`: its picture matters. */
export type Answer = { label: string; text: string; box?: Box; see?: boolean } | null;
type Pointable = Element & { point?: (b: Box, click: boolean) => Answer };

/** Say what an element is, for the assistant. */
export const refer = (label: string, text: string, see = false) => ({ "data-ref": label, "data-say": text, ...(see ? { "data-see": "" } : {}) });
/** For an element that answers by itself, because what is meant depends on where one points. */
export function usePoint<T extends Element>(answer: (b: Box, click: boolean) => Answer) {
  const at = useRef<T>(null);
  useEffect(() => { if (at.current) { (at.current as Pointable).point = answer; at.current.setAttribute("data-point", ""); } });
  return at;
}

const boxOf = (e: Element): Box => { const r = e.getBoundingClientRect(); return { x0: r.left, y0: r.top, x1: r.right, y1: r.bottom }; };
const common = (a: Box, b: Box): Box => ({ x0: Math.max(a.x0, b.x0), y0: Math.max(a.y0, b.y0), x1: Math.min(a.x1, b.x1), y1: Math.min(a.y1, b.y1) });
const size = (b: Box) => Math.max(0, b.x1 - b.x0) * Math.max(0, b.y1 - b.y0);
const short = (s: string, n: number) => { const t = s.replace(/\s+/g, " ").trim(); return t.length > n ? t.slice(0, n - 1) + "…" : t; };
const screen = (): Box => ({ x0: 0, y0: 0, x1: innerWidth, y1: innerHeight });
/** The part of an element that is seen: what scrolls out of its frame is not. */
function seen(e: Element): Box {
  let b = common(boxOf(e), screen());
  for (let p = e.parentElement; p; p = p.parentElement) if (p.matches("main, .tree-body, .talk, .wiring, .editor, .numbers")) b = common(b, boxOf(p));
  return b;
}
/** The title above an element. */
function heading(e: Element) {
  for (let p: Element | null = e; p; p = p.parentElement) {
    const h = p.matches("section, figure, .card, .panel, .try, .assistant, .tree, .edit, .side, .page, main") && p.querySelector("h2, h3, h4, h5, h1");
    if (h && !h.contains(e) && h.textContent!.trim()) return short(h.textContent!, 60);
  }
  return "";
}

type Found = { box: Box; answer: NonNullable<Answer> };
/** What is under the pointer. */
function under(x: number, y: number, layer: Element): Found | null {
  const top = document.elementsFromPoint(x, y).find((e) => !layer.contains(e));
  if (!top) return null;
  const known = top.closest("[data-point], [data-ref]") as Pointable | null;
  if (known?.point) {
    const a = known.point({ x0: x, y0: y, x1: x, y1: y }, true);
    if (a) return { box: a.box ? common(a.box, seen(known)) : seen(known), answer: a };
  }
  if (known?.hasAttribute("data-ref")) return { box: seen(known), answer: said(known) };
  const e = top.closest("button, a, tr, li, th, label, figure, p, h1, h2, h3, h4, h5, .chip, .job, .row, .card, section, .said");
  const t = e && short((e as HTMLElement).innerText || e.getAttribute("aria-label") || "", 400);
  if (!e || !t) return null;
  const h = heading(e);
  return { box: seen(e), answer: { label: short(t, 42), text: `“${t}”${h ? `, under “${h}”` : ""}` } };
}
const said = (e: Element) => ({ label: e.getAttribute("data-ref")!, text: e.getAttribute("data-say")!, see: e.hasAttribute("data-see") });

/** What a rectangle encloses, in words. */
function within(b: Box): { label: string; text: string; see: boolean } {
  const all = [...document.querySelectorAll<Pointable>("[data-point], [data-ref]")].filter((e) => !e.closest("[data-away]"));
  // drawn inside one thing that knows its own scale: a graph, an arena, a text
  const host = all.filter((e) => e.point && size(common(b, seen(e))) > 0.7 * size(b)).map((e) => e.point!(b, false)).find(Boolean);
  if (host) return { see: true, ...host };
  const full = all.filter((e) => { const s = size(seen(e)); return s > 0 && size(common(b, seen(e))) > 0.6 * s; });
  const outer = full.filter((e) => !full.some((o) => o !== e && o.contains(e)));
  const answers = outer.map((e) => (e.point ? e.point(seen(e), true) : said(e))).filter(Boolean) as NonNullable<Answer>[];
  if (answers.length) return { see: true, label: short(answers.slice(0, 3).map((a) => a.label).join(", ") + (answers.length > 3 ? "…" : ""), 60), text: "an area of the page with " + answers.slice(0, 14).map((a) => a.text).join("; ") + (answers.length > 14 ? `; and ${answers.length - 14} more` : "") };
  const around = document.elementsFromPoint((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2).find((e) => !e.closest("[data-away]"));
  const known = around?.closest("[data-ref]"), h = around && heading(around);
  return { see: true, label: known ? `part of ${known.getAttribute("data-ref")}` : "area of the page", text: known ? `a part of ${known.getAttribute("data-say")}` : `an area of the page${h ? `, under “${h}”` : ""}` };
}

/** Pictures of what is meant: where it is on the page, and the inside of the frame. */
function look(r: Ref, meant: Box, around: Box) {
  try {
    const shot = camera();
    r.wait = (async () => {
      try {
        r.pictures = size(meant) > 0.75 * size(around) ? [await shot(meant)] : [await shot(around, meant), await shot(meant)];
      } catch (e) {
        console.warn("no picture of what is pointed at:", e);
      }
      delete r.wait;
    })();
  } catch (e) {
    console.warn("no picture of what is pointed at:", e);
  }
}

/** The page waits for the user to click something or to draw a rectangle around it. */
export function Pointing({ path, onDone }: { path: string; onDone: (r: Ref | null) => void }) {
  const layer = useRef<HTMLDivElement>(null);
  const [found, setFound] = useState<Found | null>(null);
  const [drawn, setDrawn] = useState<Box | null>(null);
  const from = useRef<{ x: number; y: number } | null>(null);
  useEffect(() => {
    dispatchEvent(new Event("shoal:pointing")); // a replay stops, so that what is seen is what is meant
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); onDone(null); } };
    addEventListener("keydown", esc, true);
    return () => removeEventListener("keydown", esc, true);
  }, []);
  const rect = (e: PointerEvent): Box => { const a = from.current!; return { x0: Math.min(a.x, e.clientX), y0: Math.min(a.y, e.clientY), x1: Math.max(a.x, e.clientX), y1: Math.max(a.y, e.clientY) }; };
  const move = (e: PointerEvent) => {
    if (from.current) {
      if (drawn || Math.hypot(e.clientX - from.current.x, e.clientY - from.current.y) > 6) { setFound(null); setDrawn(rect(e)); }
    } else setFound(under(e.clientX, e.clientY, layer.current!));
  };
  const up = (e: PointerEvent) => {
    if (!from.current) return;
    if (!drawn) {
      from.current = null;
      const f = under(e.clientX, e.clientY, layer.current!);
      if (!f) return;
      const r: Ref = { label: f.answer.label, text: f.answer.text, path };
      if (f.answer.see) { const host = document.elementsFromPoint(e.clientX, e.clientY).find((x) => !layer.current!.contains(x))!.closest("[data-point], [data-ref]")!; look(r, f.box, seen(host)); }
      return onDone(r);
    }
    const b = common(rect(e), screen());
    from.current = null;
    setDrawn(null);
    if (b.x1 - b.x0 < 8 || b.y1 - b.y0 < 8) return;
    const w = within(b), r: Ref = { label: w.label, text: w.text, path };
    const main = document.querySelector("main")!, m = boxOf(main);
    if (w.see) look(r, b, size(common(b, m)) > 0.8 * size(b) ? common(m, screen()) : screen());
    onDone(r);
  };
  // the page still scrolls under the layer
  const wheel = (e: WheelEvent) => {
    for (let p = document.elementsFromPoint(e.clientX, e.clientY).find((x) => !layer.current!.contains(x)) || null; p; p = p.parentElement)
      if (p.scrollHeight > p.clientHeight + 1 && /auto|scroll/.test(getComputedStyle(p).overflowY)) { p.scrollBy(0, e.deltaY); return setFound(null); }
  };
  const b = drawn || found?.box;
  return (
    <div class="pointing" data-away ref={layer} onPointerMove={move} onPointerUp={up} onWheel={wheel} onContextMenu={(e) => { e.preventDefault(); onDone(null); }}
      onPointerDown={(e) => { if (e.button) return; e.preventDefault(); from.current = { x: e.clientX, y: e.clientY }; e.currentTarget.setPointerCapture(e.pointerId); }}>
      {b && <div class={drawn ? "frame drawn" : "frame"} style={{ left: b.x0, top: b.y0, width: b.x1 - b.x0, height: b.y1 - b.y0 }}>{found && <span class={b.y0 < 34 ? "below" : ""}>{found.answer.label}</span>}</div>}
      <p class="tip">Click something, or draw a rectangle around it. Esc to leave.</p>
    </div>
  );
}

/** Values along an axis between two shares of its length. */
export function span(axis: { from: number; to: number; log: boolean; label: string; names?: [number, string][] }, a: number, b: number) {
  const at = (s: number) => { const c = Math.min(1, Math.max(0, s)); return axis.log ? axis.from * Math.pow(axis.to / axis.from, c) : axis.from + (axis.to - axis.from) * c; };
  const lo = at(a), hi = at(b), of = axis.names?.filter(([v]) => v >= Math.min(lo, hi) - 0.35 && v <= Math.max(lo, hi) + 0.35).map(([, n]) => n);
  return of ? (of.length ? of.join(", ") : "between two names") : `${fmt(lo)} to ${fmt(hi)}`;
}
