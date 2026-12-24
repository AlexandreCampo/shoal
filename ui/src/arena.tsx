import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { Gauge, Maximize, Pause, Play, Rewind } from "lucide-preact";
import { fmt, useKept } from "./api";
import { refer, usePoint, useView } from "./point";

/** The recording of one trial, or, before any trial, the scene of a task. */
export type Recording = {
  t: number[]; x: number[][]; y: number[][]; th: number[][]; carry?: number[][]; led?: number[][]; obj?: [number, number][][]; load_at?: [number, number][]; duration: number; arena: Shape; areas: (Shape & { id: number; kind?: string })[];
  light?: { x: number; y: number }; robot_radius: number; load?: { radius: number }; docks?: [number, number, number][];
  states: { name: string; states: string[]; at: number[][] }[]; drops?: { t: number[]; x: number[]; y: number[]; a: number[]; radius: number; half_life: number; saturation: number };
  trail?: any; measures: { name: string; value: number; min: number | null; max: number | null; over_time: (number | null)[] | null; count?: boolean }[]; seed: number; key: string;
};
type Shape = { circle?: number[]; rect?: number[]; hole?: number };

export const STATE_COLOURS = ["#257de0", "#f47230", "#00a585", "#d99400", "#d85f95", "#008a17", "#6a4ce2", "#d93c3d"];
const INK = "#16262e", BUFF = "#f6e3a1";
const css = (n: string) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

function bounds(a: Shape) {
  if (a.circle) return [a.circle[0] - a.circle[2], a.circle[1] - a.circle[2], a.circle[0] + a.circle[2], a.circle[1] + a.circle[2]];
  const [x, y, w, h] = a.rect || [0, 0, 2, 2];
  return [x - w / 2, y - h / 2, x + w / 2, y + h / 2];
}

/** Marks on the ground, as a grid that fades and is added to while time goes on. */
class Marks {
  grid: Float32Array; nx: number; ny: number; cell: number; time = 0; next = 0; picture: HTMLCanvasElement; top = 0.15;
  constructor(private d: NonNullable<Recording["drops"]>, private b: number[]) {
    const size = Math.max(b[2] - b[0], b[3] - b[1]);
    this.cell = Math.max(size / 260, 0.012);
    this.nx = Math.ceil((b[2] - b[0]) / this.cell);
    this.ny = Math.ceil((b[3] - b[1]) / this.cell);
    this.grid = new Float32Array(this.nx * this.ny);
    this.picture = document.createElement("canvas");
    this.picture.width = this.nx;
    this.picture.height = this.ny;
  }
  goto(t: number) {
    const { d, grid } = this;
    if (t < this.time) {
      // backwards: start again from the marks that can still be seen
      grid.fill(0);
      const from = d.half_life ? t - 9 * d.half_life : -1;
      this.next = 0;
      while (this.next < d.t.length && d.t[this.next] < from) this.next++;
      this.time = Math.max(0, from);
    }
    const fade = (a: number, b: number) => (d.half_life ? Math.pow(0.5, (b - a) / d.half_life) : 1);
    if (d.half_life && t > this.time) {
      const f = fade(this.time, t);
      for (let i = 0; i < grid.length; i++) grid[i] *= f;
    }
    const r = Math.max(d.radius, this.cell * 0.8), n = Math.ceil(r / this.cell);
    for (; this.next < d.t.length && d.t[this.next] <= t; this.next++) {
      const k = this.next, a = d.a[k] * fade(d.t[k], t);
      const cx = (d.x[k] - this.b[0]) / this.cell, cy = (d.y[k] - this.b[1]) / this.cell;
      for (let j = Math.floor(cy) - n; j <= cy + n; j++)
        for (let i = Math.floor(cx) - n; i <= cx + n; i++) {
          if (i < 0 || j < 0 || i >= this.nx || j >= this.ny) continue;
          const q = (((i + 0.5 - cx) * this.cell) ** 2 + ((j + 0.5 - cy) * this.cell) ** 2) / (r * r);
          if (q < 1) grid[j * this.nx + i] = Math.min(d.saturation, grid[j * this.nx + i] + a * (1 - q));
        }
    }
    this.time = t;
  }
  draw() {
    const c = this.picture.getContext("2d")!, im = c.createImageData(this.nx, this.ny), g = this.grid;
    let top = 0.15;
    for (let i = 0; i < g.length; i++) if (g[i] > top) top = g[i];
    this.top = top;
    const k = 3.2 / top;
    for (let j = 0; j < this.ny; j++)
      for (let i = 0; i < this.nx; i++) {
        const v = g[(this.ny - 1 - j) * this.nx + i];
        if (v < 0.004) continue;
        // deeper water is darker
        const s = 1 - Math.exp(-v * k), p = 4 * (j * this.nx + i);
        im.data[p] = 150 - 130 * s;
        im.data[p + 1] = 200 - 118 * s;
        im.data[p + 2] = 232 - 72 * s;
        im.data[p + 3] = 255 * Math.min(1, 0.18 + 0.9 * s);
      }
    c.putImageData(im, 0, 0);
    return this.picture;
  }
}

/** Round step for the scale around the chart: 0.1, 0.2, 0.5, 1, 2... m */
const stepOf = (size: number) => {
  const p = Math.pow(10, Math.floor(Math.log10(size / 5)));
  return [1, 2, 5, 10].map((m) => m * p).find((s) => size / s <= 12) || p * 10;
};

/** What the view looks at: how much larger than the whole arena, and the place in the middle. */
type Camera = { z: number; x: number; y: number };
const CLOSEST = 40;

/** Speeds of the replay, times real time: one step of the slider, of the wheel over it, or of the keys + and − below the view. */
const SPEEDS = [0.2, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 1000];

export function Arena({ rec, scene, tall, about = "" }: { rec?: Recording | null; scene?: any; tall?: boolean; about?: string }) {
  const canvas = usePoint<HTMLCanvasElement>((q, click) => {
    // a robot, a place, or a region, at the moment shown
    const r = canvas.current!.getBoundingClientRect(), v = view.current, at = (cx: number, cy: number) => [(cx - r.left - v.x) / v.s, -(cy - r.top - v.y) / v.s];
    const m = (n: number) => fmt(+n.toFixed(2)), when = rec ? `, in the trial shown${about ? ` (${about})` : ""}, at t = ${Math.round(clock.current)} s of ${Math.round(end)}` : ", in the empty scene";
    const areas: any[] = (rec?.areas || scene?.areas || []).filter((a: any) => a.circle || a.rect), called = (a: any) => (a.kind === "nest" ? "nest" : a.kind === "source" ? `source ${a.id}` : `area ${a.id}`);
    const states = (i: number) => (rec?.states || []).map((s) => `${rec!.states.length > 1 ? s.name.split("/").pop() + ": " : ""}${s.states[s.at[k][i]]?.replace(/_/g, " ")}`).join(", ");
    if (click) {
      const [x, y] = at(q.x0, q.y0), i = rec ? nearest(x, y, Math.max(0.1, 16 / v.s)) : -1;
      if (i >= 0) {
        const [cx, cy, w] = [r.left + v.x + drawn.current[i][0] * v.s, r.top + v.y - drawn.current[i][1] * v.s, Math.max(12, rec!.robot_radius * v.s + 7)];
        return { label: `robot ${i + 1}`, text: `robot ${i + 1} of ${rec!.x[k].length} (counted from 1)${when}: at x = ${m(rec!.x[k][i])}, y = ${m(rec!.y[k][i])} m, heading ${Math.round((rec!.th[k][i] * 180) / Math.PI)}°${rec!.carry?.[k][i] ? ", carrying food" : ""}${states(i) ? `, state ${states(i)}` : ""}`, see: true, box: { x0: cx - w, y0: cy - w, x1: cx + w, y1: cy + w } };
      }
      const a = areas.find((a) => { const [cx, cy, p, h] = a.circle || a.rect; return a.circle ? Math.hypot(x - cx, y - cy) < p : Math.abs(x - cx) < p / 2 && Math.abs(y - cy) < h / 2; });
      if (a) { const e = bounds(a); return { label: called(a), text: `the ${called(a)} at x = ${m((e[0] + e[2]) / 2)}, y = ${m((e[1] + e[3]) / 2)} m${when}`, see: true, box: { x0: r.left + v.x + e[0] * v.s, x1: r.left + v.x + e[2] * v.s, y0: r.top + v.y - e[3] * v.s, y1: r.top + v.y - e[1] * v.s } }; }
      return { label: rec ? "the trial" : "the arena", text: `the arena${when}; one points at x = ${m(x)}, y = ${m(y)} m`, see: true };
    }
    const [x0, y1] = at(q.x0, q.y0), [x1, y0] = at(q.x1, q.y1);
    const robots = rec ? rec.x[k].map((_, i) => i).filter((i) => rec.x[k][i] >= x0 && rec.x[k][i] <= x1 && rec.y[k][i] >= y0 && rec.y[k][i] <= y1) : [];
    const there = areas.filter((a) => { const e = bounds(a); return e[0] < x1 && e[2] > x0 && e[1] < y1 && e[3] > y0; }).map(called);
    return { label: "part of the arena", text: `the region x from ${m(x0)} to ${m(x1)} m, y from ${m(y0)} to ${m(y1)} m of the arena${when}. ${rec ? (robots.length ? `Robots in it (counted from 1): ${robots.map((i) => `${i + 1}${states(i) ? ` (${states(i)})` : ""}`).join(", ")}.` : "No robot in it.") : ""}${there.length ? ` It touches: ${there.join(", ")}.` : ""}`, see: true };
  });
  const holder = useRef<HTMLDivElement>(null);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useKept("speed", 0);
  const [, redraw] = useState(0);
  const [by, setBy] = useState(0);
  const [picked, setPicked] = useState<number | null>(null);
  const clock = useRef(0);
  const view = useRef({ s: 1, x: 0, y: 0, fit: 1, midX: 0, midY: 0 });
  const drawn = useRef<[number, number][]>([]); // where each robot is on the screen now, in metres

  const shape: Shape = rec?.arena || scene?.arena || { circle: [0, 0, 1] };
  const b = bounds(shape), middle = { x: (b[0] + b[2]) / 2, y: (b[1] + b[3]) / 2 };
  const [camera, setCamera] = useState<Camera | null>(null); // null: the whole arena
  useEffect(() => setCamera(null), [JSON.stringify(shape)]);
  const inside = (c: Camera): Camera => ({ z: c.z, x: Math.min(b[2], Math.max(b[0], c.x)), y: Math.min(b[3], Math.max(b[1], c.y)) });
  /** Larger or smaller around a place of the screen, which stays where it is. Back at the whole arena, it is centred. */
  const zoom = (times: number, px: number, py: number) => setCamera((now) => {
    const c = now || { z: 1, ...middle }, v = view.current, z = Math.min(CLOSEST, c.z * times);
    if (z <= 1.001) return null;
    const keep = 1 / (v.fit * c.z) - 1 / (v.fit * z);
    return inside({ z, x: c.x + (px - v.midX) * keep, y: c.y - (py - v.midY) * keep });
  });
  const marks = useMemo(() => (rec?.drops ? new Marks(rec.drops, b) : null), [rec?.key]);
  useEffect(() => {
    clock.current = 0;
    setPlaying(true);
    setPicked(null);
    setBy(0);
  }, [rec?.key]);

  const end = rec ? rec.t[rec.t.length - 1] : 0;
  const auto = Math.max(1, end / 25); // the whole trial in about 25 s
  const rate = speed || auto;
  const notch = SPEEDS.reduce((best, v, i) => (Math.abs(Math.log(v / rate)) < Math.abs(Math.log(SPEEDS[best] / rate)) ? i : best), 0);
  const faster = (way: number) => { const v = way > 0 ? SPEEDS.find((v) => v > rate * 1.001) : SPEEDS.filter((v) => v < rate * 0.999).pop(); if (v) setSpeed(v); };
  const turned = useRef({ sum: 0, at: 0 });
  const onWheel = (e: WheelEvent) => {
    e.preventDefault(); // the page stays where it is
    const d = -e.deltaY * (e.deltaMode ? 33 : 1), w = turned.current;
    if (e.timeStamp - w.at > 250 || d * w.sum < 0) w.sum = 0;
    w.at = e.timeStamp;
    w.sum += d;
    if (Math.abs(w.sum) >= 50) (faster(w.sum), (w.sum = 0)); // a touchpad sends many small turns
  };

  const draw = () => {
    const c = canvas.current, h = holder.current;
    if (!c || !h) return;
    const W = h.clientWidth, H = h.clientHeight, dpr = devicePixelRatio || 1;
    if (!W || !H) return;
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) {
      c.width = Math.round(W * dpr);
      c.height = Math.round(H * dpr);
    }
    const g = c.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const frame = 22, w = b[2] - b[0], hh = b[3] - b[1];
    const left = 40; // room for the numbers
    const fit = Math.min((W - left - 22) / w, (H - 2 * frame - 8) / hh), c0 = camera || { z: 1, ...middle }, s = fit * c0.z;
    const midX = W / 2 + 9, midY = H / 2, X = (x: number) => midX + (x - c0.x) * s, Y = (y: number) => midY - (y - c0.y) * s;
    view.current = { s, x: X(0), y: Y(0), fit, midX, midY };
    const seen = [c0.x - w / 2 / c0.z, c0.y - hh / 2 / c0.z, c0.x + w / 2 / c0.z, c0.y + hh / 2 / c0.z];
    const outline = (a: Shape) => {
      g.beginPath();
      if (a.circle) g.arc(X(a.circle[0]), Y(a.circle[1]), a.circle[2] * s, 0, 7);
      else if (a.rect) g.rect(X(a.rect[0] - a.rect[2] / 2), Y(a.rect[1] + a.rect[3] / 2), a.rect[2] * s, a.rect[3] * s);
    };
    // the sheet and its graduated border, as on a chart
    const x0 = X(seen[0]) - 4, x1 = X(seen[2]) + 4, y0 = Y(seen[3]) - 4, y1 = Y(seen[1]) + 4;
    g.fillStyle = css("--shallow");
    g.fillRect(x0, y0, x1 - x0, y1 - y0);
    const step = stepOf(Math.max(w, hh) / c0.z), band = 5;
    g.font = `10px ${css("--mono")}`;
    g.textBaseline = "middle";
    g.lineWidth = 1;
    g.strokeStyle = g.fillStyle = INK;
    const ticks = (from: number, to: number, at: (v: number) => number, across: boolean) => {
      const first = Math.floor(from / step) - 1;
      for (let k = first; k * step < to; k++) {
        const p = Math.max(at(Math.max(k * step, from)), across ? x0 : -1e9), q = at(Math.min((k + 1) * step, to));
        if ((k + 1) * step <= from) continue;
        if (((k % 2) + 2) % 2 === 0) {
          if (across) g.fillRect(p, y0 - band, q - p, band), g.fillRect(p, y1, q - p, band);
          else g.fillRect(x0 - band, q, band, p - q), g.fillRect(x1, q, band, p - q);
        }
        if (k * step >= from - 1e-9) {
          const label = fmt(+(k * step).toPrecision(6)).replace("-", "−");
          if (across) { g.textAlign = "center"; g.fillText(label, at(k * step), y1 + band + 8); }
          else { g.textAlign = "right"; g.fillText(label, x0 - band - 3, at(k * step)); }
        }
      }
    };
    ticks(seen[0], seen[2], X, true);
    ticks(seen[1], seen[3], Y, false);
    g.strokeRect(x0 - band + 0.5, y0 - band + 0.5, x1 - x0 + 2 * band - 1, y1 - y0 + 2 * band - 1);
    g.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1);

    g.save();
    if (camera) {
      g.beginPath();
      g.rect(x0, y0, x1 - x0, y1 - y0);
      g.clip();
    }
    content();
    g.restore();

    function content() {
    // the arena
    outline(shape);
    g.fillStyle = "#fdfefe";
    g.fill();
    g.save();
    outline(shape);
    g.clip();
    let k = 0, f = 0;
    if (rec) {
      const t = clock.current, T = rec.t;
      k = Math.min(T.length - 1, Math.max(0, T.findIndex((v) => v > t) - 1));
      if (t >= end) k = T.length - 1;
      f = k < T.length - 1 ? (t - T[k]) / (T[k + 1] - T[k]) : 0;
    }
    if (marks) {
      marks.goto(clock.current);
      g.imageSmoothingEnabled = true;
      g.drawImage(marks.draw(), X(b[0]), Y(b[3]), marks.nx * marks.cell * s, marks.ny * marks.cell * s);
    }
    const areas = rec?.areas || (scene?.areas || []).filter((a: any) => !(a.at_light && scene.light?.placement));
    for (const a of areas) {
      const colour = a.kind === "nest" ? css("--magenta") : a.kind === "source" ? "#2f7d32" : "#8a6d1b";
      outline(a);
      g.fillStyle = colour + "1f";
      g.fill();
      g.strokeStyle = colour;
      g.lineWidth = 1.5;
      if (a.kind === "nest") g.setLineDash([]);
      else g.setLineDash([4, 3]);
      g.stroke();
      g.setLineDash([]);
      const [cx, cy] = a.circle || a.rect || [0, 0];
      g.fillStyle = colour;
      g.font = `italic 12px ${css("--serif")}`;
      g.textAlign = "center";
      const r = a.circle ? a.circle[2] : (a.rect?.[3] || 0) / 2;
      const name = a.kind === "nest" ? "nest" : a.kind === "source" ? `source ${a.id}` : `area ${a.id}`;
      g.fillText(name, X(cx), Y(cy + r) - 8 < y0 + 14 ? Y(cy - r) + 10 : Y(cy + r) - 8);
    }
    g.restore();
    if (shape.hole && shape.circle) {
      g.beginPath();
      g.arc(X(shape.circle[0]), Y(shape.circle[1]), shape.hole * s, 0, 7);
      g.fillStyle = css("--shallow");
      g.fill();
      g.stroke();
    }
    outline(shape);
    g.strokeStyle = INK;
    g.lineWidth = 1.5;
    g.stroke();
    const lamp = rec?.light || (scene?.light && scene.light.x != null ? scene.light : null);
    if (lamp) star(g, X(lamp.x), Y(lamp.y), 9);
    else if (scene?.light?.placement) {
      outline(scene.light.placement);
      g.setLineDash([2, 4]);
      g.strokeStyle = "#b98500";
      g.stroke();
      g.setLineDash([]);
      g.fillStyle = "#8a6d1b";
      g.font = `italic 12px ${css("--serif")}`;
      g.textAlign = "center";
      g.fillText("the lamp is somewhere in here", X(middle.x), Y(middle.y));
    }
    if (!rec) return;
    const r = Math.max(3.5, rec.robot_radius * s);
    for (const [ox, oy] of rec.obj?.[k] || []) {
      g.beginPath();
      g.arc(X(ox), Y(oy), Math.max(2, 0.02 * s), 0, 7);
      g.fillStyle = "#8a6d1b";
      g.fill();
    }
    if (rec.load_at?.[k] && rec.load) {
      g.beginPath();
      g.arc(X(rec.load_at[k][0]), Y(rec.load_at[k][1]), rec.load.radius * s, 0, 7);
      g.fillStyle = BUFF;
      g.fill();
      g.stroke();
    }
    const states = rec.states[by];
    const n = rec.x[k].length, k2 = Math.min(k + 1, rec.x.length - 1);
    if (picked != null && picked < n) {
      // where the chosen robot has been in the last two minutes
      g.beginPath();
      for (let q = Math.max(0, k - Math.ceil(120 / (rec.t[1] - rec.t[0] || 1))); q <= k; q++) g.lineTo(X(rec.x[q][picked]), Y(rec.y[q][picked]));
      g.strokeStyle = css("--magenta");
      g.lineWidth = 1.2;
      g.stroke();
    }
    drawn.current = rec.x[k].map((x, i) => [x + (rec.x[k2][i] - x) * f, rec.y[k][i] + (rec.y[k2][i] - rec.y[k][i]) * f]);
    for (let i = 0; i < n; i++) {
      const x = X(drawn.current[i][0]), y = Y(drawn.current[i][1]);
      let d = rec.th[k2][i] - rec.th[k][i];
      d = Math.atan2(Math.sin(d), Math.cos(d));
      const a = -(rec.th[k][i] + d * f);
      g.save();
      g.translate(x, y);
      g.rotate(a);
      g.beginPath();
      g.arc(0, 0, r, 0, 7);
      g.fillStyle = states ? STATE_COLOURS[states.at[k][i] % 8] : INK;
      g.fill();
      g.beginPath();
      g.moveTo(r * 0.82, 0);
      g.lineTo(-r * 0.42, r * 0.55);
      g.lineTo(-r * 0.12, 0);
      g.lineTo(-r * 0.42, -r * 0.55);
      g.closePath();
      g.fillStyle = rec.carry?.[k][i] ? BUFF : "#ffffffe0";
      g.fill();
      const led = rec.led?.[k][i];
      if (led) {
        g.beginPath();
        g.arc(0, 0, r + 2.5, 0, 7);
        g.strokeStyle = ["", "#d93c3d", "#008a17", "#257de0"][led] || INK;
        g.lineWidth = 2;
        g.stroke();
      }
      if (i === picked) {
        g.beginPath();
        g.arc(0, 0, r + 4, 0, 7);
        g.strokeStyle = css("--magenta");
        g.lineWidth = 2;
        g.stroke();
      }
      g.restore();
    }
    }
  };
  const drawing = useRef(draw);
  drawing.current = draw;

  useEffect(() => {
    let raf = 0, last = performance.now(), shown = 0;
    const loop = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (rec && playing) {
        clock.current = Math.min(end, clock.current + dt * rate);
        if (clock.current >= end) setPlaying(false);
        drawing.current();
        if (now - shown > 90) {
          shown = now;
          redraw((x) => x + 1);
        }
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [rec?.key, playing, rate]);
  useEffect(() => drawing.current());
  useEffect(() => {
    const o = new ResizeObserver(() => drawing.current());
    o.observe(holder.current!);
    return () => o.disconnect();
  }, []);

  const t = clock.current;
  const k = rec ? Math.max(0, t >= end ? rec.t.length - 1 : rec.t.findIndex((v) => v > t) - 1) : 0;
  const states = rec?.states[by];
  /** The robot nearest to a place, or -1 when none is within `d`. */
  function nearest(x: number, y: number, d = Infinity) {
    let best = -1;
    drawn.current.forEach((q, i) => {
      const w = Math.hypot(q[0] - x, q[1] - y);
      if (w < d) (d = w), (best = i);
    });
    return best;
  }
  useEffect(() => { const f = () => setPlaying(false); addEventListener("shoal:pointing", f); return () => removeEventListener("shoal:pointing", f); }, []);
  useView(() => rec && `Trial shown: ${about}, at t = ${Math.round(t)} s of ${Math.round(end)}${picked != null ? `, robot ${picked + 1} chosen` : ""}${camera ? `, zoomed ${fmt(+camera.z.toPrecision(2))} times around x = ${fmt(+camera.x.toFixed(2))}, y = ${fmt(+camera.y.toFixed(2))} m` : ""}. For the whole trial: ${rec.measures.map((m) => `${m.name} = ${fmt(m.value)}`).join("; ")}`);
  const all = useRef<HTMLDivElement>(null), mouse = useRef<[number, number] | null>(null), keys = useRef<(way: number) => void>(() => {});
  /** + and −: larger or smaller over the view; over the controls below it, faster or slower. */
  keys.current = (way) => {
    const [x, y] = mouse.current || [view.current.midX, view.current.midY];
    if (holder.current?.matches(":hover")) zoom(way > 0 ? 1.25 : 0.8, x, y);
    else if (rec) faster(way);
  };
  useEffect(() => {
    // while the mouse is over all this; a text being written keeps its keys, and Ctrl + its zoom
    const f = (e: KeyboardEvent) => {
      const way = e.key === "+" || e.key === "=" ? 1 : e.key === "-" || e.key === "−" ? -1 : 0, on = e.target as HTMLElement;
      if (!way || e.ctrlKey || e.metaKey || e.altKey || !all.current?.matches(":hover") || on.closest?.("textarea, select, input:not([type=range], [type=checkbox])")) return;
      e.preventDefault();
      keys.current(way);
    };
    addEventListener("keydown", f);
    return () => removeEventListener("keydown", f);
  }, []);
  const place = (e: MouseEvent): [number, number] => { const r = canvas.current!.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  const held = useRef<[number, number] | null>(null), [moving, setMoving] = useState(false);
  const press = (e: PointerEvent) => {
    const [px, py] = place(e), v = view.current;
    if (e.button === 1) {
      e.preventDefault(); // the browser would scroll by itself
      canvas.current!.setPointerCapture(e.pointerId);
      held.current = [px, py];
      setMoving(true);
    }
    if (e.button !== 0 || !rec) return;
    // the nearest robot, however far, where it is seen at this moment; a click on the chosen one itself lets it go
    const x = (px - v.x) / v.s, y = -(py - v.y) / v.s, i = nearest(x, y);
    setPicked(i === picked && nearest(x, y, Math.max(rec.robot_radius, 8 / v.s)) === i ? null : i);
  };
  const move = (e: PointerEvent) => {
    const [px, py] = (mouse.current = place(e)), h = held.current;
    if (!h) return;
    held.current = [px, py];
    setCamera((now) => { const c = now || { z: 1, ...middle }, s = view.current.fit * c.z; return inside({ z: c.z, x: c.x - (px - h[0]) / s, y: c.y + (py - h[1]) / s }); });
  };
  const release = (e: PointerEvent) => { if (e.button === 1 || e.type === "pointercancel") (held.current = null), setMoving(false); };
  const wheel = (e: WheelEvent) => {
    e.preventDefault(); // the page stays where it is
    zoom(Math.exp(Math.max(-1, Math.min(1, (-e.deltaY * (e.deltaMode ? 33 : 1)) / 550))), ...place(e));
  };
  return (
    <div class="arena" ref={all}>
      <div class={`sheet ${tall ? "tall" : ""}`} ref={holder} style={{ aspectRatio: String(Math.min(1.6, Math.max(0.9, (b[2] - b[0]) / (b[3] - b[1])))) }}>
        <canvas ref={canvas} class={moving ? "moving" : ""} onPointerDown={press} onPointerMove={move} onPointerUp={release} onPointerCancel={release} onPointerLeave={() => (mouse.current = null)} onMouseDown={(e) => e.button === 1 && e.preventDefault()} onWheel={wheel} />
        <button type="button" class={`whole ${camera ? "on" : ""}`} title="Fit: show the whole arena" aria-label="Fit: show the whole arena" onClick={() => setCamera(null)}><Maximize size={14} />{camera && `${fmt(+camera.z.toPrecision(2))}×`}</button>
      </div>
      {rec && (
        <>
          <div class="player">
            <button type="button" class="icon" title={playing ? "Pause" : "Play"} aria-label={playing ? "Pause" : "Play"} onClick={() => { if (!playing && t >= end) clock.current = 0; setPlaying(!playing); }}>{playing ? <Pause size={16} /> : <Play size={16} />}</button>
            <button type="button" class="icon" title="Back to the start" aria-label="Back to the start" onClick={() => { clock.current = 0; draw(); redraw((x) => x + 1); }}><Rewind size={15} /></button>
            <input type="range" class="slider" aria-label="Time" min={0} max={1000} value={(t / end) * 1000} style={{ "--part": `${(t / end) * 100}%` } as any} onInput={(e) => { clock.current = (Number(e.currentTarget.value) / 1000) * end; setPlaying(false); draw(); redraw((x) => x + 1); }} />
            <output>{time(t)} / {time(end)}</output>
            <div class="speed" onWheel={onWheel}>
              <Gauge size={15} />
              <input type="range" class="slider" aria-label="Speed" title="Speed of the replay. Also: the wheel or the keys + and − with the mouse here. Over the view, they zoom." min={0} max={SPEEDS.length - 1} step={1} value={notch} style={{ "--part": `${(notch / (SPEEDS.length - 1)) * 100}%` } as any} onInput={(e) => setSpeed(SPEEDS[Number(e.currentTarget.value)])} />
              <button type="button" class={speed ? "" : "auto"} aria-label="Automatic speed" title={speed ? `${fmt(rate)} times real time. Click for the automatic speed: the whole trial in about 25 s.` : "Automatic speed: the whole trial in about 25 s."} onClick={() => setSpeed(0)}>{rate < 10 ? fmt(+rate.toPrecision(2)) : Math.round(rate)}×{!speed && <small>auto</small>}</button>
            </div>
          </div>
          {states && (
            <div class="legend">
              {rec.states.length > 1 && (
                <select aria-label="Colours show the state of" value={by} onChange={(e) => setBy(Number(e.currentTarget.value))}>
                  {rec.states.map((s, i) => <option key={i} value={i}>{s.name.split("/").pop()}</option>)}
                </select>
              )}
              {states.states.map((s, i) => (
                <span key={s}><i style={{ background: STATE_COLOURS[i % 8] }} />{s.replace(/_/g, " ")} <b>{states.at[k].filter((v) => v === i).length}</b></span>
              ))}
              {picked != null && <span class="picked">robot {picked + 1}: {states.states[states.at[k][picked]]?.replace(/_/g, " ")}</span>}
            </div>
          )}
          <Measures rec={rec} k={k} t={t} end={end} />
        </>
      )}
    </div>
  );
}

function Measures({ rec, k, t, end }: { rec: Recording; k: number; t: number; end: number }) {
  return (
    <table class="measures">
      <tbody>
        {rec.measures.map((m) => {
          const v = m.over_time;
          let line: any = null;
          if (v) {
            const good = v.filter((x): x is number => x != null), lo = Math.min(0, ...good), hi = Math.max(...good, m.count ? 1 : lo + 1e-9);
            const step = Math.max(1, Math.floor(v.length / 150));
            const pts = v.filter((_, i) => i % step === 0).map((x, i) => `${((i * step) / (v.length - 1)) * 160},${26 - (((x ?? 0) - lo) / (hi - lo || 1)) * 24}`).join(" ");
            line = <svg class="spark" viewBox="0 0 160 28" preserveAspectRatio="none"><polyline points={pts} /><line x1={(t / end) * 160} x2={(t / end) * 160} y1={0} y2={28} /></svg>;
          }
          const ok = m.min == null && m.max == null ? null : (m.min == null || m.value >= m.min) && (m.max == null || m.value <= m.max);
          return (
            <tr key={m.name} {...refer(m.name, `the measure “${m.name}” of the trial shown: ${fmt(m.value)} for the whole trial${v ? `, ${fmt(v[k])} at t = ${Math.round(t)} s` : ""}`, !!v)}>
              <th>{m.name}</th>
              <td>{line}</td>
              <td class="now">{v ? fmt(v[k]) : ""}</td>
              <td class="end" title="Value for the whole trial">{fmt(m.value)}{ok != null && <em class={ok ? "ok" : "no"}>{ok ? "✓" : "✗"}</em>}</td>
            </tr>
          );
        })}
      </tbody>
      <thead><tr><th>Measure</th><td /><td class="now">now</td><td class="end">trial</td></tr></thead>
    </table>
  );
}

const time = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
function star(g: CanvasRenderingContext2D, x: number, y: number, r: number) {
  g.beginPath();
  for (let i = 0; i < 16; i++) {
    const q = i % 2 ? r * 0.42 : i % 4 ? r * 0.75 : r;
    g.lineTo(x + q * Math.sin((i * Math.PI) / 8), y - q * Math.cos((i * Math.PI) / 8));
  }
  g.closePath();
  g.fillStyle = "#f2a600";
  g.fill();
  g.strokeStyle = INK;
  g.lineWidth = 0.8;
  g.stroke();
}
