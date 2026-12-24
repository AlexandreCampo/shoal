import { STATE_COLOURS } from "./arena";
import { refer } from "./point";

/** The states and how they hand over, laid on an ellipse. */
export function StateMap({ info, onGo }: { info: any; onGo: (s: string) => void }) {
  const states: string[] = info.states, n = states.length;
  if (n < 2) return null;
  const wide = Math.max(...states.map((s) => s.length)) * 6.6 + 26, W = 640, H = n > 5 ? 190 : 140, rx = W / 2 - wide / 2 - 12, ry = H / 2 - 24;
  const at = states.map((_, i) => { const a = -Math.PI + (i * 2 * Math.PI) / n; return [W / 2 + rx * Math.cos(a), H / 2 + ry * Math.sin(a)]; });
  const seen = new Set<string>();
  return (
    <svg class="states-map" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="States and transitions">
      <defs><marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0.8 L8,4 L0,7.2 L2,4z" /></marker></defs>
      {info.transitions.map((t: any, i: number) => {
        const a = states.indexOf(t.from), b = states.indexOf(t.to), key = `${a}-${b}`;
        if (a === b || seen.has(key)) return null;
        seen.add(key);
        const [x1, y1] = at[a], [x2, y2] = at[b], dx = x2 - x1, dy = y2 - y1, d = Math.hypot(dx, dy) || 1;
        const cx = (x1 + x2) / 2 - (dy / d) * 16, cy = (y1 + y2) / 2 + (dx / d) * 16;
        const edge = (x: number, y: number, tx: number, ty: number) => { const ux = tx - x, uy = ty - y, k = Math.min((wide / 2 + 4) / Math.abs(ux || 1e-6), 16 / Math.abs(uy || 1e-6)); return [x + ux * Math.min(1, k), y + uy * Math.min(1, k)]; };
        const [sx, sy] = edge(x1, y1, cx, cy), [ex, ey] = edge(x2, y2, cx, cy);
        return <path key={i} d={`M${sx},${sy} Q${cx},${cy} ${ex},${ey}`} marker-end="url(#tip)" />;
      })}
      {states.map((s, i) => (
        <g key={s} transform={`translate(${at[i][0]},${at[i][1]})`} {...refer(`state ${s}`, `the state ${s} of the program on the screen`)} onClick={() => onGo(s)} role="button" tabIndex={0} onKeyDown={(e) => e.key === "Enter" && onGo(s)}>
          <rect x={-wide / 2} y={-13} width={wide} height={26} rx={13} class={i === 0 ? "first" : ""} />
          <circle cx={-wide / 2 + 13} cy={0} r={4} fill={STATE_COLOURS[i % 8]} />
          <text x={6} y={4}>{s.replace(/_/g, " ")}</text>
        </g>
      ))}
    </svg>
  );
}
