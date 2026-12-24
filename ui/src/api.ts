import { useEffect, useRef, useState } from "preact/hooks";

export type Param = { value: number | null; about?: string; unit?: string; low?: number; high?: number };
export type Params = Record<string, Param>;
export type Choice = { path: string; configuration?: string; values?: Record<string, number>; name?: string };
export type Config = { path: string; name: string; description: string; values: Record<string, number>; version?: number; changed?: boolean };
export type Problem = { message: string; line: number | null };
export type DocEntry = { path: string; title: string; kind: string; version: number; changed: boolean; description: string; configurations?: { path: string; title: string; version: number; changed: boolean; description: string }[] };
export type Job = { id: string; kind: string; path: string; place: string; state: string; total: number; done: number; unit: string; error: string | null; note: string; who: string; seconds: number; created: number; rounds?: { round: number; error: number | null }[] };
export type Overview = { documents: DocEntry[]; folders: string[]; removed: string[]; commits: number; jobs: Job[]; clusters: string[]; recent: { time: number; who: string; what: string; path: string; note: string }[] };
export type Doc = {
  path: string; title: string; kind: string; text: string; settings: string | null; stamp: string; info: any; problems: Problem[]; used_by: string[]; version: number; changed: boolean;
  configurations?: Config[]; results?: { done: number; wanted: number; conditions: number; kept: number; old_simulator?: boolean }; running?: Job[];
};

export class Failure extends Error {
  constructor(message: string, public line: number | null = null, public conflict = false) {
    super(message);
  }
}

/** Of the program this page came with. */
const version = document.querySelector<HTMLMetaElement>('meta[name="shoal"]')?.content || "";

async function post(url: string, body: unknown) {
  let r: Response;
  const text = JSON.stringify(body);
  try {
    // keepalive: a save on its way ends even if the page is closed (browsers allow it up to 64 kB)
    r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json", "X-Shoal": version }, body: text, keepalive: url.endsWith("/write") && text.length < 20000 });
  } catch {
    throw new Failure("Shoal does not answer. Is it still running in its terminal?");
  }
  const d = await r.json();
  if (!r.ok) throw new Failure(d.error || "something went wrong", d.line ?? null, !!d.conflict);
  return d;
}
export const act = (name: string, args: Record<string, unknown> = {}): Promise<any> => post(`/api/do/${name}`, args);
export const talk = (what: string, args: Record<string, unknown> = {}): Promise<any> => post(`/api/assistant/${what}`, args);

/** Grows each time something changes on the server, whoever did it. */
let seen = -1;
/** Documents with changes not saved yet. */
const unsaved = new Set<string>();
const listeners = new Set<() => void>();
(async () => {
  for (;;) {
    try {
      const d = await (await fetch(`/api/news?seen=${seen}`)).json();
      if (version && d.version && d.version !== version && !unsaved.size) return location.reload(); // the program was updated
      if (d.seen !== seen) {
        seen = d.seen;
        listeners.forEach((f) => f());
      }
    } catch {
      await new Promise((r) => setTimeout(r, 2000));
    }
  }
})();
export function useNews() {
  const [n, set] = useState(0);
  useEffect(() => {
    let t = 0;
    const f = () => {
      clearTimeout(t);
      t = window.setTimeout(() => set((x) => x + 1), 80);
    };
    listeners.add(f);
    return () => void listeners.delete(f);
  }, []);
  return n;
}

export const go = (path: string) => (location.hash = path ? "#/" + path.split("/").map(encodeURIComponent).join("/") : "");
export const here = () => decodeURIComponent(location.hash.replace(/^#\/?/, ""));
export const nameOf = (path: string) => (path.split("/").pop() || "").replace(/(\.network|\.assembly)?\.(json|py)$/, "");
/** Where a configuration of a document is on the disk. */
export const configurationPath = (doc: string, name: string) => (doc.startsWith("models/") ? `${doc}/configurations/${name}.json` : `${doc.replace(/\.(py|json)$/, "")}.configurations/${name}.json`);
export const folderOf = (path: string) => path.split("/").slice(0, -1).join("/");
export const fmt = (v: number | null | undefined) =>
  v == null || !isFinite(v) ? "–" : Number.isInteger(v) ? v.toLocaleString("en") : Math.abs(v) >= 1000 ? Math.round(v).toLocaleString("en") : String(+v.toPrecision(3));
export const ago = (t: number) => {
  const s = Date.now() / 1000 - t;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  const d = new Date(t * 1000);
  return s < 86400 ? d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }) : d.toLocaleDateString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
};
export const span = (s: number) => (s < 1 ? "less than a second" : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);

/** A value that stays in this browser, such as which task a controller was last tried on. */
export function useKept<T>(key: string, first: T): [T, (v: T) => void] {
  const read = () => {
    try {
      const s = localStorage.getItem("shoal:" + key);
      return s ? (JSON.parse(s) as T) : first;
    } catch {
      return first;
    }
  };
  const [v, set] = useState<T>(read);
  const k = useRef(key);
  if (k.current !== key) {
    k.current = key;
    const n = read();
    if (JSON.stringify(n) !== JSON.stringify(v)) set(n);
  }
  return [
    v,
    (n: T) => {
      localStorage.setItem("shoal:" + key, JSON.stringify(n));
      set(n);
    },
  ];
}

/** Read a document, follow changes made elsewhere, and save what is typed here shortly after typing stops. */
export function useDoc(path: string) {
  const news = useNews();
  const [doc, setDoc] = useState<Doc | null>(null);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [clash, setClash] = useState<Doc | null>(null);
  const mine = useRef<{ text?: string; settings?: string } | null>(null);
  const busy = useRef(false);
  const stamp = useRef(""); // of the text on the disk, known at once and not at the next drawing
  const timer = useRef(0);

  /** The page is refreshed or closed: send at once what is not saved yet. */
  const leave = () => {
    clearTimeout(timer.current);
    const change = mine.current;
    if (!change || !stamp.current) return;
    mine.current = null;
    // while an earlier save is on its way its stamp is not known; the version it writes is kept in any case
    act("write", { path, ...change, stamp: busy.current ? undefined : stamp.current }).catch((e) => console.error(`${path}: ${e.message}`)).finally(() => unsaved.delete(path));
  };
  useEffect(() => {
    mine.current = null;
    stamp.current = "";
    setDoc(null);
    setClash(null);
    setError("");
    addEventListener("pagehide", leave);
    return () => { removeEventListener("pagehide", leave); push(); }; // another document opens
  }, [path]);

  useEffect(() => {
    if (mine.current || busy.current) return;
    let off = false;
    act("read", { path })
      .then((d) => {
        if (off || mine.current || busy.current) return;
        stamp.current = d.stamp;
        setDoc(d);
        setError("");
      })
      .catch((e) => !off && setError(e.message));
    return () => void (off = true);
  }, [path, news]);

  const push = async (force = false) => {
    clearTimeout(timer.current);
    if (!mine.current || busy.current || !stamp.current) return;
    const change = mine.current;
    busy.current = true;
    setSaving(true);
    try {
      const d = await act("write", { path, ...change, stamp: force ? undefined : stamp.current });
      stamp.current = d.stamp;
      // what was typed while saving stays on the screen
      const later = mine.current !== change;
      setDoc(later ? { ...d, text: (mine.current as any).text ?? d.text, settings: (mine.current as any).settings ?? d.settings } : { ...d, text: change.text !== undefined && d.kind === "program" ? change.text : d.text });
      if (!later) mine.current = null;
      setClash(null);
      setError("");
    } catch (e: any) {
      if (e.conflict) setClash(await act("read", { path }));
      else setError(e.message);
    }
    busy.current = false;
    setSaving(false);
    if (!mine.current) unsaved.delete(path);
    if (mine.current && mine.current !== change) push();
  };
  const save = (change: { text?: string; settings?: string }, wait = 500) => {
    mine.current = { ...(mine.current || {}), ...change };
    unsaved.add(path);
    setDoc((d) => d && { ...d, ...change });
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => push(), wait);
  };
  return {
    doc, error, saving, clash, save,
    /** Save now, and wait for it: before a run, for instance. */
    flush: async () => {
      while (busy.current) await new Promise((r) => setTimeout(r, 40));
      await push();
    },
    keepMine: () => push(true),
    takeTheirs: () => {
      mine.current = null;
      unsaved.delete(path);
      if (clash) stamp.current = clash.stamp;
      setDoc(clash);
      setClash(null);
    },
  };
}
export type Live = ReturnType<typeof useDoc>;
