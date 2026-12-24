import MarkdownIt from "markdown-it";
import { useEffect, useRef, useState } from "preact/hooks";
import { ArrowUp, Check, RotateCcw, Square, SquareDashedMousePointer, TriangleAlert, X } from "lucide-preact";
import { ago, go, nameOf, talk, useKept, useNews } from "./api";
import { Pointing, type Ref, view } from "./point";
import { ask, attempt, Button } from "./ui";

const md = new MarkdownIt({ html: false, linkify: false });
type Step = { text?: string; action?: string; on?: string; error?: string };
type Message = { from: string; text: string; time: number; path?: string; refs?: { label: string; text: string; path?: string; pictures?: string[] }[]; steps?: Step[]; error?: string; ended?: number };
const DOES: Record<string, string> = {
  overview: "looked at the workspace", read: "read", write: "wrote", edit: "changed", reference: "read the reference", try_out: "tried one trial of", run: "started the batch of", job: "followed the job", results: "read the results of", compare: "tested the differences in", plot: "drew a figure of",
  compute: "computed with", distil: "started to teach", cluster_status: "looked at the clusters", move: "moved", copy: "copied", delete: "put in the trash", commit: "committed", history: "read the history of", make_folder: "made the folder", difference: "compared versions of", restore: "restored", stop: "stopped", set_wire_types: "changed the wire types", configure: "saved a configuration of", score: "tested on its fitness", evolvable: "looked at what can evolve in", keep_evolved: "kept a controller of", rename_fitness: "renamed a fitness function of",
};
const IDEAS: Record<string, string[]> = {
  program: ["Explain what it does, state by state", "Try it and tell me what goes wrong", "Simplify it without changing what it does"],
  assembly: ["Explain how the modules work together", "Try it and tell me what goes wrong", "Is every module needed? Test it"],
  network: ["Which controller could teach it, and on which task?", "Compare it with its teacher"],
  task: ["What does this task really test?", "Add a measure of…"],
  experiment: ["Prepare this batch from what I want to see, run it and draw the figures", "What do these results show?", "Which conditions are missing?"],
  model: ["Check the derivation step by step", "Which parameters matter most? Show it", "Compare it with the experiment…"],
  evolution: ["Check the fitness function on good and bad controllers", "Set this evolution up and run it", "What evolved, and why does it work?"],
  "": ["What is in this workspace?", "Make a controller that…", "Are the clusters free?"],
};

/** One conversation for the whole workspace. Each message tells what is on the screen, and what is pointed at. */
export function Assistant({ path, kind, request, onClose }: { path: string; kind: string; request: { text: string; n: number } | null; onClose: () => void }) {
  const news = useNews();
  const [c, setC] = useState<{ messages: Message[]; busy: boolean } | null>(null);
  const [text, setText] = useState("");
  const [refs, setRefs] = useState<Ref[]>([]);
  const [pointing, setPointing] = useState(false);
  const [sending, setSending] = useState(false);
  const [, redraw] = useState(0);
  const [model, setModel] = useKept("model", "");
  const list = useRef<HTMLDivElement>(null), box = useRef<HTMLTextAreaElement>(null), low = useRef(true), told = useRef(0);
  useEffect(() => {
    let off = false;
    talk("read").then((d) => !off && setC(d)).catch(() => {});
    return () => void (off = true);
  }, [news]);
  useEffect(() => { const l = list.current; if (l && low.current) l.scrollTop = l.scrollHeight; }, [c]);
  const send = (t: string, about: Ref[]) => {
    if (sending) return;
    low.current = true;
    setSending(true);
    attempt(async () => {
      const seen = view();
      await Promise.all(about.map((r) => r.wait));
      setC(await talk("ask", { text: t, model, view: seen, path, refs: about.map(({ wait: _, ...r }) => r) }));
      if (about.length) setRefs([]);
      setText("");
    }).finally(() => setSending(false));
  };
  useEffect(() => { if (request && request.n !== told.current) { told.current = request.n; send(request.text, []); } }, [request?.n]);
  useEffect(() => { const b = box.current; if (b) { b.style.height = "0"; b.style.height = Math.min(220, b.scrollHeight) + "px"; } }, [text]);
  const add = (r: Ref | null) => {
    setPointing(false);
    box.current?.focus();
    if (!r) return;
    setRefs((l) => [...l, r].slice(-12));
    r.wait?.then(() => redraw((n) => n + 1));
  };
  const messages = c?.messages || [], ready = !!text.trim() && !c?.busy && !sending;
  return (
    <aside class="assistant" aria-label="Assistant">
      <header>
        <div><h2>Assistant</h2><small>{path ? <>sees <b>{nameOf(path)}</b></> : "sees the start page"}</small></div>
        <button type="button" class="icon" title="Start again with an empty memory" aria-label="Start again" disabled={!messages.length || c?.busy} onClick={async () => { if (await ask({ title: "Start a new conversation?", text: "The assistant forgets this one. It is kept on the disk.", yes: "Start again" })) attempt(async () => setC(await talk("fresh"))); }}><RotateCcw size={15} /></button>
        <button type="button" class="icon" title="Close" aria-label="Close the assistant" onClick={onClose}><X size={16} /></button>
      </header>
      <div class="talk" ref={list} onScroll={(e) => { const l = e.currentTarget; low.current = l.scrollHeight - l.scrollTop - l.clientHeight < 60; }}>
        {c && !messages.length && (
          <div class="ideas">
            <p>It works in this workspace with you: it reads, writes, tries, runs batches here or on the clusters, and draws. It knows what you have on the screen, and you can point at anything to talk about it. You see each change and can take over at any moment.</p>
            {(IDEAS[kind] || IDEAS[""]).map((i) => <button type="button" key={i} onClick={() => { setText(i); box.current?.focus(); }}>{i}</button>)}
          </div>
        )}
        {messages.map((m, i) => <Said key={i} m={m} last={i === messages.length - 1} busy={!!c?.busy} where={m.from === "user" && m.path !== messages.slice(0, i).reverse().find((x) => x.from === "user")?.path ? m.path : undefined} />)}
      </div>
      <form onSubmit={(e) => { e.preventDefault(); if (ready) send(text, refs); }}>
        {refs.length > 0 && <div class="refs">{refs.map((r, i) => <span class={`ref ${r.wait ? "wait" : ""}`} key={i} title={r.text}>{r.pictures && <img src={r.pictures[r.pictures.length - 1]} alt="" />}<b>{r.label}</b><button type="button" class="icon tiny" aria-label={`Do not refer to ${r.label}`} onClick={() => setRefs(refs.filter((_, j) => j !== i))}><X size={11} /></button></span>)}</div>}
        <textarea ref={box} rows={1} placeholder={refs.length ? "What about it?" : "Ask, or say what to do"} value={text} onInput={(e) => setText(e.currentTarget.value)} onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (ready) send(text, refs); } }} />
        <div class="row between">
          <span class="row tight">
            <Button kind={`small ${pointing ? "on" : ""}`} onClick={() => setPointing(!pointing)} title="Point at something on the page, or draw a rectangle around it, to talk about it"><SquareDashedMousePointer size={14} />Point</Button>
            <select title="Which Claude model answers" aria-label="Model" value={model} onChange={(e) => setModel(e.currentTarget.value)}><option value="">usual model</option><option value="opus">Opus</option><option value="sonnet">Sonnet</option><option value="haiku">Haiku</option><option value="fable">Fable</option></select>
          </span>
          {c?.busy ? <Button onClick={() => attempt(() => talk("stop"))}><Square size={12} />Stop</Button> : <button class="btn main round" title="Send (Enter)" aria-label="Send" disabled={!ready}><ArrowUp size={16} /></button>}
        </div>
      </form>
      {pointing && <Pointing path={path} onDone={add} />}
    </aside>
  );
}

function Said({ m, last, busy, where }: { m: Message; last: boolean; busy: boolean; where?: string }) {
  const [all, setAll] = useState(false);
  if (m.from === "user") return (
    <>
      {where && <p class="where">in <button type="button" class="link" onClick={() => go(where)}>{nameOf(where)}</button></p>}
      <div class="said user">
        {m.refs && <div class="refs">{m.refs.map((r, i) => <button type="button" class="ref" key={i} title={r.text} onClick={() => r.pictures ? open(`/api/picture?name=${r.pictures[0]}`, "_blank") : r.path && go(r.path)}>{r.pictures && <img src={`/api/picture?name=${r.pictures[r.pictures.length - 1]}`} alt="" />}<b>{r.label}</b></button>)}</div>}
        <p>{m.text}</p>
      </div>
    </>
  );
  const live = last && busy && !m.ended, steps = m.steps || [];
  // words said on the way are shown while it works; afterwards the answer counts, and the way there can be opened
  const actions = steps.filter((s) => s.action), shown = live || all ? steps.filter((s) => s.action || s.text !== m.text) : [];
  return (
    <div class="said">
      {actions.length > 0 && !live && <button type="button" class="link small" onClick={() => setAll(!all)}>{all ? "Hide" : "Show"} the {actions.length} step{actions.length > 1 ? "s" : ""}</button>}
      {shown.length > 0 && (
        <ul class="steps">
          {shown.map((s, i) => s.action ? (
            <li key={i} class={s.error ? "bad" : ""} title={s.error}>{s.error ? <TriangleAlert size={12} /> : <Check size={12} />}<span>{DOES[s.action] || s.action.replace(/_/g, " ")} {s.on && <button type="button" class="link" onClick={() => go(s.on!)}>{nameOf(s.on)}</button>}{s.error && <em>{s.error}</em>}</span></li>
          ) : <li key={i} class="aside">{s.text}</li>)}
        </ul>
      )}
      {live ? <p class="working"><i /><i /><i />{actions.length ? "working" : "thinking"}</p> : m.text && <div class="answer" dangerouslySetInnerHTML={{ __html: md.render(m.text) }} />}
      {m.error && m.error !== m.text && <p class="warn">{m.error}</p>}
      {!live && <small class="quiet">{ago(m.ended || m.time)}</small>}
    </div>
  );
}
