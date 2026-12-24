import { useEffect, useRef } from "preact/hooks";
import type { Problem } from "./api";
import { usePoint } from "./point";

type Rule = [RegExp, string];
const PY: Rule[] = [
  [/"""[\s\S]*?(?:"""|$)|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?/y, "s"], [/#[^\n]*/y, "c"], [/@\w+/y, "d"],
  [/\b(?:def|return|if|elif|else|for|in|and|or|not|pass|from|import|True|False)\b/y, "k"], [/\b(?:parameter|variable|input|output|message)\b(?=\()/y, "d"],
  [/\b(?:speed|turn|led|deposit|grip|msg)\b/y, "o"], [/\b(?:prox|prox_x|prox_y|prox_max|light|light_dir|pheromone|pheromone_dir|carrying|ground|ground_value|neighbours|noise2?|heading|time_in_state|entering|chance)\b/y, "n"],
  [/\b\d+\.?\d*(?:e[-+]?\d+)?\b/y, "v"], [/\w+/y, ""],
];
const JSON_: Rule[] = [[/"(?:\\.|[^"\\\n])*"(?=\s*:)/y, "n"], [/"=(?:\\.|[^"\\\n])*"/y, "o"], [/"(?:\\.|[^"\\\n])*"?/y, "s"], [/-?\d+\.?\d*(?:[eE][-+]?\d+)?/y, "v"], [/\b(?:true|false|null)\b/y, "k"]];
const TEX: Rule[] = [[/(?<!\\)%[^\n]*/y, "c"], [/\\(?:begin|end|section|subsection|title)\*?\{[^}]*\}/y, "d"], [/\\(?:[A-Za-z]+|.)/y, "k"], [/\$+|\\\[|\\\]/y, "o"], [/\b\d+\.?\d*\b/y, "v"]];
const RULES = { python: PY, json: JSON_, latex: TEX };

const safe = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
function paint(text: string, rules: Rule[]) {
  let out = "", i = 0, plain = "";
  outer: while (i < text.length) {
    for (const [r, c] of rules) {
      r.lastIndex = i;
      const m = r.exec(text);
      if (m && m[0]) {
        if (c) {
          out += safe(plain) + `<span class="${c}">${safe(m[0])}</span>`;
          plain = "";
        } else plain += m[0];
        i += m[0].length;
        continue outer;
      }
    }
    plain += text[i++];
  }
  return out + safe(plain) + "\n";
}

/** Text with colours, line numbers and the line that is wrong. The browser's own text box does the editing. */
export function Editor({ text, onChange, language, problems = [], goto, label }: { text: string; onChange: (t: string) => void; language: keyof typeof RULES; problems?: Problem[]; goto?: { line: number; n: number }; label: string }) {
  const area = useRef<HTMLTextAreaElement>(null);
  const box = usePoint<HTMLDivElement>((b, click) => {
    // the lines one points at, with their text
    const r = area.current!.getBoundingClientRect(), all = text.split("\n"), top = r.top + parseFloat(getComputedStyle(area.current!).paddingTop);
    const line = (y: number) => Math.min(all.length, Math.max(1, Math.floor((y - top) / 20) + 1)), from = line(b.y0), to = click ? from : line(b.y1), h = box.current!.getBoundingClientRect();
    const quote = all.slice(from - 1, Math.min(to, from + 79)).join("\n");
    if (click && !quote.trim()) return null;
    return { label: from === to ? `line ${from}` : `lines ${from}–${to}`, text: `${from === to ? `line ${from}` : `lines ${from} to ${to}`} of the text on the screen (${label}):\n${quote}`, see: false, box: { x0: h.left, x1: h.right, y0: top + (from - 1) * 20, y1: top + to * 20 } };
  });
  const lines = text.split("\n").length;
  const bad = new Set(problems.map((p) => p.line).filter(Boolean));
  useEffect(() => {
    if (!goto || !area.current || !box.current) return;
    const at = text.split("\n").slice(0, goto.line - 1).join("\n").length + (goto.line > 1 ? 1 : 0);
    area.current.focus({ preventScroll: true });
    area.current.setSelectionRange(at, at);
    box.current.scrollTo({ top: Math.max(0, (goto.line - 4) * 20), behavior: "smooth" });
  }, [goto?.n]);
  const insert = (e: KeyboardEvent, s: string) => {
    e.preventDefault();
    document.execCommand("insertText", false, s); // keeps the browser's undo
  };
  return (
    <div class={`editor ${language}`} ref={box}>
      <div class="gutter" aria-hidden>
        {Array.from({ length: lines }, (_, i) => <span key={i} class={bad.has(i + 1) ? "bad" : ""}>{i + 1}</span>)}
      </div>
      <div class="code">
        <pre aria-hidden dangerouslySetInnerHTML={{ __html: paint(text, RULES[language]) }} />
        <textarea ref={area} aria-label={label} spellcheck={language === "latex"} autocapitalize="off" autocomplete="off" value={text} onInput={(e) => onChange(e.currentTarget.value)}
          onKeyDown={(e) => {
            const t = e.currentTarget;
            const start = text.lastIndexOf("\n", t.selectionStart - 1) + 1, before = text.slice(start, t.selectionStart), pad = before.match(/^\s*/)![0];
            if (e.key === "Tab" && !e.shiftKey) insert(e, language === "python" ? "    " : "  ");
            if (e.key === "Tab" && e.shiftKey && pad) {
              e.preventDefault();
              const n = Math.min(pad.length, language === "python" ? 4 : 2), at = t.selectionStart;
              t.setSelectionRange(start, start + n);
              document.execCommand("delete");
              t.setSelectionRange(at - n, at - n);
            }
            if (e.key === "Enter" && t.selectionStart === t.selectionEnd && language !== "latex") insert(e, "\n" + pad + (/[:[{]\s*$/.test(before) ? (language === "python" ? "    " : "  ") : ""));
          }} />
      </div>
    </div>
  );
}

export function Problems({ list, onGo }: { list: Problem[]; onGo?: (line: number) => void }) {
  if (!list.length) return null;
  return (
    <div class="problems" role="alert">
      {list.map((p, i) => p.line && onGo ? <button type="button" key={i} onClick={() => onGo(p.line!)}>{p.message}</button> : <p key={i}>{p.message}</p>)}
    </div>
  );
}
