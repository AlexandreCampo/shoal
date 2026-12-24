/** A rectangle of the window, in pixels. */
export type Box = { x0: number; y0: number; x1: number; y1: number };

/** Elements with this attribute are not part of the page as the user means it. */
const AWAY = "data-away";
let sheet: Promise<string> | null = null;

/** The style of the page as one text, with its font inside: a picture cannot fetch anything. */
async function style() {
  let css = await (await fetch("app.css")).text();
  for (const [whole, url] of [...css.matchAll(/url\(["']?([^"')]+\.(?:otf|ttf|woff2?))["']?\)/g)].map((m) => [m[0], m[1]])) {
    const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
    let s = "";
    for (let i = 0; i < bytes.length; i += 8192) s += String.fromCharCode(...bytes.subarray(i, i + 8192));
    css = css.replace(whole, `url(data:font/otf;base64,${btoa(s)})`);
  }
  // an animation would be drawn at its first instant, often invisible
  return css + "\n*, *::before, *::after { animation: none !important; transition: none !important; caret-color: transparent !important; }";
}

/** The page as it is now: what is typed, drawn and scrolled included. */
function copy() {
  const from = document.querySelector(".app")!, to = from.cloneNode(true) as HTMLElement;
  const walk = (a: Element, b: Element) => {
    if (a instanceof HTMLCanvasElement) {
      const i = document.createElement("img");
      i.src = a.toDataURL();
      i.setAttribute("style", `display: block; width: ${a.clientWidth}px; height: ${a.clientHeight}px;`);
      return b.replaceWith(i);
    }
    if (a instanceof HTMLTextAreaElement) b.textContent = a.value;
    else if (a instanceof HTMLInputElement) { b.setAttribute("value", a.value); a.checked ? b.setAttribute("checked", "") : b.removeAttribute("checked"); }
    else if (a instanceof HTMLSelectElement) [...b.querySelectorAll("option")].forEach((o, i) => (i === a.selectedIndex ? o.setAttribute("selected", "") : o.removeAttribute("selected")));
    // no scroll bar in the picture, but its room is kept: everything stays where it is on the screen
    const css = getComputedStyle(a);
    if (/auto|scroll/.test(css.overflowX + css.overflowY) && a instanceof HTMLElement) {
      const px = (v: string) => parseFloat(v) || 0, bar = a.offsetWidth - a.clientWidth - px(css.borderLeftWidth) - px(css.borderRightWidth);
      (b as HTMLElement).style.overflow = "hidden";
      if (bar > 0) (b as HTMLElement).style.paddingRight = `${px(css.paddingRight) + bar}px`;
    }
    const inside = [...a.children], copies = [...b.children];
    inside.forEach((c, i) => walk(c, copies[i]));
    if (a.scrollTop || a.scrollLeft) for (const c of b.children) (c as HTMLElement).style.translate = `${-a.scrollLeft}px ${-a.scrollTop}px`;
  };
  walk(from, to);
  to.querySelectorAll(`[${AWAY}]`).forEach((e) => e.remove());
  return new XMLSerializer().serializeToString(to);
}

/** Take the page once, then cut pictures out of it: `area` of the window, with a frame around `frame`. */
export function camera() {
  const page = copy(), w = innerWidth, h = innerHeight; // at once: the page may change while the rest is prepared
  const ready = (async () => {
    const css = await (sheet ||= style());
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}"><style>${css.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</style><foreignObject x="0" y="0" width="${w}" height="${h}"><body xmlns="http://www.w3.org/1999/xhtml" style="width: ${w}px; height: ${h}px">${page}</body></foreignObject></svg>`;
    const image = new Image();
    image.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
    await image.decode();
    return image;
  })();
  return async (area: Box, frame?: Box, longest = 1400) => {
    const image = await ready, W = area.x1 - area.x0, H = area.y1 - area.y0;
    const k = Math.min(longest / Math.max(W, H), frame ? 1.5 : 8), c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(W * k));
    c.height = Math.max(1, Math.round(H * k));
    const g = c.getContext("2d")!;
    g.fillStyle = "#fff";
    g.fillRect(0, 0, c.width, c.height);
    // the whole page at this size, moved so that the area falls on the canvas: letters and lines stay sharp
    g.drawImage(image, -area.x0 * k, -area.y0 * k, w * k, h * k);
    if (frame) {
      g.strokeStyle = "#a8246e";
      g.lineWidth = 3;
      g.strokeRect((frame.x0 - area.x0) * k - 2, (frame.y0 - area.y0) * k - 2, (frame.x1 - frame.x0) * k + 4, (frame.y1 - frame.y0) * k + 4);
    }
    return c.toDataURL("image/png");
  };
}
