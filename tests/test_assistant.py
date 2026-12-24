"""The assistant: one conversation that knows what is on the screen and what is pointed at. A small program stands in for
Claude Code: it writes down what it is given, and answers."""

import base64
import io
import json
import os
import stat
import sys
import tempfile
from pathlib import Path

from page import Page, Report
from PIL import Image, ImageChops, ImageStat

SHOTS = sys.argv[1] if len(sys.argv) > 1 else None
check = Report()
stand = tempfile.TemporaryDirectory(prefix="shoal-claude-")
got = Path(stand.name) / "got.jsonl"
fake = Path(stand.name) / "claude"
fake.write_text(f"""#!{sys.executable}
import json, sys, time
m = json.loads(sys.stdin.readline())
open({str(got)!r}, "a").write(json.dumps({{"args": sys.argv[1:], "content": m["message"]["content"]}}) + "\\n")
words = m["message"]["content"][0]["text"]
print(json.dumps({{"type": "assistant", "message": {{"content": [{{"type": "tool_use", "name": "mcp__shoal__read", "id": "1", "input": {{"path": "tasks/basic/gather.json"}}}}]}}}}), flush=True)
if words.endswith("slowly"):
    time.sleep(30)
print(json.dumps({{"type": "result", "result": "Answer to: " + words.split("\\n")[-1]}}), flush=True)
""")
fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
os.environ["PATH"] = f"{stand.name}:{os.environ['PATH']}"

A, G, M = "controllers/foraging/two feedbacks.assembly.json", "tasks/basic/gather.json", "models/foraging/traffic on a trail"
with Page(8949) as t:
    p = t.page
    asked = lambda: [json.loads(line) for line in got.read_text().splitlines()] if got.exists() else []
    words = lambda: asked()[-1]["content"][0]["text"]
    pictures = lambda: [Image.open(io.BytesIO(base64.b64decode(c["source"]["data"]))) for c in asked()[-1]["content"][1:]]
    chips = lambda: p.locator(".assistant form .ref b").all_inner_texts()

    def say(text):
        n = len(asked())
        p.locator(".assistant textarea").fill(text)
        p.keyboard.press("Enter")
        return t.until(lambda: len(asked()) == n + 1 and p.locator(".answer", has_text=f"Answer to: {text}").count() == 1, 8)

    def middle(where):
        b = where.bounding_box()
        return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2

    def point(x, y):
        p.locator(".assistant button", has_text="Point").click()
        p.mouse.move(x - 2, y)
        p.mouse.move(x, y)
        p.mouse.down()
        p.mouse.up()

    def draw(a, b, shot=None):
        p.locator(".assistant button", has_text="Point").click()
        p.mouse.move(*a)
        p.mouse.down()
        p.mouse.move((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        p.mouse.move(*b)
        if shot and SHOTS:
            p.screenshot(path=f"{SHOTS}/{shot}.png")
        p.mouse.up()
        t.until(lambda: p.locator(".assistant form .ref").count() > 0 and p.locator(".assistant form .ref.wait").count() == 0, 8)

    t.open(A)
    p.wait_for_selector('[data-node="mover"]')
    p.locator(".top button", has_text="Assistant").click()
    check("it says what it sees", t.until(lambda: "sees two feedbacks" in p.locator(".assistant header").inner_text()))
    check("a message is answered", say("hello"))
    check("it is told what is open", f"Open: {A} (assembly)" in words() and "Its canvas is shown." in words() and words().endswith("hello"), words())
    p.locator('[data-node="mover"] header').click(force=True, position={"x": 60, "y": 10})
    p.wait_for_selector(".panel .ports li.in")
    say("and now")
    check("and what is selected", "The module mover (controllers/foraging/modules/steer.py) is selected." in words(), words())
    first = asked()[0]["args"]
    check("the memory goes on", "--session-id" in first and asked()[1]["args"][asked()[1]["args"].index("--resume") + 1] == first[first.index("--session-id") + 1])

    t.open(G)
    p.wait_for_selector(".arena canvas")
    check("the conversation stays when another document is opened", t.until(lambda: p.locator(".said.user").count() == 2 and "sees gather" in p.locator(".assistant header").inner_text()))
    say("third")
    check("it is told the new view", f"Open: {G} (task)" in words() and p.locator(".where").count() == 2, words())

    # pointing
    p.locator(".assistant button", has_text="Point").click()
    x, y = middle(p.locator(".param", has_text="robots").first)
    p.mouse.move(x, y)
    p.mouse.move(x + 1, y)
    check("what is under the pointer is framed and named", t.until(lambda: p.locator(".pointing .frame span").inner_text() == "robots"))
    p.keyboard.press("Escape")
    check("Escape leaves", t.until(lambda: p.locator(".pointing").count() == 0) and not chips())
    point(x, y)
    check("a click takes it", t.until(lambda: chips() == ["robots"]), chips())
    b = p.locator(".editor").bounding_box()
    p.locator(".editor").scroll_into_view_if_needed()
    b = p.locator(".editor").bounding_box()
    draw((b["x"] + 60, b["y"] + 12 + 2 * 20 + 6), (b["x"] + 200, b["y"] + 12 + 4 * 20 + 6))
    check("a rectangle on a text takes its lines", t.until(lambda: chips() == ["robots", "lines 3–5"]), chips())
    t.open(A)
    p.wait_for_selector('[data-node="mover"]')
    p.wait_for_timeout(300)
    point(*middle(p.locator('[data-node="clear"] header')))
    check("what was pointed at stays while going elsewhere", t.until(lambda: chips() == ["robots", "lines 3–5", "module clear"]), chips())
    p.locator('.assistant [aria-label="Do not refer to robots"]').click()
    say("compare")
    lines = (t.root / G).read_text().split("\n")[2:5]
    check("the message says exactly what is meant", "1. lines 3–5: lines 3 to 5 of the text on the screen (Task):\n" + "\n".join(lines) in words() and "2. module clear: the module clear, which is controllers/foraging/modules/keep clear.py" in words() and "robots" not in words().split("<pointed_at>")[1].split("module clear")[0].replace("\n".join(lines), ""), words())
    check("and is shown with it", p.locator(".said.user").last.locator(".ref b").all_inner_texts() == ["lines 3–5", "module clear"] and not chips())
    check("text needs no picture", len(asked()[-1]["content"]) == 1)

    # a part of a graph
    t.open(M)
    p.wait_for_selector(".figure img")
    p.locator(".figure img").first.scroll_into_view_if_needed()
    p.wait_for_timeout(500)
    b = p.locator(".figure img").first.bounding_box()
    draw((b["x"] + b["width"] * 0.55, b["y"] + b["height"] * 0.3), (b["x"] + b["width"] * 0.8, b["y"] + b["height"] * 0.6), "point_graph")
    check("a rectangle on a graph", chips() == ["part of figure 1"], chips())
    if SHOTS:
        p.screenshot(path=f"{SHOTS}/point_chip.png")
    real, page_box = Image.open(io.BytesIO(p.screenshot())), p.locator("main").bounding_box()
    say("why does it bend here")
    q = words().split("The rectangle covers ")[-1].split(" Picture 1")[0]
    f = t.act("plot", path=M, figure=json.loads((t.root / M / "model.json").read_text())["plots"][0])["axes"][0]
    ends = [float(v.replace(",", "")) for v in q.rstrip(".").split("; ")[0].rsplit(": ", 1)[1].split(" to ")]
    bx, bw = f["box"][0], f["box"][2]
    want = [f["x"]["from"] + (f["x"]["to"] - f["x"]["from"]) * (s - bx) / bw for s in (0.55, 0.8)]
    check("is a range of values on its axes", all(abs(a - c) < 0.02 * (f["x"]["to"] - f["x"]["from"]) for a, c in zip(ends, want)), (q, want))
    ps = pictures()
    check("with two pictures: where it is, and what is inside", len(ps) == 2 and "Picture 1 shows the page with the area framed" in words() and ps[1].size[0] > 700, [i.size for i in ps])
    m = [round(page_box["x"]), round(page_box["y"]), round(page_box["x"] + page_box["width"]), round(page_box["y"] + page_box["height"])]
    seen = ImageChops.difference(real.convert("L").crop(m), ps[0].convert("L").resize((m[2] - m[0], m[3] - m[1])))
    off = ImageStat.Stat(seen).mean[0]
    check("the picture is the page as it is on the screen", off < 4, off)  # letters drawn a little differently give 2.7, a shift of one pixel 6.5
    colours = lambda i: len(i.convert("RGB").getcolors(1 << 24))
    check("the pictures are not empty", all(colours(i) > 20 for i in ps), [colours(i) for i in ps])
    if SHOTS:
        for k, i in enumerate(ps):
            i.save(f"{SHOTS}/given_{k + 1}.png")
    s = p.locator(".said.user .ref img").last.get_attribute("src")
    check("the picture stays in the conversation", p.evaluate("s => fetch(s).then(r => r.status + r.headers.get('content-type'))", s) == "200image/png")

    # a part of a trial
    t.open("tasks/foraging/one source.json")
    p.wait_for_selector(".try .chooser .picker")
    t.until(lambda: p.locator(".try .btn.main").is_enabled())
    p.locator(".try .btn.main").click()
    p.wait_for_selector(".player", timeout=20000)
    p.wait_for_timeout(1500)
    b = p.locator(".arena canvas").bounding_box()
    draw((b["x"] + b["width"] * 0.2, b["y"] + b["height"] * 0.3), (b["x"] + b["width"] * 0.7, b["y"] + b["height"] * 0.8))
    check("pointing stops the replay", p.locator('.player [aria-label="Play"]').count() == 1)
    say("what happens here")
    check("a rectangle on the arena is a region at that moment", all(k in words() for k in ("m of the arena, in the trial shown (controllers/", "seed 1), at t = ", "Robots in it (counted from 1): ", "Trial shown: controllers/")) and len(pictures()) == 2, words())
    if SHOTS:
        for k, i in enumerate(pictures()):
            i.save(f"{SHOTS}/given_{k + 3}.png")

    # stopping, and starting again
    p.locator(".assistant textarea").fill("slowly")
    p.keyboard.press("Enter")
    p.locator(".assistant button", has_text="Stop").click()
    check("it can be stopped", t.until(lambda: "Stopped." in p.locator(".said").last.inner_text(), 6))
    p.locator('.assistant [aria-label="Start again"]').click()
    p.locator(".ask .btn.main").click()
    check("a new conversation starts empty, and the old one is kept", t.until(lambda: p.locator(".said").count() == 0) and len(list((t.root / ".shoal/assistant").glob("conversation.*.old"))) == 1)
    say("again")
    check("with a new memory", "--session-id" in asked()[-1]["args"])
    check("no error in the page", not t.errors, t.errors)
stand.cleanup()
check.end()
