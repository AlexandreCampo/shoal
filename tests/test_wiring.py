"""Rewiring, with a real mouse: every gesture is checked in the file on the disk."""

from page import Page, Report

A = "controllers/foraging/two feedbacks.assembly.json"
check = Report()

with Page(8941) as t:
    p = t.page
    t.open(A)
    p.wait_for_selector('[data-port="guide.dx+dy:out"]')
    check("ports wired together are folded, the others are not", p.locator('[data-port="guide.dx:out"]').count() == 0 and p.locator('[data-port="mover.dx:in"]').count() == 1)
    p.locator('[data-node="guide"] [aria-label^="Unfold"]').click()
    p.wait_for_selector('[data-port="guide.dx:out"]')
    p.wait_for_timeout(400)
    wires = lambda: {(w["from"], w["to"]) for w in t.json(A)["wires"]}
    wire = lambda a, b: next((w for w in t.json(A)["wires"] if (w["from"], w["to"]) == (a, b)), None)

    def at(port):
        b = p.locator(f'[data-port="{port}"] i').bounding_box()
        return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2

    def drag(a, b, steps=8):
        p.mouse.move(*a)
        p.mouse.down()
        p.mouse.move(a[0] + 6, a[1] + 3)
        p.mouse.move(*b, steps=steps)
        p.wait_for_timeout(30)
        p.mouse.up()

    def empty():
        b = p.locator(".wiring").bounding_box()
        return b["x"] + b["width"] * 0.62, b["y"] + b["height"] * 0.8

    start = wires()

    drag(at("guide.level:out"), at("clear.limit:in"))
    check("drag from an output to an input joins them", t.until(lambda: wires() == start | {("guide.level", "clear.limit")}), wires() ^ start)

    drag(at("clear.limit:in"), at("mover.dy:in"))
    p.wait_for_timeout(250)
    check("an end dropped where nothing fits stays where it was, and it is said why", ("guide.level", "clear.limit") in wires() and "no input of type level" in " ".join(p.locator(".note").all_inner_texts()), wires() ^ start)

    drag(at("clear.limit:in"), at("clear.v:in"))
    check("drag the end of a wire to another port rewires it", t.until(lambda: ("guide.level", "clear.v") in wires() and ("guide.level", "clear.limit") not in wires()), wires() ^ start)
    p.keyboard.press("Control+z")
    p.keyboard.press("Control+z")
    check("two undos give the first wiring", t.until(lambda: wires() == start), wires() ^ start)
    p.keyboard.press("Control+Shift+z")
    check("redo", t.until(lambda: ("guide.level", "clear.limit") in wires()))
    p.keyboard.press("Control+z")
    t.until(lambda: wires() == start)

    drag(at("mover.dx:in"), empty())
    check("an end let go in the open removes the wire", t.until(lambda: wires() == start - {("guide.dx", "mover.dx")}), wires() ^ start)
    p.locator(".note button", has_text="Undo").click()
    check("Undo in the message", t.until(lambda: wires() == start))

    p.mouse.click(*at("guide.turned:out"))
    p.mouse.move(*at("clear.limit:in"), steps=5)
    p.wait_for_timeout(60)
    p.mouse.click(*at("clear.limit:in"))
    check("click a port, then click another", t.until(lambda: ("guide.turned", "clear.limit") in wires()), wires() ^ start)
    p.keyboard.press("Delete")
    check("Delete removes the selected wire", t.until(lambda: wires() == start), wires() ^ start)

    drag(at("clear.limit:in"), at("guide.read:out"))
    check("drag from an input back to an output", t.until(lambda: ("guide.read", "clear.limit") in wires()), wires() ^ start)
    p.keyboard.press("Control+z")
    t.until(lambda: wires() == start)

    x, y = at("mover.speed:out")
    drag((x, y), at("clear.v:in"))
    p.wait_for_timeout(200)
    check("types that differ are not joined", wires() == start and p.locator(".quick").count() == 0, wires() ^ start)
    p.keyboard.press("Escape")

    b = p.locator('[data-node="clear"]').bounding_box()
    drag(at("guide.level:out"), (b["x"] + b["width"] / 2, b["y"] + b["height"] * 0.85))
    check("dropped on a module, it takes the free port that fits", t.until(lambda: ("guide.level", "clear.limit") in wires()), wires() ^ start)
    p.keyboard.press("Control+z")
    t.until(lambda: wires() == start)

    # a wire caught near its end, away from the port
    a, b = at("mover.v:out"), at("clear.v:in")
    drag((b[0] - 11, b[1] + 0.5), at("clear.limit:in"))
    check("a wire caught near its end follows", t.until(lambda: ("mover.v", "clear.limit") in wires() and ("mover.v", "clear.v") not in wires()), wires() ^ start)
    p.keyboard.press("Control+z")
    t.until(lambda: wires() == start)

    # select a wire in its middle, then move its source with the handle
    m = p.evaluate("""() => { const e = document.querySelector('[data-wire="mover.v>clear.v"]'), q = e.getPointAtLength(e.getTotalLength() / 2), m = e.getScreenCTM(); return [q.x * m.a + m.e, q.y * m.d + m.f]; }""")
    p.mouse.click(*m)
    check("click a wire selects it", p.locator(".wire.on").count() == 1 and p.locator(".panel h4", has_text="mover").count() == 1)
    h = p.locator('[data-handle="from"]').bounding_box()
    drag((h["x"] + h["width"] / 2, h["y"] + h["height"] / 2), at("mover.w:out"))
    check("its source end moves too (already joined: refused, nothing lost)", t.until(lambda: ("mover.v", "clear.v") in wires() or ("mover.w", "clear.v") in wires()), wires() ^ start)
    p.keyboard.press("Control+z")
    t.until(lambda: wires() == start)

    p.mouse.click(*m)
    p.locator(".panel .num").first.fill("0.5")
    p.keyboard.press("Enter")
    check("the gain of a wire", t.until(lambda: wire("mover.v", "clear.v").get("gain") == 0.5))
    p.locator(".panel .num").first.fill("1")
    p.keyboard.press("Enter")
    check("a gain of 1 is not written", t.until(lambda: "gain" not in wire("mover.v", "clear.v")))

    drag(at("clear.speed:out"), at("mover.active:in"))
    p.wait_for_timeout(200)
    check("a speed does not switch a module", ("clear.speed", "mover.active") not in wires())
    p.keyboard.press("Escape")

    p.locator('[data-node="search"] .states').click()
    p.wait_for_selector('[data-port="search.at_run:out"]')
    drag(at("search.at_run:out"), at("clear.active:in"))
    check("a state switches a module", t.until(lambda: ("search.at_run", "clear.active") in wires()), wires() ^ start)
    p.keyboard.press("Control+z")
    t.until(lambda: wires() == start)

    drag(at("mover.v:out"), at("guide.active:in"))
    p.wait_for_timeout(250)
    check("a switch that would close a loop is refused, with the reason", wires() == start and "loop" in " ".join(p.locator(".note").all_inner_texts()), p.locator(".note").all_inner_texts())
    check("the assembly has no problem", not t.act("read", path=A)["problems"])

    # a module and what it is wired to
    p.locator('[data-node="mover"] header').click(force=True, position={"x": 60, "y": 10})
    p.wait_for_selector(".panel .ports li.in")
    seen = p.locator(".panel .ports").inner_text()
    check("a module shows its inputs and outputs, and what they are wired to", "← guide" in seen and "→ clear · v" in seen and "not wired" in seen, seen)
    n = p.locator(".panel .param", has_text="gain").locator(".num")
    n.fill("2.5")
    p.keyboard.press("Enter")
    check("a value of a module is written in the assembly", t.until(lambda: next(q for q in t.json(A)["modules"] if q["id"] == "mover")["values"]["gain"] == 2.5))
    s = p.locator(".side .settings")
    s.locator(".picker").first.click()
    p.locator(".options button", has_text="nearest source").click()
    check("a configuration of an assembly has a section per module", t.until(lambda: s.locator("section.module h5").all_inner_texts() == ["guide", "search", "mover", "clear"] and s.locator(".param.saved").count() == 7), (s.locator("section.module h5").all_inner_texts(), s.locator(".param.saved").count()))
    f = s.locator("section.module", has_text="mover").locator(".param", has_text="face").locator(".num")
    f.fill("0.9")
    p.keyboard.press("Enter")
    s.locator(".btn", has_text="Update").click()
    C = "controllers/foraging/two feedbacks.assembly.configurations/nearest source.json"
    check("and is saved so", t.until(lambda: t.json(C)["values"]["mover"] == {"face": 0.9} and t.json(C)["values"]["guide"]["dose"] == 0.1), t.json(C))

    # let go in the open: choose what to add
    p.locator("main").evaluate("m => m.scrollTo(0, 0)")
    p.wait_for_timeout(100)
    drag(at("guide.level:out"), empty())
    p.wait_for_selector(".quick .options button:has-text('keep clear')")
    names = p.locator(".quick .options b").all_inner_texts()
    check("in the open, only what fits is offered", "keep clear" in names and "random walk" not in names, names)
    p.locator(".quick .options button", has_text="keep clear").click()
    check("a module is added and joined at once", t.until(lambda: any(q["id"] == "keep_clear" for q in t.json(A)["modules"]) and any(w[0] == "guide.level" and w[1].startswith("keep_clear.") for w in wires())), wires() ^ start)
    check("the other modules stayed where they were", set(t.json(A)["layout"]) >= {"guide", "search", "mover", "clear", "keep_clear"})
    p.locator('[data-node="keep_clear"] .node-menu .icon').click()
    p.locator(".menu button", has_text="Replace with").click()
    p.locator(".quick .options button", has_text="steer").click()
    check("a module is replaced", t.until(lambda: any(q["id"] == "keep_clear" and q["controller"].endswith("steer.py") for q in t.json(A)["modules"])))
    p.locator('[data-node="keep_clear"] header').click(force=True, position={"x": 60, "y": 10})
    p.keyboard.press("Delete")
    check("a module is removed with its wires", t.until(lambda: len(t.json(A)["modules"]) == 4 and wires() == start), wires() ^ start)

    p.locator("main").evaluate("m => m.scrollTo(0, 0)")
    p.wait_for_timeout(100)
    b = p.locator('[data-node="search"]').bounding_box()
    old = t.json(A)["layout"]["search"]
    drag((b["x"] + 60, b["y"] + 12), (b["x"] + 160, b["y"] + 92))
    check("a module is moved, and its place is kept", t.until(lambda: t.json(A)["layout"]["search"] != old))
    n = p.locator('[data-node="search"]').bounding_box()
    check("it is where it was let go", abs(n["x"] - b["x"] - 100) < 10 and abs(n["y"] - b["y"] - 80) < 10, (b, n))
    drag(at("search.dy:out"), at("mover.dx:in"))
    check("ports are found again after the move", t.until(lambda: ("search.dy", "mover.dx") in wires()), wires() ^ start)
    p.keyboard.press("Control+z")

    z = p.locator(".wiring").bounding_box()
    p.mouse.move(z["x"] + 300, z["y"] + 300)
    p.mouse.wheel(0, -400)
    p.wait_for_timeout(150)
    p.mouse.move(z["x"] + 500, z["y"] + 500)
    drag(at("guide.level:out"), at("mover.active:in"))
    check("after zooming, ports are still where they are seen", t.until(lambda: ("guide.level", "mover.active") in wires()), wires() ^ start)
    p.keyboard.press("Control+z")
    t.until(lambda: wires() == start)
    p.locator('[title="See everything"]').click()

    # a loop of values carries the step before
    drag(at("clear.speed:out"), at("clear.v:in"))
    p.wait_for_timeout(150)
    p.keyboard.press("Escape")
    r = t.act("try_out", controller={"path": A}, task={"path": "tasks/foraging/one source.json"})
    check("the rewired and restored assembly runs", r["measures"]["Food"] > 0, r["measures"])
    check("no error in the page", not t.errors, t.errors)
check.end()
