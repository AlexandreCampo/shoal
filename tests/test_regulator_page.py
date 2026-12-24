"""A regulator on the canvas, with a real mouse: every gesture is checked in the file on the disk."""

import json
import sys

from page import Page, Report

A = "controllers/foraging/two feedbacks.assembly.json"
SHOTS = sys.argv[1] if len(sys.argv) > 1 else None
check = Report()

with Page(8951, height=1200) as t:
    p = t.page
    t.open(A)
    p.wait_for_selector('[data-node="guide"]')
    p.wait_for_timeout(400)
    reg = lambda k=0: t.json(A)["regulators"][k]
    weights = lambda s: reg()["switches"][s]["weights"]
    wires = lambda: {(w["from"], w["to"]) for w in t.json(A)["wires"]}
    notes = lambda: " ".join(p.locator(".note").all_inner_texts())

    def at(port):
        b = p.locator(f'[data-port="{port}"] i').bounding_box()
        return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2

    def box(node):
        b = p.locator(f'[data-node="{node}"]').bounding_box()
        return b["x"] + b["width"] * 0.5, b["y"] + b["height"] - 6

    def drag(a, b):
        p.mouse.move(*a)
        p.mouse.down()
        p.mouse.move(a[0] + 6, a[1] + 3)
        p.mouse.move(*(b() if callable(b) else b), steps=8)
        p.wait_for_timeout(40)
        p.mouse.up()
        p.wait_for_timeout(120)

    def empty():
        b = p.locator(".wiring").bounding_box()
        return b["x"] + b["width"] * 0.6, b["y"] + b["height"] - 30

    def weigh(signal, column, x):
        p.get_by_label(f"Weight of {signal} for {column}", exact=True).fill(str(x))
        p.keyboard.press("Enter")

    start = wires()
    p.get_by_role("button", name="Regulator", exact=True).click()
    p.locator(".kinds button", has_text="Neural network").click()
    check("a regulator is added by its button", t.until(lambda: reg()["id"] == "regulator") and wires() == start)
    p.wait_for_selector('[data-port="regulator.+:in"]')
    p.wait_for_timeout(300)
    drag(at("guide.level:out"), at("regulator.+:in"))
    check("a signal is dragged to it", t.until(lambda: reg()["reads"] == ["guide.level"]), reg())
    drag(at("regulator.+:out"), at("mover.active:in"))
    check("a switch of what it reads from is refused only when it closes a loop", t.until(lambda: list(reg()["switches"]) == ["mover"]), reg())
    check("a new switch leaves the module on", reg()["switches"]["mover"] == {"bias": 1, "weights": {}} and wires() == start, reg())
    weigh("guide · level", "mover", -3)
    check("a weight is written by name", t.until(lambda: weights("mover") == {"guide.level": -3}), reg())

    drag(at("mover.active:in"), at("clear.active:in"))
    check("the end of a switch moved to another module keeps the weights", t.until(lambda: list(reg()["switches"]) == ["clear"] and weights("clear") == {"guide.level": -3}), reg())
    p.keyboard.press("Control+z")
    check("undo", t.until(lambda: list(reg()["switches"]) == ["mover"] and weights("mover") == {"guide.level": -3}), reg())
    drag(at("regulator.+:out"), box("clear"))
    check("let go anywhere on a module, a switch takes the whole module", t.until(lambda: list(reg()["switches"]) == ["mover", "clear"]), reg())
    drag(at("regulator.+:out"), box("search"))
    check("a module already switched by a wire is refused, and it is said why", t.until(lambda: "switched by something else" in notes()) and len(reg()["switches"]) == 2, notes())

    a = at("regulator.+:out")
    check("the diamonds of single outputs are hidden", p.locator('[data-port="clear.turn.active:in"]').count() == 0)
    drag(a, lambda: at("clear.turn.active:in"))
    check("one output can be switched alone", t.until(lambda: list(reg()["switches"]) == ["mover", "clear", "clear.turn"]), reg())
    check("then its diamond stays", p.locator('[data-port="clear.turn.active:in"]').count() == 1 and p.locator('[data-port="clear.speed.active:in"]').count() == 0)

    # switches are at the top right, and their wires come from above, around the modules
    def corner(node):
        b, i = p.locator(f'[data-node="{node}"]').bounding_box(), p.locator(f'[data-port="{node}.active:in"] i').bounding_box()
        return b["x"] + b["width"] - i["x"] - i["width"] / 2, i["y"] + i["height"] / 2 - b["y"]
    places = {n: corner(n) for n in ("mover", "clear", "search")}
    check("the switch of a module is on its top edge, at the right", all(5 < x < 25 and abs(y) < 3 for x, y in places.values()), places)
    BEHIND = """() => [...document.querySelectorAll('.wire.switch .hit')].filter((w) => w.dataset.wire.split('>')[1].split('.').length === 2).flatMap((w) => {
        const m = w.getScreenCTM(), n = w.getTotalLength(), boxes = [...document.querySelectorAll('.node')];
        return boxes.filter((e) => { const r = e.getBoundingClientRect(); for (let q = 4; q < n - 4; q += 2) { const s = w.getPointAtLength(q).matrixTransform(m); if (s.x > r.left + 3 && s.x < r.right - 3 && s.y > r.top + 3 && s.y < r.bottom - 3) return true; } return false; }).map((e) => w.dataset.wire + ' behind ' + e.dataset.node); })"""
    shown = p.evaluate("[...document.querySelectorAll('.wire.switch .hit')].map((w) => w.dataset.wire).filter((w) => w.split('>')[1].split('.').length === 2)")
    seen, spots, z = {}, set(), p.locator(".wiring").bounding_box()
    for k, (u, v) in enumerate(((0.15, 0.19), (0.5, 0.19), (0.62, 0.65), (0.85, 0.9), (0.4, 0.8), (0.1, 0.95))):
        b = p.locator('[data-node="regulator"]').bounding_box()
        p.mouse.move(b["x"] + 40, b["y"] + b["height"] - 3)  # its lower edge: free of ports
        p.mouse.down()
        p.mouse.move(z["x"] + u * z["width"], z["y"] + v * z["height"], steps=4)
        p.mouse.up()
        p.wait_for_timeout(350)
        spots.add(json.dumps(t.json(A)["layout"]["regulator"]))
        bad = p.evaluate(BEHIND)
        if bad:
            seen[u, v] = bad
        if SHOTS:
            p.locator(".wiring").screenshot(path=f"{SHOTS}/switches{k}.png")
    check("their wires never pass behind a module, wherever the regulator is", len(shown) == 3 and len(spots) >= 5 and not seen, (shown, spots, seen))
    for _ in range(6):
        p.keyboard.press("Control+z")
    p.wait_for_timeout(100)

    # the source of a signal is replaced: click its wire near the middle, drag the first end
    p.evaluate("document.querySelector('[data-wire=\"guide.level>regulator.guide.level\"]').dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, clientX: -5000, clientY: -5000 }))")
    p.wait_for_selector('[data-handle="from"]')
    check("a wire of the regulator opens its weights, with its line marked", p.locator(".weights-of tr.near").inner_text().startswith("guide · level"))
    h = p.locator('[data-handle="from"]').bounding_box()
    drag((h["x"] + 7, h["y"] + 7), at("guide.mark:out"))
    check("a signal that takes the place of another takes its weights", t.until(lambda: reg()["reads"] == ["guide.mark"] and weights("mover") == {"guide.mark": -3}), reg())

    drag(at("clear.speed:out"), at("regulator.+:in"))
    check("a signal that waits for the regulator is read one step later, and it is said", t.until(lambda: reg()["reads"] == ["guide.mark", "clear.speed"] and reg()["delayed"] == ["clear.speed"]) and "one step before" in notes(), (reg(), notes()))
    p.get_by_label("Read clear · speed one step later").first.click()
    p.wait_for_timeout(150)
    check("the delay that breaks a loop cannot be taken away", "closes a loop" in notes() and reg()["delayed"] == ["clear.speed"], notes())
    p.get_by_label("Read guide · mark one step later").first.click()
    check("any signal can be read one step later", t.until(lambda: reg()["delayed"] == ["clear.speed", "guide.mark"]), reg())
    p.get_by_label("Read guide · mark one step later").first.click()
    t.until(lambda: reg()["delayed"] == ["clear.speed"])
    p.keyboard.press("Escape")
    p.mouse.click(*empty())
    p.evaluate("document.querySelector('[data-wire=\"clear.speed>regulator.clear.speed\"]').dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, clientX: -5000, clientY: -5000 }))")
    p.wait_for_selector(".cut")
    p.keyboard.press("Delete")
    check("without this signal nothing is delayed", t.until(lambda: reg()["reads"] == ["guide.mark"] and "delayed" not in reg()), reg())
    drag(at("regulator.+:in"), empty())
    p.wait_for_selector(".quick")
    p.locator(".quick .senses button", has_text="prox 0–7").first.click()
    eight = [f"sensor.prox{k}" for k in range(8)]
    check("senses are chosen from the list, eight at once", t.until(lambda: reg()["reads"] == ["guide.mark", *eight]), reg())
    check("and drawn as one wire", p.locator(".wire.cable.read").count() == 1)

    p.get_by_role("button", name="Neuron", exact=True).click()
    t.until(lambda: "h1" in reg()["neurons"])
    weigh("prox0", "h1", 2)
    t.until(lambda: reg()["neurons"]["h1"]["weights"] == {"sensor.prox0": 2})
    weigh("h1", "clear", -1.5)
    check("a neuron between signals and switches", t.until(lambda: reg()["neurons"]["h1"]["weights"] == {"sensor.prox0": 2} and weights("clear") == {"h1": -1.5}), reg())
    check("the document has no problem", t.act("read", path=A)["problems"] == [], t.act("read", path=A)["problems"])
    p.get_by_label("Slope of clear", exact=True).fill("3")
    check("the slope of its response goes from gentle to on/off", t.until(lambda: reg()["switches"]["clear"].get("slope") == 8 and reg()["switches"]["clear"]["activation"] == "sigmoid"), reg())
    p.get_by_label("Response of mover").select_option("relu")
    check("or it is a ReLU, without a slope", t.until(lambda: reg()["switches"]["mover"]["activation"] == "relu") and p.get_by_label("Slope of mover", exact=True).count() == 0, reg())
    p.get_by_label("Slope of clear", exact=True).fill("6")
    check("the steepest is on/off", t.until(lambda: reg()["switches"]["clear"]["activation"] == "on/off" and "slope" not in reg()["switches"]["clear"]), reg())
    number = p.get_by_label("Slope of clear, as a number")
    slope = lambda: (reg()["switches"]["clear"]["activation"], reg()["switches"]["clear"].get("slope"))
    typed = lambda x: (number.fill(x), p.keyboard.press("Enter"))
    typed("5.5")
    check("any slope can be typed, also from on/off", t.until(lambda: slope() == ("sigmoid", 5.5)) and number.input_value() == "5.5" and p.get_by_label("Slope of clear", exact=True).input_value() in ("2", "3"), reg())
    typed("0,3")
    check("below the first stop too", t.until(lambda: slope() == ("sigmoid", 0.3)), slope())
    if len(sys.argv) > 1:
        p.locator(".panel.regulator").screenshot(path=f"{sys.argv[1]}/slope.png")
    for x in ("0", "-2", "5000"):
        typed(x)
        p.wait_for_timeout(350)
    check("not 0, a negative number or more than 1000", slope() == ("sigmoid", 0.3) and number.input_value() == "0.3", slope())
    curve = lambda: (lambda s: ([tuple(map(float, q.split(","))) for q in s.locator("path.g").get_attribute("d")[1:].split(" L")], s.locator("title").text_content()))(p.locator("tr.curves td", has=p.locator("svg")).nth(1).locator("svg"))
    half = lambda: next((x for (x, y), (_, z) in zip(curve()[0], curve()[0][1:]) if (y - 21.5) * (z - 21.5) <= 0), None)
    typed("20")
    bias = p.get_by_label("Bias of clear", exact=True)
    places = []
    for b in ("1", "0", "-0.75"):
        bias.fill(b)
        p.keyboard.press("Enter")
        t.until(lambda: reg()["switches"]["clear"]["bias"] == float(b))
        places.append(half())
    check("the bias slides the curve", all(q is not None for q in places) and all(abs(q - x) < 1 for q, x in zip(places, (12, 36, 54))), places)
    check("and the curve says where it is half open", "Half open where h1 = -0.5." in curve()[1] or "Half open where h1 = −0.5." in curve()[1], curve()[1])
    def pressed(field, start, keys):
        field.fill(start)
        p.keyboard.press("Enter")
        seen = []
        for k in keys:
            field.press(k)
            seen.append(float(field.input_value()))
        return seen
    down, up = "ArrowDown", "ArrowUp"
    check("the down key crosses 0 on a bias, and the up key comes back", pressed(bias, "0.2", [down] * 4 + [up] * 3) == [0.1, 0, -0.1, -0.2, -0.1, 0, 0.1])
    check("also from a number between two steps, and faster with Shift", pressed(bias, "0.25", [down] * 4 + ["Shift+ArrowDown"]) == [0.15, 0.05, -0.05, -0.15, -1.15])
    check("the same on a weight", pressed(p.get_by_label("Weight of h1 for clear", exact=True), "0.1", [down] * 3) == [0, -0.1, -0.2])
    dose = p.locator('input.num[id$="-guide.dose"]')
    check("and on a parameter without a range", pressed(dose, "0.003", [down] * 5 + [up]) == [0.002, 0.001, 0, -0.001, -0.002, -0.001], dose.input_value())
    check("a slope stays above 0", (lambda q: min(q) > 0 and q == sorted(q, reverse=True) and t.until(lambda: slope() == ("sigmoid", q[-1])))(pressed(number, "0.3", [down] * 25)), slope())
    weigh("h1", "clear", -1.5)
    bias.fill("1")
    p.keyboard.press("Enter")
    p.get_by_label("Slope of clear", exact=True).fill("6")
    check("and the slider still goes to on/off", t.until(lambda: slope() == ("on/off", None)) and number.input_value() == "", slope())
    p.get_by_role("button", name="Memory", exact=True).click()
    p.get_by_label("Memory of h1 in h1").fill("0.4")
    p.keyboard.press("Enter")
    check("a neuron is given a memory", t.until(lambda: reg()["neurons"]["h1"]["memory"] == {"h1": 0.4}), reg())
    p.locator(".weights-of th button.link", has_text="h1").click()
    p.locator(".ask input").fill("near")
    p.locator(".ask .btn.main").click()
    check("a neuron renamed keeps its weights and its memory", t.until(lambda: list(reg()["neurons"]) == ["near"] and reg()["neurons"]["near"]["memory"] == {"near": 0.4} and weights("clear") == {"near": -1.5}), reg())
    p.keyboard.press("Escape")
    check("it still has no problem", t.act("read", path=A)["problems"] == [], t.act("read", path=A)["problems"])
    before = reg()

    p.locator('[data-node="guide"] .node-menu button').first.click()
    p.locator(".menu button", has_text="Rename").click()
    p.locator(".ask input").fill("leader")
    p.locator(".ask .btn.main").click()
    check("a module renamed keeps its place in the regulator", t.until(lambda: reg()["reads"][0] == "leader.mark" and weights("mover") == {"leader.mark": -3}), reg())
    p.locator('[data-node="regulator"] .node-menu button').first.click()
    p.locator(".menu button", has_text="Remove").click()
    check("a regulator can be removed", t.until(lambda: not t.json(A).get("regulators")))
    p.locator(".note button", has_text="Undo").last.click()
    check("and brought back, weights included", t.until(lambda: reg()["neurons"] == before["neurons"] and weights("clear") == {"near": -1.5}))
    b = p.locator('[data-node="regulator"]').bounding_box()
    p.mouse.click(b["x"] + 60, b["y"] + 14)
    p.get_by_label("Remove the neuron near").click()
    check("a neuron removed takes its weights along", t.until(lambda: "neurons" not in reg() and weights("clear") == {}), reg())

    p.reload()
    p.wait_for_selector('[data-node="regulator"]')
    check("it is there after a refresh", p.locator(".wire.cable.read").count() == 1 and p.locator('[data-port="regulator.mover:out"]').count() == 1)
    t.act("write", path="experiments/evolve it", text='{"kind": "evolution", "controller": {"path": "' + A + '"}, "evolve": {}}')
    t.open("experiments/evolve it")
    p.get_by_text("the weights of regulator, and of the wires to switches").click()
    check("evolution can change its weights", t.until(lambda: t.json("experiments/evolve it/experiment.json")["evolve"] == {"switches": True}))
    check("no error on the page", not t.errors, t.errors)
check.end()
