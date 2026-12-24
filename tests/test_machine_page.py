"""Gates on wires, and a regulator that is a state machine, with a real mouse. Every gesture is checked in the file on the disk."""

import json

from page import Page, Report

A = "controllers/foraging/two feedbacks.assembly.json"
check = Report()

with Page(8953, height=1300) as t:
    p = t.page
    t.open(A)
    p.wait_for_selector('[data-node="guide"]')
    p.wait_for_timeout(400)
    reg = lambda: t.json(A)["regulators"][0]
    gated = lambda: {(w["from"], w["to"]): w["gate"] for w in t.json(A)["wires"] if w.get("gate")}
    notes = lambda: " ".join(p.locator(".note").all_inner_texts())
    plain = [w for w in t.json(A)["wires"]]

    def at(port):
        b = p.locator(f'[data-port="{port}"] i').bounding_box()
        return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2

    def drag(a, b, seen=None):
        p.mouse.move(*a)
        p.mouse.down()
        p.mouse.move(a[0] + 6, a[1] + 3)
        p.wait_for_timeout(60)
        if seen:
            seen()
        p.mouse.move(*(b() if callable(b) else b), steps=8)
        p.wait_for_timeout(40)
        p.mouse.up()
        p.wait_for_timeout(150)

    def answer(text=None):
        p.wait_for_selector(".ask")
        if text:
            p.locator(".ask input").fill(text)
        p.locator(".ask .btn.main").click()
        p.wait_for_timeout(150)

    # ------------------------------------------------ a gate on a wire
    p.get_by_role("button", name="Regulator", exact=True).click()
    p.locator(".kinds button", has_text="State machine").click()
    check("a state machine is added", t.until(lambda: reg() == {"id": "regulator", "reads": [], "states": {"start": []}, "switches": {}}), reg())
    p.wait_for_selector('[data-port="regulator.+:out"]')
    p.wait_for_timeout(300)
    check("no gate is shown at rest", p.locator(".port.gate").count() == 0)
    during = []
    drag(at("regulator.+:out"), lambda: at("gate.search_dy.active:in"), lambda: during.extend(p.evaluate("[...document.querySelectorAll('.port.gate')].map((e) => e.dataset.port)")))
    check("every wire can be taken while a control is held", len(during) >= 6 and "gate.search_dy.active:in" in during, during)
    check("a wire is controlled, and lets everything pass at first", t.until(lambda: list(gated().values()) == ["search_dy"] and reg()["switches"] == {"gate.search_dy": {"gains": {"start": 1}}}), (gated(), t.json(A).get("regulators")))
    check("its gate stays on the wire, and is named by it", p.locator(".port.gate").count() == 1 and p.locator('[data-port="regulator.gate.search_dy:out"]').inner_text().strip().startswith("search · dy → "), p.locator('[data-node="regulator"]').inner_text())
    check("the document has no problem", t.act("read", path=A)["problems"] == [], t.act("read", path=A)["problems"])
    drag(at("gate.search_dy.active:in"), lambda: at("clear.active:in"))
    check("moved to a module, the control leaves the wire", t.until(lambda: gated() == {} and list(reg()["switches"]) == ["clear"]), (gated(), reg()))
    p.keyboard.press("Control+z")
    check("undo", t.until(lambda: list(gated().values()) == ["search_dy"] and list(reg()["switches"]) == ["gate.search_dy"]), reg())
    p.evaluate("document.querySelector('.wire:not(.switch):not(.read) [data-wire^=\"search.dy>\"]').dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, clientX: -5000, clientY: -5000 }))")
    p.wait_for_selector(".cut")
    check("the wire says who controls it", "that the regulator regulator gives" in p.locator(".panel").inner_text().replace("\n", " "), p.locator(".panel").inner_text())
    p.keyboard.press("Delete")
    check("a wire removed takes its control along", t.until(lambda: gated() == {} and reg()["switches"] == {}), reg())
    p.keyboard.press("Control+z")
    t.until(lambda: len(gated()) == 1)

    # ------------------------------------------------ states
    b = p.locator('[data-node="regulator"]').bounding_box()
    p.mouse.click(b["x"] + 60, b["y"] + 14)
    p.wait_for_selector(".machine")
    p.get_by_role("button", name="State", exact=True).click()
    answer("quiet")
    check("a state is added, where nothing passes", t.until(lambda: list(reg()["states"]) == ["start", "quiet"] and reg()["switches"]["gate.search_dy"]["gains"] == {"start": 1}), reg())
    p.get_by_role("button", name="Actions for the state start").click()
    p.locator(".menu button", has_text="Rename").click()
    answer("open")
    check("a state is renamed everywhere", t.until(lambda: list(reg()["states"]) == ["open", "quiet"] and reg()["switches"]["gate.search_dy"]["gains"] == {"open": 1}), reg())
    p.get_by_label("Gain of search · dy → mover in state quiet").fill("0.25")
    p.keyboard.press("Enter")
    check("a gain is written", t.until(lambda: reg()["switches"]["gate.search_dy"]["gains"] == {"open": 1, "quiet": 0.25}), reg())
    drag(at("guide.level:out"), at("regulator.+:in"))
    t.until(lambda: reg()["reads"] == ["guide.level"])
    p.get_by_role("button", name="Number", exact=True).click()
    answer("limit")
    p.get_by_role("button", name="Add a transition from open").click()
    check("a transition without a condition is not in the document", reg()["states"]["open"] == [])
    p.locator(".when textarea").first.click()
    p.locator(".words .tag button", has_text="guide.level").dispatch_event("pointerdown")
    p.keyboard.type(" > ")
    p.locator(".words .tag button", has_text="limit").dispatch_event("pointerdown")
    p.keyboard.press("Tab")
    check("a condition is written with clicks and keys", t.until(lambda: reg()["states"]["open"] == [{"to": "quiet", "when": "guide.level > limit"}] and reg()["parameters"] == {"limit": 0.5}), reg())
    p.get_by_role("button", name="Add a transition from quiet").click()
    p.locator(".when textarea").nth(1).fill("time_in_state > 2 or sensor.light > 0.9")
    p.keyboard.press("Tab")
    check("a signal typed in a condition is wired on the canvas", t.until(lambda: len(reg()["states"]["quiet"]) == 1) and p.wait_for_selector('[data-port="regulator.sensor.light:in"]') is not None)
    check("the document has no problem either", t.act("read", path=A)["problems"] == [], t.act("read", path=A)["problems"])
    check("the number is a parameter of the assembly", t.act("read", path=A)["info"]["parameters"].get("regulator.limit") == {"value": 0.5})

    p.evaluate("document.querySelector('[data-wire=\"guide.level>regulator.guide.level\"]').dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, clientX: -5000, clientY: -5000 }))")
    p.wait_for_selector('[data-handle="from"]')
    p.locator(".wiring").focus()
    p.keyboard.press("Delete")
    p.wait_for_timeout(150)
    check("a signal used in a condition is not removed, and it is said where", "guide.level is used in regulator, from open to quiet" in notes() and "guide.level" in reg()["reads"], notes())
    h = p.locator('[data-handle="from"]').bounding_box()
    drag((h["x"] + 7, h["y"] + 7), at("guide.mark:out"))
    check("another signal put in its place changes the condition", t.until(lambda: reg()["states"]["open"][0]["when"] == "guide.mark > limit"), reg())
    p.get_by_label("Remove the number limit").click()
    p.wait_for_timeout(100)
    check("a number in use is not removed", "limit is used in a condition" in notes() and "limit" in reg()["parameters"], notes())

    before = reg()
    p.locator('[data-node="regulator"] .node-menu button').first.click()
    p.locator(".menu button", has_text="Make it a neural network").click()
    answer()
    check("it can become a network, with the same signals and controls", t.until(lambda: "states" not in reg() and reg()["switches"] == {"gate.search_dy": {"bias": 1, "weights": {}}} and "guide.mark" in reg()["reads"]), reg())
    p.locator(".wiring").focus()
    p.keyboard.press("Control+z")
    check("and undo brings the states back", t.until(lambda: reg() == before), reg())

    p.locator('[data-node="regulator"] .node-menu button').first.click()
    p.locator(".menu button", has_text="Remove").click()
    check("without its regulator the wires are as they were", t.until(lambda: "regulators" not in t.json(A) and t.json(A)["wires"] == plain), t.json(A)["wires"])
    check("no error on the page", not t.errors, t.errors)
check.end()
