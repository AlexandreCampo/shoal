"""Folding: senses and ports that go together are added, wired and removed at once. And saving: a refresh loses nothing."""

import json

from page import Page, Report

check = Report()

with Page(8948) as t:
    p = t.page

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

    # what goes together is added, wired and removed at once
    F = "controllers/basic/folded.assembly.json"
    steer = "controllers/foraging/modules/steer.py"
    t.act("write", path=F, new=True, text=json.dumps({"outputs": [{"name": "speed", "type": "motor"}, {"name": "turn", "type": "motor"}], "modules": [{"id": "mover", "controller": steer}], "wires": []}))
    t.open(F)
    p.wait_for_selector('[data-port="mover.dx+dy:in"]')
    p.wait_for_timeout(400)
    wires = lambda: {(w["from"], w["to"]) for w in t.json(F)["wires"]}
    add = lambda: p.locator('[data-node="sensor"] button', has_text="sense").last.click()
    add()
    p.wait_for_selector(".senses .options")
    c, z = p.locator(".pop-card").bounding_box(), p.locator(".wiring").bounding_box()
    check("the list of senses is seen whole", c["x"] >= z["x"] and c["y"] >= z["y"] and c["x"] + c["width"] <= z["x"] + z["width"] and c["y"] + c["height"] <= z["y"] + z["height"], (c, z))
    p.locator(".senses .together button", has_text="prox 0–7").click()
    check("the canvas does not scroll", p.locator(".wiring").evaluate("e => [e.scrollLeft, e.scrollTop]") == [0, 0])
    check("the eight proximity senses are added at once, on one line", t.until(lambda: p.locator('[data-node="sensor"] .port').count() == 1), p.locator('[data-node="sensor"]').inner_text())
    check("and saved, though not wired yet", t.until(lambda: t.json(F).get("senses") == [f"prox{k}" for k in range(8)]), t.json(F))
    p.locator('[data-node="sensor"] [aria-label="Unfold prox 0–7"]').click()
    check("and unfold", t.until(lambda: p.locator('[data-node="sensor"] .port').count() == 9))
    p.locator('[data-node="sensor"] [aria-label="Fold prox 0–7"]').click()
    add()
    p.locator('.senses [aria-label="Unfold prox 0–7"]').count() and check("what is there is not offered again", False)
    p.locator(".senses .together", has_text="lamp").first.locator("button").last.click()
    p.wait_for_selector('[data-port="sensor.light_ux+light_uy:out"]')
    p.wait_for_timeout(150)
    pair = {("sensor.light_ux", "mover.dx"), ("sensor.light_uy", "mover.dy")}
    drag(at("sensor.light_ux+light_uy:out"), at("mover.dx+dy:in"))
    check("one drag joins x to x and y to y", t.until(lambda: wires() == pair), wires())
    check("drawn as one wire", p.locator(".wire.cable").count() == 1 and p.locator(".wire").count() == 1)
    p.locator(".panel .num").first.fill("2")
    p.keyboard.press("Enter")
    check("a gain holds for both", t.until(lambda: [w.get("gain") for w in t.json(F)["wires"]] == [2, 2]), t.json(F)["wires"])
    p.locator(".wiring").focus()
    p.keyboard.press("Delete")
    check("Delete removes both", t.until(lambda: wires() == set()), wires())
    p.keyboard.press("Control+z")
    check("and one undo brings both back", t.until(lambda: wires() == pair), wires())
    drag(at("sensor.light_ux+light_uy:out"), at("mover.active:in"))
    p.wait_for_timeout(200)
    check("two values do not switch a module", wires() == pair)
    p.keyboard.press("Escape")
    p.locator('[data-node="sensor"] [aria-label="Unfold lamp"]').click()
    p.locator('[data-node="mover"] [aria-label^="Unfold"]').first.click()
    p.wait_for_selector('[data-port="mover.dy:in"]')
    p.wait_for_timeout(150)
    drag(at("mover.dy:in"), empty())
    check("unfolded, one of them is changed alone", t.until(lambda: wires() == {("sensor.light_ux", "mover.dx")}), wires())

    # a refresh right after a change
    p.keyboard.press("Control+z")
    p.reload()
    p.wait_for_selector('[data-port="mover.dx+dy:in"]')
    check("a refresh right after a change loses nothing", t.until(lambda: wires() == pair) and p.locator(".wire").count() > 0 and p.locator('[data-port="sensor.prox0+prox1+prox2+prox3+prox4+prox5+prox6+prox7:out"]').count() == 1, wires())
    p.locator('[data-node="sensor"] [aria-label="Remove prox 0–7"]').click(force=True)
    check("a sense not wired is taken off", t.until(lambda: not t.json(F).get("senses")) and wires() == pair, t.json(F))
    check("no error in the page", not t.errors, t.errors)
check.end()
