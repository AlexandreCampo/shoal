"""Fitness functions and evolution, used as a person would."""

import sys

from page import Page, Report

SHOTS = sys.argv[1] if len(sys.argv) > 1 else None
check = Report()

with Page(8946) as t:
    p = t.page
    shot = lambda n: SHOTS and p.screenshot(path=f"{SHOTS}/{n}.png", full_page=False)
    T, G = "tasks/basic/go to the lamp.json", "controllers/basic/go to the lamp.py"

    # ---------------------------------------------------------------- the task and its fitness function
    t.open(T)
    p.wait_for_selector(".fitness")
    had = list(t.json(T).get("fitness", {}))
    p.locator(".fitness .btn", has_text="Fitness function").click()
    p.locator(".ask input").fill("reach it fast")
    p.locator(".ask .btn.main").click()
    check("a fitness function is written in the task", t.until(lambda: "reach it fast" in t.json(T)["fitness"]))
    s = p.locator(".fitness section").last
    s.locator(".case .num").first.fill("0.9")
    p.keyboard.press("Enter")
    s.locator(".btn", has_text="Case").click()
    t.until(lambda: len(t.json(T)["fitness"]["reach it fast"]["cases"]) == 2)
    s.locator(".case").nth(1).locator("select").nth(1).select_option("min")
    s.locator(".case .num").nth(1).fill("0.05")
    p.keyboard.press("Enter")
    want = [{"measure": "Robots at the lamp (share)", "aim": "max", "enough": 0.9}, {"measure": "Time against the wall (share)", "aim": "min", "enough": 0.05}]
    check("with its cases", t.until(lambda: t.json(T)["fitness"]["reach it fast"]["cases"] == want), t.json(T)["fitness"])
    t.until(lambda: "go to the lamp" in p.locator(".try .picker").first.inner_text())
    s.locator(".btn", has_text="Test").click()
    check("it is tested on a controller", t.until(lambda: "success in 30 of 30 trials" in s.inner_text(), 15), s.inner_text())
    shot("fitness")
    s.locator("header .icon").click()
    p.locator(".menu button", has_text="Rename").click()
    p.locator(".ask input").fill("reach the lamp fast")
    p.locator(".ask .btn.main").click()
    check("and renamed", t.until(lambda: list(t.json(T)["fitness"])[-1] == "reach the lamp fast"))
    check("friction and wheels are parameters of every task", p.locator(".settings details").count() == 1)
    p.locator(".settings details summary").click()
    f = p.locator(".settings details .param", has_text="friction").locator(".num")
    check("with their usual values", f.input_value() == "0.4")

    # ---------------------------------------------------------------- an evolution, from the controller
    t.open(G)
    p.wait_for_selector(".param")
    p.locator(".param", has_text="gain").locator(".num").fill("0.5")
    p.keyboard.press("Enter")
    p.locator(".param", has_text="bright").locator(".num").fill("0.4")
    p.keyboard.press("Enter")
    p.locator(".settings .btn", has_text="Save as").click()
    p.locator(".ask input").fill("poor")
    p.locator(".ask .btn.main").click()
    t.until(lambda: p.locator(".item.config.at", has_text="poor").count() == 1)
    p.locator(".btn", has_text="Evolve").click()
    p.locator(".ask input").fill("lamp evolution")
    p.locator(".ask .btn.main").click()
    p.wait_for_selector("h1:has-text('lamp evolution')")
    E = "experiments/lamp evolution/experiment.json"
    check("an evolution of this controller and configuration", t.json(E)["controller"] == {"path": G, "configuration": "poor"} and t.json(E)["kind"] == "evolution", t.json(E))
    if not t.json(E)["task"]:
        p.locator(".setup .picker").nth(1).click()
        p.locator(".options button", has_text="go to the lamp").first.click()
    p.locator(".picker", has_text="fitness function").click()
    p.locator(".options button", has_text="reach the lamp fast").click()
    check("its cases are shown", t.until(lambda: "at least 0.9" in p.locator(".cases").inner_text()))
    for n in ("gain", "bright"):
        p.locator(".batch-plan .btn", has_text="Parameter").click()
        p.locator(".options button", has_text=n).first.click()
        t.until(lambda: n in t.json(E)["evolve"].get("parameters", {}))
    check("what may change", t.json(E)["evolve"] == {"parameters": {"gain": [0.1, 2], "bright": [0.3, 1]}}, t.json(E)["evolve"])
    for k, v in (("Controllers", "30"), ("Generations", "15"), ("Trials each", "3"), ("Independent runs", "2")):
        p.locator(".batch-want .fields label", has_text=k).locator(".num").fill(v)
        p.keyboard.press("Enter")
    check("the plan is counted", t.until(lambda: "1,350 trials" in p.locator(".batch-want .facts").inner_text()), p.locator(".batch-want").inner_text())
    p.locator(".batch-want .btn", has_text="Evolve").click()
    check("it runs, and every run is tested", t.until(lambda: p.locator(".runs tbody tr").count() == 2 and not p.locator(".job").count(), 60), p.locator(".results").all_inner_texts())
    row = p.locator(".runs tbody tr").first.inner_text()
    check("the evolved controller succeeds where it did not", t.act("results", path="experiments/lamp evolution")["runs"][0]["successes"] >= 25 and t.act("results", path="experiments/lamp evolution")["runs"][0]["before"] <= 5, row)
    check("the curve is drawn", t.until(lambda: p.locator(".figure img").count() == 1))
    p.locator(".runs .btn", has_text="Watch").first.click()
    p.wait_for_selector(".results .player")
    p.wait_for_timeout(900)
    shot("evolution")
    p.locator(".runs .btn", has_text="Keep").first.click()
    p.locator(".ask input").fill("evolved")
    p.locator(".ask .btn.main").click()
    C = "controllers/basic/go to the lamp.configurations/evolved.json"
    check("it is kept as a configuration of its controller", t.until(lambda: set(t.json(C)["values"]) == {"gain", "bright"} and "run 1" in t.json(C)["description"]))
    r = t.act("score", controller={"path": G, "configuration": "evolved"}, task={"path": T}, fitness="reach the lamp fast")
    check("and works as tested", r["conditions"][0]["successes"] >= 25, r)
    check("no error in the page", not t.errors, t.errors)
check.end()
