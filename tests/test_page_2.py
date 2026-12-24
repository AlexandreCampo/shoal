"""Networks, models and new documents, used as a person would: each result is checked on the disk or in the server's answers."""

import sys

from page import Page, Report

SHOTS = sys.argv[1] if len(sys.argv) > 1 else None
check = Report()

with Page(8944) as t:
    p = t.page
    shot = lambda n: SHOTS and p.screenshot(path=f"{SHOTS}/{n}.png")
    text = lambda path: (t.root / path).read_text()

    # ---------------------------------------------------------------- a network
    N = "controllers/basic/go to the lamp.network.json"
    t.open(N)
    p.wait_for_selector(".teach")
    p.locator(".teach .picker").nth(0).click()
    p.locator(".options button", has_text="go to the lamp").first.click()
    p.locator(".teach .picker").nth(1).click()
    p.locator(".options button", has_text="go to the lamp").first.click()
    p.locator(".teach .row .num").nth(0).fill("4")
    p.keyboard.press("Enter")
    p.locator(".teach .btn.main").click()
    check("a network is taught", t.until(lambda: "training" in t.json(N), 40))
    error = t.json(N)["training"]["error"]
    check("and learns", error < 0.15, error)
    r = t.act("try_out", controller={"path": N}, task={"path": "tasks/basic/go to the lamp.json"})["measures"]
    check("it goes to the lamp", r["Robots at the lamp (share)"] > 0.6, r)
    p.wait_for_selector(".network .plus")
    p.locator(".network .pick").first.click()
    b = p.locator(".weights .num").first
    b.fill("0.123")
    p.keyboard.press("Enter")
    check("a weight is set by hand", t.until(lambda: t.json(N)["weights"]["layers"][0][0]["bias"] == 0.123))
    shot("network")

    # ---------------------------------------------------------------- a model
    M = "models/foraging/traffic on a trail"
    t.open(M)
    p.wait_for_selector(".figure img")
    p.locator(".segments button", has_text="Both").click()
    area = p.locator(".editor textarea")
    area.click()
    p.keyboard.press("Control+End")
    p.keyboard.type("Each robot therefore brings\n\\[ q = \\frac{Q}{N} \\]\n")
    check("an equation is read while it is typed", t.until(lambda: "q" in (t.act("read", path=M)["info"] or {}).get("outputs", [])))
    check("and drawn", t.until(lambda: p.locator(".equation math").count() == 6), p.locator(".equation math").count())
    p.keyboard.type("\\[ z = \\frac{Q}{k} \\]\n")
    check("a symbol without value is asked for", t.until(lambda: "No value yet for k" in p.locator(".side").inner_text()))
    k = p.locator(".define", has=p.locator("b", has_text="k")).first
    k.locator(".num").first.fill("2")
    p.keyboard.press("Enter")
    check("its value is kept", t.until(lambda: t.json(M + "/model.json")["parameters"].get("k", {}).get("value") == 2))
    was = p.locator(".figure img").first.get_attribute("src")
    s = p.locator(".param", has_text="Trip time").locator(".num")
    s.fill("200")
    p.keyboard.press("Enter")
    check("figures follow the parameters", t.until(lambda: p.locator(".figure img").first.get_attribute("src") != was))
    shot("model")

    # ---------------------------------------------------------------- a new document of each kind
    t.open("")
    for name, kind in (("Write a controller", "Program"), ("Wire controllers", "Assembly"), ("Set a task", "Task"), ("Run an experiment", "Experiment"), ("Write a model", "Model")):
        p.goto(f"http://127.0.0.1:{t.port}/#")
        p.locator(".begin button", has_text=name).click()
        p.locator(".ask input").fill(f"new {kind.lower()}")
        p.locator(".ask .btn.main").click()
        check(f"new {kind.lower()}", t.until(lambda: kind in p.locator(".title .state").inner_text()) and not p.locator(".problems .btn").count(), p.locator("main").inner_text()[:200])
    p.locator(".top .btn", has_text="Computers").click()
    check("the computers are listed", t.until(lambda: p.locator(".places tr").count() == 2, 20))
    shot("computers")
    check("no error in the page", not t.errors, t.errors)
check.end()
