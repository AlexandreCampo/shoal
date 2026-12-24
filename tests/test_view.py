"""The simulator view: a click takes the nearest robot, the wheel and + and - zoom around the mouse, the middle button moves."""

import math
import sys

from page import Page, Report

check = Report()
W, TASK = "controllers/basic/random walk.py", "tasks/basic/explore.json"

with Page(8958) as t:
    p = t.page
    t.open(W)
    canvas = p.locator(".sheet canvas")
    canvas.wait_for()
    whole = p.locator(".sheet .whole.on")
    mid = lambda: (lambda b: (b["x"] + b["width"] / 2, b["y"] + b["height"] / 2))(canvas.bounding_box())
    p.mouse.move(*mid())
    p.keyboard.press("+")
    check("an empty arena can be zoomed too", t.until(lambda: whole.count() == 1 and whole.inner_text() == "1.3×"), whole.count())
    p.keyboard.press("-")
    check("and comes back whole", t.until(lambda: whole.count() == 0))
    check("the button to fit is always there", p.locator(".sheet .whole").is_visible() and p.locator(".sheet .whole").inner_text() == "")

    p.keyboard.press("Control+Enter")
    p.wait_for_selector(".player")
    p.locator('.player [aria-label="Pause"]').click()
    p.locator('[aria-label="Back to the start"]').click()
    rec = t.act("replay", controller={"path": W}, task={"path": TASK}, seed=1)
    xy = list(zip(rec["x"][0], rec["y"][0]))
    cx, cy, R = rec["arena"]["circle"][:3]
    cam = {"z": 1, "x": cx, "y": cy}  # what the view should look at

    def box():
        b = canvas.bounding_box()
        fit = min((b["width"] - 62) / (2 * R), (b["height"] - 52) / (2 * R))
        return b, fit

    def screen(x, y):
        b, fit = box()
        return b["x"] + b["width"] / 2 + 9 + (x - cam["x"]) * fit * cam["z"], b["y"] + b["height"] / 2 - (y - cam["y"]) * fit * cam["z"]

    def world(px, py):
        b, fit = box()
        return cam["x"] + (px - b["x"] - b["width"] / 2 - 9) / fit / cam["z"], cam["y"] - (py - b["y"] - b["height"] / 2) / fit / cam["z"]

    near = lambda x, y: min(range(len(xy)), key=lambda i: math.dist(xy[i], (x, y)))
    chosen = lambda: (lambda q: int(q.inner_text().split(":")[0].split()[-1]) - 1 if q.count() else None)(p.locator(".legend .picked"))

    def clicked(px, py):
        p.mouse.click(px, py)
        p.wait_for_timeout(60)
        return chosen()

    # ------------------------------------------------------------ the nearest robot, however far
    places = [(cx + 0.92 * R * math.cos(a), cy + 0.92 * R * math.sin(a)) for a in (0.3, 1.6, 2.9, 4.4, 5.5)] + [(cx, cy)]
    far = [math.dist(xy[near(*q)], q) for q in places]
    check("a click takes the nearest robot, even from far", all(clicked(*screen(*q)) == near(*q) for q in places) and max(far) > 0.15, far)
    i = max(range(len(xy)), key=lambda i: min(math.dist(xy[i], q) for k, q in enumerate(xy) if k != i))
    a, b = clicked(*screen(*xy[i])), clicked(*screen(*xy[i]))
    check("a second click on that very robot lets it go", (a, b) == (i, None), (a, b, i))
    other = next(q for q in places if near(*q) != i)
    check("another click takes another one", (clicked(*screen(*xy[i])), clicked(*screen(*other))) == (i, near(*other)))

    # ------------------------------------------------------------ zoom
    speed = lambda: p.locator('.speed [aria-label="Automatic speed"]').inner_text()
    scrolled = lambda: p.evaluate("[scrollY, ...[...document.querySelectorAll('*')].map((e) => e.scrollTop)].filter((v) => v).join()")
    s0, y0 = speed(), scrolled()

    def zoomed(times, px, py):
        x, y = world(px, py)
        cam["z"] *= times
        k, l = world(px, py)
        cam["x"] = min(cx + R, max(cx - R, cam["x"] + x - k))
        cam["y"] = min(cy + R, max(cy - R, cam["y"] + y - l))

    at = screen(*xy[i])
    p.mouse.move(*at)
    for _ in range(5):
        p.mouse.wheel(0, -120)
        zoomed(math.exp(120 / 550), *at)
    check("the wheel zooms in", t.until(lambda: whole.count() == 1 and abs(float(whole.inner_text()[:-1]) - cam["z"]) < 0.06), (whole.count() and whole.inner_text(), cam["z"]))
    check("around the mouse: what is under it stays there", math.dist(screen(*xy[i]), at) < 0.01 and clicked(*at) == i)
    check("the page does not scroll, and the speed stays", scrolled() == y0 and speed() == s0, (y0, scrolled(), s0, speed()))
    corner = lambda: (lambda b: [(b["x"] + b["width"] * u, b["y"] + b["height"] * v) for u, v in ((0.25, 0.3), (0.7, 0.25), (0.3, 0.75), (0.75, 0.7), (0.5, 0.5))])(canvas.bounding_box())
    seen = [(clicked(*q), near(*world(*q))) for q in corner()]
    check("robots are found where they are drawn", all(a == b or a is None for a, b in seen) and sum(a == b for a, b in seen) >= 4, seen)
    for key, times in (("+", 1.25), ("+", 1.25), ("-", 0.8)):
        p.mouse.move(*at)
        p.keyboard.press(key)
        zoomed(times, *at)
    check("+ and - do the same", t.until(lambda: abs(float(whole.inner_text()[:-1]) - cam["z"]) < 0.06) and speed() == s0, (whole.inner_text(), cam["z"]))
    if len(sys.argv) > 1:
        canvas.screenshot(path=f"{sys.argv[1]}/zoomed.png")

    # ------------------------------------------------------------ moving with the middle button
    q0 = mid()
    dx, dy = 60, -45
    before = chosen()
    p.mouse.move(*q0)
    p.mouse.down(button="middle")
    p.mouse.move(q0[0] + dx / 2, q0[1] + dy / 2)
    p.mouse.move(q0[0] + dx, q0[1] + dy)
    check("the hand closes while it moves", canvas.evaluate("e => getComputedStyle(e).cursor") == "grabbing")
    p.mouse.up(button="middle")
    _, fit = box()
    cam["x"], cam["y"] = min(cx + R, max(cx - R, cam["x"] - dx / fit / cam["z"])), min(cy + R, max(cy - R, cam["y"] + dy / fit / cam["z"]))
    check("the middle button does not choose a robot", chosen() == before)
    seen = [(clicked(*q), near(*world(*q))) for q in corner()]
    check("the view has moved with the mouse", all(a == b or a is None for a, b in seen) and sum(a == b for a, b in seen) >= 4, seen)
    p.mouse.move(*mid())
    p.wait_for_timeout(50)
    seen = [(clicked(*q), near(*world(*q))) for q in corner()[:2]]
    check("and stays once the button is up", all(a in (b, None) for a, b in seen), seen)
    for _ in range(400):
        p.mouse.wheel(0, -500)
    check("it stops at 40 times", t.until(lambda: whole.inner_text() == "40×"), whole.inner_text())
    whole.click()
    cam.update(z=1, x=cx, y=cy)
    check("the button shows the whole arena again", t.until(lambda: whole.count() == 0) and all(clicked(*screen(*q)) in (near(*q), None) for q in places))
    p.mouse.move(*mid())
    p.mouse.down(button="middle")
    p.mouse.move(mid()[0] + 40, mid()[1])
    p.mouse.up(button="middle")
    check("the whole arena can be moved too, and put back", t.until(lambda: whole.count() == 1 and whole.inner_text() == "1×") and (p.mouse.wheel(0, 240), t.until(lambda: whole.count() == 0))[1])

    # ------------------------------------------------------------ while it plays
    p.locator('.player [aria-label="Play"]').click()
    p.wait_for_timeout(400)
    check("a robot can be chosen while it plays", clicked(*screen(cx, cy)) is not None and p.locator('.player [aria-label="Pause"]').count() == 1)
    check("no error on the page", not t.errors, t.errors)
check.end()
