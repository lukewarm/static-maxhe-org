"""Step 4 - verify index.html in headless Chrome.

* no console errors / page errors
* the in-browser engine reproduces the Python renders (pixel parity)
* every view + interaction works (hold, arrows, split drag, filters, chart click, sort, blind test, print)
* screenshots for visual QA

usage: python3 pipeline/04_verify.py [out_dir]
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, PIPE, ROOT, hex_to_linear, srgb_to_linear, linear_to_srgb  # noqa: E402
import importlib  # noqa: E402

R = importlib.import_module("02_render")
SHOTS = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "qa"
SHOTS.mkdir(parents=True, exist_ok=True)
URL = (ROOT / "index.html").resolve().as_uri()
COLORS = json.loads((PIPE / "colors.json").read_text())


def canvas_pixels(page, selector):
    url = page.eval_on_selector(selector, "c => c.toDataURL('image/png')")
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")).astype(np.int16)


def python_render(color_hex):
    meta = json.loads((OUT / "app" / "meta.json").read_text())
    base, L, ms, mt = R.load_assets("overcast", meta["bases"]["overcast"]["lightScale"])
    img = R.render(base, L, ms, mt, hex_to_linear(color_hex), hex_to_linear(COLORS["trim"]["hex"]), meta["calibration"])
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.int16)


def main() -> None:
    problems, logs = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        ctx = browser.new_context(viewport={"width": 1440, "height": 960}, device_scale_factor=1)
        page = ctx.new_page()
        page.on("console", lambda m: logs.append((m.type, m.text)))
        page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
        page.add_init_script("window.__prints = 0; window.print = () => { window.__prints++; };")
        page.goto(URL)
        page.wait_for_selector("#vizLoading", state="hidden", timeout=20000)
        page.screenshot(path=str(SHOTS / "app_visualize.png"), full_page=True)

        # --- pixel parity for every candidate ---
        worst = 0.0
        for c in COLORS["bodies"][1:]:
            page.click(f'#fan .chip[data-id="{c["id"]}"]')
            page.wait_for_function(f"document.querySelector('#capName').textContent === {json.dumps(c['name'])}")
            page.wait_for_timeout(80)
            js = canvas_pixels(page, "#vizCanvas")
            py = python_render(c["hex"])
            diff = np.abs(js - py)
            worst = max(worst, float(diff.max()))
            print(f"  parity {c['name']:16s} mean|Δ|={diff.mean():.3f}  max|Δ|={diff.max()}  >2 levels: {(diff > 2).sum()} px")
            if diff.mean() > 0.3 or (diff > 3).sum() > 50:
                problems.append(f"parity drift for {c['name']}")

        # --- hold to see original (button + Space) ---
        page.click('#fan .chip[data-id="sw7036"]')
        page.wait_for_timeout(100)
        box = page.locator("#holdBtn").bounding_box()
        page.mouse.move(box["x"] + 20, box["y"] + 10)
        page.mouse.down()
        page.wait_for_timeout(150)
        held = page.eval_on_selector("#holdFlag", "e => !e.hidden")
        orig = canvas_pixels(page, "#vizCanvas")
        page.mouse.up()
        page.wait_for_timeout(150)
        released = page.eval_on_selector("#holdFlag", "e => e.hidden")
        base = np.asarray(Image.open(OUT / "app" / "base_overcast.jpg").convert("RGB")).astype(np.int16)
        if not (held and released) or np.abs(orig - base).mean() > 0.6:
            problems.append(f"hold button: held={held} released={released} diff={np.abs(orig - base).mean():.2f}")
        page.keyboard.down("Space")
        page.wait_for_timeout(120)
        space_held = page.eval_on_selector("#holdFlag", "e => !e.hidden")
        page.keyboard.up("Space")
        if not space_held:
            problems.append("space hold failed")

        # --- arrows ---
        before = page.text_content("#capName")
        page.keyboard.press("ArrowRight")
        page.wait_for_timeout(120)
        after = page.text_content("#capName")
        if before == after:
            problems.append("ArrowRight did not change color")

        # --- lighting modes ---
        for i, mode in enumerate(["sun", "shade", "golden", "overcast"]):
            page.locator("#lightSeg button").nth([*["overcast", "sun", "shade", "golden"]].index(mode)).click()
            page.wait_for_timeout(250)
            if mode != "overcast":
                page.locator("#vizStage").screenshot(path=str(SHOTS / f"app_light_{mode}.png"))

        # --- compare view + drag ---
        page.click('.tab[data-view="compare"]')
        page.wait_for_timeout(400)
        sb = page.locator("#split").bounding_box()
        page.mouse.move(sb["x"] + sb["width"] * 0.5, sb["y"] + sb["height"] * 0.5)
        page.mouse.down()
        page.mouse.move(sb["x"] + sb["width"] * 0.3, sb["y"] + sb["height"] * 0.5, steps=5)
        page.mouse.up()
        pos = float(page.get_attribute("#splitHandle", "aria-valuenow"))
        if not 25 <= pos <= 35:
            problems.append(f"split drag ended at {pos}")
        page.select_option("#cmpA", "sw7036")
        page.select_option("#cmpB", "sw9109")
        page.wait_for_timeout(400)
        page.screenshot(path=str(SHOTS / "app_compare.png"), full_page=True)

        # --- shortlist: star, filter, print ---
        page.click('.tab[data-view="shortlist"]')
        page.wait_for_timeout(1500)
        page.screenshot(path=str(SHOTS / "app_shortlist.png"), full_page=True)
        page.locator(".gcard .star").first.click()
        page.locator('#filterSeg button[data-f="starred"]').click()
        page.wait_for_timeout(600)
        n_starred = page.locator(".gcard").count()
        if n_starred != 1:
            problems.append(f"starred filter shows {n_starred} cards")
        page.click("#printBtn")
        page.wait_for_function("window.__prints > 0", timeout=15000)
        n_report = page.locator("#report .rp-item").count()
        if n_report != 1:
            problems.append(f"report has {n_report} items")
        page.emulate_media(media="print")
        page.screenshot(path=str(SHOTS / "app_print.png"), full_page=True)
        page.emulate_media(media="screen")

        # --- analyze: chart click + sort ---
        page.click('.tab[data-view="analyze"]')
        page.wait_for_timeout(300)
        page.screenshot(path=str(SHOTS / "app_analyze.png"), full_page=True)
        page.locator("#specTable thead th button").nth(4).click()   # LRV
        page.wait_for_timeout(100)
        first_lrv = page.locator("#specTable tbody tr").first.get_attribute("data-id")
        page.locator('#scatter g.pt[role="button"]').nth(1).click()
        page.wait_for_timeout(300)
        if page.get_attribute('.tab[data-view="visualize"]', "aria-selected") != "true":
            problems.append("chart dot click did not open visualizer")
        print(f"  sorted by LRV (desc) first row: {first_lrv}")

        # --- blind test ---
        page.click('.tab[data-view="decide"]')
        page.click("#decStart")
        for _ in range(30):
            if page.is_visible("#decResult"):
                break
            page.wait_for_timeout(120)
            page.keyboard.press("ArrowLeft")
        page.wait_for_timeout(200)
        ranks = page.locator("#decRanking li").count()
        if ranks != 7:
            problems.append(f"blind test ranking has {ranks} entries")
        page.screenshot(path=str(SHOTS / "app_decide.png"), full_page=True)

        # --- custom color ---
        page.click('.tab[data-view="visualize"]')
        page.click("#fan .chip.add")
        page.fill("#addName", "Agreeable Gray")
        page.fill("#addCode", "SW 7029")
        page.fill("#addHex", "#D1CBC1")
        page.click('#addForm button[type="submit"]')
        page.wait_for_timeout(300)
        if page.text_content("#dName") != "Agreeable Gray":
            problems.append("custom color not selected")

        # --- mobile layout ---
        m = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True)
        mp = m.new_page()
        mp.on("pageerror", lambda e: problems.append(f"mobile pageerror: {e}"))
        mp.goto(URL)
        mp.wait_for_selector("#vizLoading", state="hidden", timeout=20000)
        mp.screenshot(path=str(SHOTS / "app_mobile.png"), full_page=True)
        browser.close()

    errors = [t for t in logs if t[0] in ("error", "warning")]
    print(f"console errors/warnings: {errors or 'none'}")
    print(f"worst pixel difference vs Python: {worst:.0f} levels")
    print("PROBLEMS:" if problems else "ALL CHECKS PASSED", *problems, sep="\n  ")
    sys.exit(1 if problems or errors else 0)


if __name__ == "__main__":
    main()
