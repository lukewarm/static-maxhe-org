"""Step 5 - colour analysis of the rendered photos: how close does the wall get to the chip?

Renders are captured from the real app (headless Chrome) for every colour under every
lighting mode, then measured on the well-lit stucco (open wall that gets full facade light).

Two comparisons per colour/light, both CIEDE2000 against the Sherwin-Williams chip:
  as rendered      the wall exactly as the photo shows it (includes how much light it gets)
  exposure-matched the wall scaled to the chip's luminance (Y) first, so only hue and
                   chroma are compared, i.e. the colour of the light, not its amount

usage: python3 pipeline/05_color_analysis.py
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (LUMA, OUT, PIPE, ROOT, delta_e2000, hex_to_lab, hex_to_linear,  # noqa: E402
                    linear_to_lab, load_gray, load_rgb, srgb_to_linear)

COLORS = json.loads((PIPE / "colors.json").read_text())["bodies"][1:]
LIGHTS = ["overcast", "sun", "shade", "golden"]
LIGHT_LABEL = {"overcast": "Overcast (photo)", "sun": "Bright sun (sim.)", "shade": "Tree shade (sim.)",
               "golden": "Golden hour (sim.)"}
QA = OUT / "qa"


def capture() -> dict:
    shots = {}
    url = (ROOT / "index.html").resolve().as_uri()
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True)
        pg = b.new_page(viewport={"width": 1440, "height": 960})
        pg.goto(url)
        pg.wait_for_selector("#vizLoading", state="hidden", timeout=20000)
        for li, light in enumerate(LIGHTS):
            pg.locator("#lightSeg button").nth(li).click()
            for c in COLORS:
                pg.click(f'#fan .chip[data-id="{c["id"]}"]')
                pg.wait_for_function(f"document.querySelector('#capName').textContent === {json.dumps(c['name'])}")
                pg.wait_for_timeout(120)
                data = pg.eval_on_selector("#vizCanvas", "c => c.toDataURL('image/png')")
                shots[(c["id"], light)] = np.asarray(Image.open(io.BytesIO(base64.b64decode(data.split(",", 1)[1]))).convert("RGB"))
        b.close()
    return shots


def lab_of(lin):
    return linear_to_lab(np.asarray(lin, np.float64))


def components(lab_ref, lab):
    dL = lab[0] - lab_ref[0]
    C0, C1 = np.hypot(*lab_ref[1:]), np.hypot(*lab[1:])
    h0, h1 = np.degrees(np.arctan2(lab_ref[2], lab_ref[1])), np.degrees(np.arctan2(lab[2], lab[1]))
    return dL, C1 - C0, (h1 - h0 + 180) % 360 - 180, lab[2] - lab_ref[2]


def main() -> None:
    a_s = load_gray(OUT / "stucco_mask.png")
    meta = json.loads((OUT / "app" / "meta.json").read_text())
    Lmap = srgb_to_linear(load_rgb(OUT / "app" / "light_overcast.png")) * meta["bases"]["overcast"]["lightScale"]
    core = cv2.erode((a_s >= 0.98).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    yL = Lmap @ LUMA
    lo, hi = np.percentile(yL[core], [60, 95])
    lit = core & (yL >= lo) & (yL <= hi)               # open, well-lit stucco (not eave shadow, not hot spots)
    print(f"well-lit wall region: {lit.sum():,} px ({lit.sum() / core.sum():.0%} of clean stucco); "
          f"it receives {np.median(yL[lit]) * 100:.0f}% of full daylight in the photo")

    shots = capture()
    rows, results = [], {}
    for c in COLORS:
        chip_lin, chip_lab = hex_to_linear(c["hex"]), hex_to_lab(c["hex"])
        res = {}
        for light in LIGHTS:
            lin = srgb_to_linear(shots[(c["id"], light)].astype(np.float32) / 255.0)
            med = np.median(lin[lit], 0)
            lab_raw = lab_of(med)
            matched = med * (chip_lin @ LUMA) / (med @ LUMA)           # same luminance as the chip
            lab_m = lab_of(matched)
            dL, dC, dh, db = components(chip_lab, lab_m)
            res[light] = {"srgb": [int(round(v)) for v in np.median(shots[(c['id'], light)][lit], 0)],
                          "dE_raw": delta_e2000(chip_lab, lab_raw), "dL_raw": lab_raw[0] - chip_lab[0],
                          "dE_matched": delta_e2000(chip_lab, lab_m), "dC": dC, "dh": dh, "db": db}
        # per-pixel (overcast, luminance-matched): how much of the wall reads as the chip
        lin = srgb_to_linear(shots[(c["id"], "overcast")].astype(np.float32) / 255.0)[core]
        m = lin * ((chip_lin @ LUMA) / np.maximum(lin @ LUMA, 1e-5))[:, None]
        labs = linear_to_lab(m.astype(np.float64))
        sample = labs[:: max(1, len(labs) // 6000)]
        des = np.array([delta_e2000(chip_lab, l) for l in sample])
        res["wall_within"] = {k: float((des < k).mean()) for k in (1, 2, 3)}
        results[c["id"]] = res
        rows.append((c, res))

    # ---------------- table
    print("\nWELL-LIT WALL vs SW CHIP  (ΔE00: <1 invisible, 1-2 only side by side, 2-3.5 subtle, >3.5 obvious)")
    print(f"{'':16s}| {'Overcast (photo)':^30s} | {'Bright sun':^14s} | {'Tree shade':^14s} | {'Golden hour':^14s}")
    print(f"{'color':16s}| {'raw ΔE':>6s} {'ΔL*':>5s} {'matched ΔE':>10s} {'Δhue°':>6s} | "
          + " | ".join(f"{'raw':>5s} {'matched':>7s}" for _ in LIGHTS[1:]))
    for c, r in rows:
        o = r["overcast"]
        print(f"{c['name']:16s}| {o['dE_raw']:6.1f} {o['dL_raw']:5.1f} {o['dE_matched']:10.2f} {o['dh']:6.1f} | "
              + " | ".join(f"{r[l]['dE_raw']:5.1f} {r[l]['dE_matched']:7.1f}" for l in LIGHTS[1:]))
    print("\nshare of ALL clean stucco (shaded parts included) within ΔE00 of the chip, overcast, luminance-matched:")
    for c, r in rows:
        w = r["wall_within"]
        print(f"  {c['name']:16s} <1: {w[1]:4.0%}   <2: {w[2]:4.0%}   <3: {w[3]:4.0%}")
    print("\nwarmth shift Δb* (exposure-matched) by light:")
    for c, r in rows:
        print(f"  {c['name']:16s} " + "  ".join(f"{l}: {r[l]['db']:+5.1f}" for l in LIGHTS))
    (OUT / "color_analysis.json").write_text(json.dumps({"lit_px": int(lit.sum()), "results": results}, indent=1))

    # ---------------- figure 1: chip vs wall swatches
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
        small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
        bold = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17, index=1)
    except OSError:
        font = small = bold = ImageFont.load_default()
    cw, ch, lw, top = 150, 66, 170, 96
    W, H = lw + cw * (1 + len(LIGHTS)) + 20, top + (ch + 26) * len(rows) + 40
    img = Image.new("RGB", (W, H), (128, 128, 127))          # neutral mid-grey surround
    d = ImageDraw.Draw(img)
    d.text((16, 14), "Paint chip vs. the rendered wall (median of well-lit stucco)", fill=(255, 255, 255), font=bold)
    d.text((16, 38), "ΔE00 as rendered  ·  ΔE00 at matched brightness (hue/chroma only)", fill=(235, 235, 235), font=small)
    for j, head in enumerate(["SW chip"] + [LIGHT_LABEL[l] for l in LIGHTS]):
        d.text((lw + j * cw + 6, top - 24), head, fill=(255, 255, 255), font=small)
    for i, (c, r) in enumerate(rows):
        y = top + i * (ch + 26)
        d.text((14, y + 14), c["name"], fill=(255, 255, 255), font=font)
        d.text((14, y + 34), c["code"], fill=(225, 225, 225), font=small)
        d.rectangle([lw, y, lw + cw - 8, y + ch], fill=c["hex"])
        for j, l in enumerate(LIGHTS, start=1):
            x = lw + j * cw
            d.rectangle([x, y, x + cw - 8, y + ch], fill=tuple(r[l]["srgb"]))
            d.text((x + 2, y + ch + 4), f"{r[l]['dE_raw']:.1f}  ·  {r[l]['dE_matched']:.1f}", fill=(255, 255, 255), font=small)
    img.save(QA / "chip_vs_wall.png")

    # ---------------- figure 2: where the overcast wall departs from the chip (Accessible Beige)
    c = COLORS[0]
    rgb = shots[(c["id"], "overcast")]
    lin = srgb_to_linear(rgb.astype(np.float32) / 255.0)
    chip_lin, chip_lab = hex_to_linear(c["hex"]), hex_to_lab(c["hex"])
    m = lin * ((chip_lin @ LUMA) / np.maximum(lin @ LUMA, 1e-5))[..., None]
    lab = linear_to_lab(m.astype(np.float64))
    # fast approximate per-pixel ΔE: Euclidean in a*b* at matched L* (≈ ΔE00 for these low chromas)
    dab = np.hypot(lab[..., 1] - chip_lab[1], lab[..., 2] - chip_lab[2])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    base = np.repeat((0.35 + 0.5 * gray)[..., None], 3, -1)
    t = np.clip(dab / 6.0, 0, 1)[..., None]                 # single-hue sequential ramp: pale -> deep blue
    ramp = (1 - t) * np.array([0.93, 0.95, 0.99]) + t * np.array([0.10, 0.22, 0.55])
    w = (a_s * core)[..., None]
    out = base * (1 - w) + ramp * w
    cv2.imwrite(str(QA / "deviation_map.png"), (np.clip(out, 0, 1) * 255).astype(np.uint8)[:, :, ::-1])
    print(f"\nfigures: {QA / 'chip_vs_wall.png'}  {QA / 'deviation_map.png'}")


if __name__ == "__main__":
    main()
