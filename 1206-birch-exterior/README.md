# 1206 Birch · exterior color study

Live: <https://static.maxhe.org/1206-birch-exterior/>

`index.html` is a single self-contained file: images, data and code are inlined, so it
works offline (just open it). `renders/` holds the same calibrated renders as JPEGs.

## The app
- **Visualize**: large render, swatch deck grouped by resale tier, ← / → stepping, *hold to see
  original* (button or Space), lighting modes, squint test, loupe, notes, download.
- **Compare**: draggable before/after divider (mouse + touch + keyboard), any two colors.
- **Shortlist**: grid with tier/starred filters (stars and notes persist in `localStorage`) and a
  print-ready report.
- **Analyze**: LRV vs warmth (CIELAB b\*) scatter with the resale sweet spot, ΔE₀₀ similarity
  matrix, sortable spec table.
- **Blind test**: names hidden, ~13 pairwise picks rank the candidates.
- Try any color (hex) and any trim color: the page recolors live with the same math as the pipeline.

## How the renders are made (`pipeline/`)
| Step | Script | Output |
|---|---|---|
| Masks | `01_masks.py` (+ `geometry.py`) | `out/stucco_mask.png`, `out/trim_mask.png`, `out/qa/mask_overlay.jpg` |
| Calibrated recolor | `02_render.py` | `../renders/*.jpg`, app assets in `out/app/` |
| Build page | `03_build_app.py` (+ `app/index.template.html`) | `../index.html` |
| Verify | `04_verify.py` | headless-Chrome checks + screenshots |
| Color accuracy | `05_color_analysis.py` | chip vs rendered wall per light: `out/qa/chip_vs_wall.png`, `out/qa/deviation_map.png`, `out/color_analysis.json` |

- **Masks**: hand-placed regions, a log-chromaticity color classifier with plant/clutter gates,
  color-line matting on every edge (alpha bounded by pixel brightness), guided-filter feathering.
- **Recolor**: in linear light a painted pixel is illumination × reflectance, so the render keeps
  the photo's own light, shadows and stucco grain and swaps only the reflectance (equivalent to
  proportional scaling in CIELAB). Exposure is calibrated against the existing cream garage door
  (assumed LRV 80); the existing stucco works out to about `#B49967`, LRV ≈ 33.
- Edit `colors.json` to change the palette, then re-run steps 2–4.

Requires Python 3.11+, numpy, opencv-python, Pillow; `04_verify.py` also needs Playwright with Chrome.

**Optional AI relighting:** `ai_relight.py` asks a Gemini image model to re-light the original
photo (sun / shade / golden hour). It needs a *billed* `GEMINI_API_KEY` passed via the environment.
`02_render.py` already treats any `pipeline/ai/aligned/{sun,shade,golden}.png` as an extra base.
Aligning raw outputs to `original.png` is the remaining step.
