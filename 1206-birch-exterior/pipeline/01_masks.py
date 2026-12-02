"""Step 1 - build feathered stucco_mask and trim_mask from original.png.

ROI polygons (geometry.py) bound where stucco / painted trim can be; inside them a
colour classifier decides per pixel:
  * open wall     -> relaxed model (log-chromaticity distance + not-neutral + not-black)
  * plant zones   -> strict model (tight chromaticity + brighter), extra-strict on dried grass
  * force zones   -> always stucco (deep corner shadow, weathered chimney face, downspout)
  * address       -> soft alpha by darkness so the digits stay legible
Small holes (stucco grain) are filled, specks removed, then a colour guided filter
snaps the feathered edge to the photo.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (LUMA, OUT, ORIGINAL, guided_filter_color, linear_to_lab, load_rgb, masked_blur,  # noqa: E402
                    poly_mask, save_gray, srgb_to_linear)
from geometry import (ADDRESS_DIGITS, STUCCO_COLUMN, STUCCO_DARK_OBJECTS, STUCCO_DARK_PLANTS,  # noqa: E402
                      STUCCO_EXCLUDE, STUCCO_FORCE, STUCCO_ROI, STUCCO_SEEDS, STUCCO_VEG, TRIM_ROI_ANY,
                      TRIM_ROI_BRIGHT, WINDOW_PANES)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def fill_small_holes(binary: np.ndarray, max_area: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats((~binary).astype(np.uint8), connectivity=4)
    small = np.zeros(n, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] <= max_area
    return binary | small[lab]


def remove_small_islands(binary: np.ndarray, min_area: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab]


def polys(shape, d) -> np.ndarray:
    return np.clip(poly_mask(shape, list(d.values()) if isinstance(d, dict) else [d]), 0, 1)


def stucco_models(lin, lab):
    eps = 1e-4
    logc = np.stack([np.log((lin[..., 0] + eps) / (lin[..., 1] + eps)),
                     np.log((lin[..., 2] + eps) / (lin[..., 1] + eps))], -1)
    seeds = np.concatenate([logc[y0:y1, x0:x1].reshape(-1, 2) for x0, x1, y0, y1 in STUCCO_SEEDS])
    mu = np.median(seeds, 0)
    cov = np.cov((seeds - mu).T) + np.eye(2) * 1e-4
    d = logc - mu
    maha = np.sqrt(np.einsum("...i,ij,...j->...", d, np.linalg.inv(cov), d))
    L = lab[..., 0]
    sat = np.hypot(lab[..., 1], lab[..., 2]) / np.maximum(L, 1.0)
    p_relax = ((1 - smoothstep(3.4, 5.0, maha)) * smoothstep(13, 18, L) * (1 - smoothstep(72, 80, L))
               * smoothstep(0.16, 0.23, sat))
    # vegetation is greener than stucco: log(R/G) well below the wall's
    sd_rg = float(np.sqrt(cov[0, 0]))
    green_gate = smoothstep(mu[0] - 2.6 * sd_rg, mu[0] - 1.6 * sd_rg, logc[..., 0])
    return p_relax, green_gate, sat, mu, cov


def colorline_matting(lin, hard, alpha_gf):
    """Refine edge alpha: a boundary pixel is a linear-light mix of the local wall colour W
    and the local background colour B, so alpha = proj(I - B onto W - B). Falls back to the
    guided-filter alpha where W and B are too similar (or a side has no support, e.g. 1px bars)."""
    k3 = np.ones((3, 3), np.uint8)
    h8 = hard.astype(np.uint8)
    wall = cv2.erode(h8, k3).astype(np.float32)
    bg = (1 - cv2.dilate(h8, k3)).astype(np.float32)
    band = (cv2.dilate(h8, k3, iterations=2) - cv2.erode(h8, k3, iterations=2)) > 0
    W = masked_blur(lin, wall, 1.6)
    B = masked_blur(lin, bg, 1.6)
    sW, sB = cv2.GaussianBlur(wall, (0, 0), 1.6), cv2.GaussianBlur(bg, (0, 0), 1.6)
    d = W - B
    dd = np.sum(d * d, -1)
    a_c = np.clip(np.sum((lin - B) * d, -1) / np.maximum(dd, 1e-6), 0, 1)
    conf = smoothstep(2e-4, 1.5e-3, dd) * smoothstep(0.05, 0.25, sW) * smoothstep(0.05, 0.25, sB)
    out = np.where(band, conf * a_c + (1 - conf) * alpha_gf, alpha_gf)
    # physical bound: pixel = a*wall + (1-a)*bg with bg >= 0  =>  a <= Y(pixel) / Y(wall)
    Yi, Yw = lin @ LUMA, W @ LUMA
    bound = np.where(sW > 0.05, 1.1 * Yi / np.maximum(Yw, 1e-4), 1.0)
    out = np.where(band, np.minimum(out, bound), out)
    return np.clip(out, 0, 1).astype(np.float32)


def build_stucco(img, lin, lab):
    shape = img.shape
    L = lab[..., 0]
    roi, excl = polys(shape, STUCCO_ROI), polys(shape, STUCCO_EXCLUDE)
    veg, darkobj = polys(shape, STUCCO_VEG), polys(shape, STUCCO_DARK_OBJECTS)
    darkp = polys(shape, STUCCO_DARK_PLANTS)
    force, digits = polys(shape, STUCCO_FORCE), polys(shape, ADDRESS_DIGITS)
    p_relax, green_gate, sat, mu, cov = stucco_models(lin, lab)
    column = polys(shape, STUCCO_COLUMN)

    gate = np.ones_like(L)
    gate = np.where(veg > 0.5, green_gate * smoothstep(20, 26, L), gate)
    gate = np.where(darkobj > 0.5, smoothstep(18, 24, L), gate)
    gate = np.where(darkp > 0.5, green_gate * smoothstep(29, 35, L), gate)
    p = p_relax * gate
    p = np.where(column > 0.5, green_gate * smoothstep(0.12, 0.18, sat) * smoothstep(14, 20, L), p)
    p = np.maximum(p, force)
    p *= roi * (1 - excl)

    hard = p > 0.5
    hard = fill_small_holes(hard, max_area=10)          # stucco grain / dark specks
    hard = remove_small_islands(hard, min_area=25)      # stray matches inside plants
    hard |= (force > 0.5)
    hard &= (roi > 0.5) & (excl < 0.5)

    soft = np.clip(guided_filter_color(img, hard.astype(np.float32), r=2, eps=2e-3), 0, 1)
    soft = colorline_matting(lin, hard, soft)
    roi_d = cv2.dilate((roi > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    soft *= roi_d * (1 - excl)
    # address digits: dark strokes on the wall -> alpha from brightness relative to the nearby wall
    wall_ref = ((soft > 0.95) & (digits < 0.01)).astype(np.float32)
    W = masked_blur(lin, wall_ref, 5.0)
    ratio = (lin @ LUMA) / np.maximum(W @ LUMA, 1e-4)
    soft = soft * (1 - digits) + digits * smoothstep(0.45, 0.8, ratio) * (1 - excl)
    soft[soft < 0.04] = 0
    return soft.astype(np.float32), mu, cov


def build_trim(img, lab, stucco):
    shape = img.shape
    L = lab[..., 0]
    C = np.hypot(lab[..., 1], lab[..., 2])
    roi_b, roi_a = polys(shape, TRIM_ROI_BRIGHT), polys(shape, TRIM_ROI_ANY)
    panes = polys(shape, WINDOW_PANES)
    roi_a = roi_a * (1 - panes)
    p_neutral = 1 - smoothstep(13.0, 18.0, C)
    p = p_neutral * np.maximum(roi_b * smoothstep(58.0, 64.0, L), roi_a * smoothstep(40.0, 48.0, L))
    hard = fill_small_holes(p > 0.5, max_area=6)
    hard = remove_small_islands(hard, min_area=4)
    soft = np.clip(guided_filter_color(img, hard.astype(np.float32), r=1, eps=2e-3), 0, 1)
    troi = np.clip(roi_b + roi_a, 0, 1)
    troi_d = cv2.dilate((troi > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    soft *= troi_d * (1 - panes)
    soft[soft < 0.04] = 0
    return np.minimum(soft, 1 - stucco).astype(np.float32)   # never double-cover a pixel


def overlay(img, stucco, trim):
    qa = img * (1 - 0.55 * stucco[..., None]) + np.array([0.0, 0.85, 1.0]) * 0.55 * stucco[..., None]
    qa = qa * (1 - 0.65 * trim[..., None]) + np.array([1.0, 0.0, 0.85]) * 0.65 * trim[..., None]
    return np.clip(qa, 0, 1)


def main() -> None:
    img = load_rgb(ORIGINAL)
    lin = srgb_to_linear(img)
    lab = linear_to_lab(lin).astype(np.float32)
    stucco, mu, cov = build_stucco(img, lin, lab)
    trim = build_trim(img, lab, stucco)

    OUT.mkdir(parents=True, exist_ok=True)
    save_gray(OUT / "stucco_mask.png", stucco)
    save_gray(OUT / "trim_mask.png", trim)
    (OUT / "qa").mkdir(exist_ok=True)
    cv2.imwrite(str(OUT / "qa" / "mask_overlay.jpg"),
                (overlay(img, stucco, trim) * 255 + 0.5).astype(np.uint8)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"stucco coverage {stucco.mean() * 100:.2f}% of frame, trim {trim.mean() * 100:.2f}%")
    print("log-chroma model mu", np.round(mu, 3), "sd", np.round(np.sqrt(np.diag(cov)), 3))


if __name__ == "__main__":
    main()
