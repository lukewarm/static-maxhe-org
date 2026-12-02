"""Step 2 - calibrated, physically based recolour + app assets.

Model (linear light): a painted pixel is   I(x) = L(x) * rho
    L(x)  illumination reaching that bit of wall: sky, bounce, eave shadow,
          ambient occlusion and the stucco grain itself (full resolution)
    rho   the paint's albedo (what the Sherwin-Williams hex/LRV describes)
Repainting changes only rho, so the new pixel is L(x) * rho_new. Shadows and
texture are *multiplied* by the new paint, exactly as in a real photo. (In CIELAB
terms this is proportional scaling of L*, a*, b*, not an additive shift, which
would flatten shadows.)

Calibration (original photo):
  * Exposure: the garage door is the white reference (assumed LRV 80 cream white,
    the camera white balance is neutral: clouds/galvanised flue cap read b* 1-3).
  * Old stucco albedo: its colour = median wall chromaticity; its LRV comes from the
    lit-wall / garage-door luminance ratio (=> LRV ~34; jamb-strip check gave 30-36).
  * L(x) = Y(x) / Y(rho_old) * T(x), where T is the low-pass light tint measured
    on the stucco (sun / shade / golden-hour colour on relit bases).

Edges: a feathered pixel is a mix of wall and background, so the update is applied
as  I + a*L*(rho_new - rho_old)  there (no halos); fully painted pixels are
replaced outright with L*rho_new (old paint's chroma speckle removed).

The browser engine in index.html evaluates the identical formula from the exported
assets (base JPEG, light map, mask PNG, meta JSON); ./renders/ are produced from
those same quantised assets so they match the app.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (LUMA, ORIGINAL, OUT, PIPE, RENDERS, delta_e2000, hex_to_lab,  # noqa: E402
                    hex_to_linear, linear_to_lab, linear_to_srgb, load_gray, load_rgb, masked_blur,
                    save_rgb, srgb_to_linear)

LRV_GARAGE_DOOR = 0.80          # assumed reflectance of the existing cream-white garage door
WALL_LIT_PERCENTILE = 75        # "typically lit" wall luminance, compared with the door
APP = OUT / "app"
COLORS = json.loads((PIPE / "colors.json").read_text())


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def soft_clip(v, knee=0.85):
    over = np.maximum(v - knee, 0.0)
    return np.where(v > knee, knee + (1 - knee) * (1 - np.exp(-over / (1 - knee))), v)


# ------------------------------------------------------------------ calibration
def calibrate(lin, a_s, a_t):
    Y = lin @ LUMA
    lab = linear_to_lab(lin)
    door = np.zeros(Y.shape, bool)
    door[375:470, 200:286] = True
    door &= (a_t > 0.95) & (lab[..., 0] > 72)
    core = a_s > 0.98
    y_door = float(np.median(Y[door]))
    c_door = np.median(lin[door], 0)
    c_door = c_door / (c_door @ LUMA)
    y_wall = float(np.percentile(Y[core], WALL_LIT_PERCENTILE))
    c_old = np.median(lin[core], 0)
    c_old = c_old / (c_old @ LUMA)
    lrv_old = LRV_GARAGE_DOOR * y_wall / y_door
    return {
        "exposure": y_door / LRV_GARAGE_DOOR,       # light on a lit facade relative to full white
        "rho_old_stucco": (c_old * lrv_old).tolist(),
        "rho_old_trim": (c_door * LRV_GARAGE_DOOR).tolist(),
        "c_old_stucco": c_old.tolist(),
        "lrv_old_stucco": lrv_old,
        "y_door": y_door, "y_wall_lit": y_wall,
    }


# ------------------------------------------------------------------ illumination map
def light_map(lin, a_s, a_t, cal, tint_clamp, tint_strength):
    """Per-pixel illumination L(x) (what albedo-1 paint would look like there)."""
    Y = lin @ LUMA
    rho_s = np.array(cal["rho_old_stucco"], np.float32)
    rho_t = np.array(cal["rho_old_trim"], np.float32)
    c_old = np.array(cal["c_old_stucco"], np.float32)

    core_s = cv2.erode((a_s > 0.9).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    # light tint T from the stucco (uniform paint => chroma variation is the light's)
    cs = masked_blur(lin, core_s, 3.0) / np.maximum(masked_blur(Y, core_s, 3.0), 1e-6)[..., None]
    cs_w = masked_blur(lin, core_s, 14.0) / np.maximum(masked_blur(Y, core_s, 14.0), 1e-6)[..., None]
    sup = cv2.GaussianBlur(core_s, (19, 19), 3.0)
    cs = cs * smoothstep(0.05, 0.35, sup)[..., None] + cs_w * (1 - smoothstep(0.05, 0.35, sup))[..., None]
    # only part of the old paint's chroma variation is light (rest: weathering, processing)
    T = np.clip((cs / c_old) ** tint_strength, 1 / tint_clamp, tint_clamp)

    # stucco light: S * T with S from full-res luminance (keeps grain, AO, shadows)
    L_s = (Y / np.maximum((rho_s * T) @ LUMA, 1e-6))[..., None] * T
    # trim light: tint borrowed from nearby stucco (trim chroma differences are paint, not light)
    far = masked_blur(T, core_s, 30.0)
    sup_far = cv2.GaussianBlur(core_s, (0, 0), 30.0)
    Tt = far * smoothstep(0.002, 0.03, sup_far)[..., None] + (1 - smoothstep(0.002, 0.03, sup_far))[..., None]
    L_t = (Y / np.maximum((rho_t * Tt) @ LUMA, 1e-6))[..., None] * Tt

    # feathered edge pixels are contaminated by background: use light extrapolated from the core
    def extrapolate(Lr, a):
        core = (a > 0.9).astype(np.float32)
        ext = masked_blur(Lr, core, 2.0)
        ext2 = masked_blur(Lr, core, 6.0)
        s2 = cv2.GaussianBlur(core, (0, 0), 2.0)
        ext = ext * smoothstep(0.02, 0.2, s2)[..., None] + ext2 * (1 - smoothstep(0.02, 0.2, s2))[..., None]
        w = smoothstep(0.85, 0.98, a)[..., None]
        return Lr * w + ext * (1 - w)

    L_s = extrapolate(L_s, a_s)
    L_t = extrapolate(L_t, a_t)
    den = a_s + a_t
    L = (a_s[..., None] * L_s + a_t[..., None] * L_t) / np.maximum(den, 1e-6)[..., None]
    L[den < 0.004] = 0.0
    return L.astype(np.float32), T


# ------------------------------------------------------------------ the shared render formula
def render(lin, L, a_s, a_t, rho_body, rho_trim, cal):
    """Identical to engine.render() in index.html. rho_* None => leave that region as photographed."""
    rho_os = np.array(cal["rho_old_stucco"], np.float32)
    rho_ot = np.array(cal["rho_old_trim"], np.float32)
    out = lin.copy()
    for a, rho_new, rho_old in ((a_s, rho_body, rho_os), (a_t, rho_trim, rho_ot)):
        if rho_new is None:
            continue
        w = smoothstep(0.85, 0.98, a)
        out = out - (a * w)[..., None] * lin + a[..., None] * L * np.asarray(rho_new, np.float32) \
            - (a * (1 - w))[..., None] * L * rho_old
    return linear_to_srgb(soft_clip(np.maximum(out, 0.0)))


# ------------------------------------------------------------------ assets
def encode_light(L, scale):
    return linear_to_srgb(np.clip(L / scale, 0, 1))


def write_assets(name, base_srgb, L, a_s, a_t, base_q=93):
    APP.mkdir(parents=True, exist_ok=True)
    painted = (a_s + a_t) > 0.5
    scale = float(np.ceil(max(1.0, np.percentile(L[painted], 99.9) * 1.08) * 20) / 20)
    save_rgb(APP / f"base_{name}.jpg", base_srgb, quality=base_q)
    # lossless: JPEG blocks in the light map would add ~0.4 dE00 of chroma noise to every render
    lm = (np.clip(encode_light(L, scale), 0, 1) * 255.0 + 0.5).astype(np.uint8)[:, :, ::-1]
    cv2.imwrite(str(APP / f"light_{name}.png"), lm, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return scale


def load_assets(name, scale):
    """Decode exactly what the browser will decode."""
    base = srgb_to_linear(load_rgb(APP / f"base_{name}.jpg"))
    L = srgb_to_linear(load_rgb(APP / f"light_{name}.png")) * scale
    m = cv2.imread(str(APP / "masks.png"), cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float32) / 255.0
    return base, L, m[..., 0], m[..., 1]


def slug(c):
    return f"{c['id']}-{c['name'].lower().replace(' ', '-')}"


def bases():
    """Overcast = the original photo; plus any AI-relit bases already aligned to it."""
    out = {"overcast": ORIGINAL}
    aligned = PIPE / "ai" / "aligned"
    for name in ("sun", "shade", "golden"):
        p = aligned / f"{name}.png"
        if p.exists():
            out[name] = p
    return out


def main() -> None:
    a_s = load_gray(OUT / "stucco_mask.png")
    a_t = load_gray(OUT / "trim_mask.png")
    APP.mkdir(parents=True, exist_ok=True)
    m = np.zeros(a_s.shape + (3,), np.float32)
    m[..., 0], m[..., 1] = a_s, a_t
    cv2.imwrite(str(APP / "masks.png"), (m * 255 + 0.5).astype(np.uint8)[:, :, ::-1],
                [cv2.IMWRITE_PNG_COMPRESSION, 9])
    a_s = np.round(a_s * 255) / 255
    a_t = np.round(a_t * 255) / 255

    orig_lin = srgb_to_linear(load_rgb(ORIGINAL))
    cal = calibrate(orig_lin, a_s, a_t)
    print(f"exposure on lit facade = {cal['exposure']:.3f}   old stucco LRV ~ {cal['lrv_old_stucco'] * 100:.1f}"
          f"   rho_old_stucco sRGB = {tuple(int(v) for v in linear_to_srgb(np.array(cal['rho_old_stucco'])) * 255 + 0.5)}")

    trim_rho = hex_to_linear(COLORS["trim"]["hex"])
    meta = {"calibration": cal, "bases": {}, "size": list(a_s.shape[::-1])}
    for name, path in bases().items():
        lin = srgb_to_linear(load_rgb(path))
        L, T = light_map(lin, a_s, a_t, cal, tint_clamp=1.12 if name == "overcast" else 1.8,
                         tint_strength=0.6 if name == "overcast" else 1.0)
        scale = write_assets(name, linear_to_srgb(lin), L, a_s, a_t)
        base_q, Lq, ms, mt = load_assets(name, scale)
        core = ms > 0.98
        wall_light = np.median(Lq[core], 0)            # typical light on the wall
        wall_lit = np.percentile(Lq[core], WALL_LIT_PERCENTILE, axis=0)   # a sunlit/open patch ("on your wall" swatch)
        trim_light = np.median(Lq[mt > 0.98], 0)
        meta["bases"][name] = {"lightScale": scale, "wallLight": wall_light.round(4).tolist(),
                               "wallLightLit": wall_lit.round(4).tolist(), "trimLight": trim_light.round(4).tolist()}
        out_dir = RENDERS if name == "overcast" else RENDERS / name
        out_dir.mkdir(parents=True, exist_ok=True)
        save_rgb(out_dir / "00-original.jpg", linear_to_srgb(base_q), quality=90)
        for i, c in enumerate(COLORS["bodies"][1:], start=1):
            img = render(base_q, Lq, ms, mt, hex_to_linear(c["hex"]), trim_rho, cal)
            save_rgb(out_dir / f"{i:02d}-{slug(c)}.jpg", img, quality=90)
        print(f"[{name}] light scale {scale}  wall light {np.round(wall_light, 3)}  -> {out_dir.relative_to(RENDERS.parent)}")

    # colour QA: how each paint reads on a typically-lit wall vs its chip (same hue => calibrated)
    wl = np.array(meta["bases"]["overcast"]["wallLight"])
    print("\npaint            chip sRGB        on-wall sRGB (overcast)   hue drift dE00 (L* matched)")
    for c in COLORS["bodies"][1:]:
        rho = hex_to_linear(c["hex"])
        onwall = wl * rho
        lab_chip, lab_wall = hex_to_lab(c["hex"]), linear_to_lab(onwall / (onwall @ LUMA) * (rho @ LUMA))
        print(f"{c['name']:16s} {tuple(int(v) for v in linear_to_srgb(rho) * 255 + .5)}  "
              f"{tuple(int(v) for v in linear_to_srgb(onwall) * 255 + .5)}           {delta_e2000(lab_chip, lab_wall):.2f}")
    (APP / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
