"""Shared color + image helpers for the 1206 Birch exterior paint pipeline."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent          # ./1206-birch-exterior
PIPE = ROOT / "pipeline"
OUT = PIPE / "out"
RENDERS = ROOT / "renders"
ORIGINAL = ROOT / "original.png"

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)   # Rec.709 / sRGB relative luminance


# ---------------------------------------------------------------- sRGB <-> linear
def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055).astype(np.float32)


def hex_to_rgb8(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def hex_to_linear(h: str) -> np.ndarray:
    return srgb_to_linear(hex_to_rgb8(h) / 255.0)


def lrv_of_hex(h: str) -> float:
    """Light Reflectance Value ~= 100 * relative luminance Y of the sRGB colour."""
    return float(hex_to_linear(h) @ LUMA * 100.0)


# ---------------------------------------------------------------- CIELAB (D65)
_M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]], dtype=np.float64)
_WHITE = np.array([0.95047, 1.0, 1.08883])


def linear_to_lab(lin: np.ndarray) -> np.ndarray:
    xyz = np.asarray(lin, dtype=np.float64) @ _M_RGB2XYZ.T / _WHITE
    d = 6 / 29
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d * d) + 4 / 29)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def hex_to_lab(h: str) -> np.ndarray:
    return linear_to_lab(hex_to_linear(h))


def delta_e2000(lab1, lab2) -> float:
    """CIEDE2000 colour difference between two Lab triplets."""
    L1, a1, b1 = map(float, lab1)
    L2, a2, b2 = map(float, lab2)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dhp = 0.0
    if C1p * C2p != 0:
        dhp = h2p - h1p
        if dhp > 180: dhp -= 360
        elif dhp < -180: dhp += 360
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2))
    Lbp, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    if C1p * C2p == 0:
        hbp = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hbp = (h1p + h2p) / 2
    else:
        hbp = (h1p + h2p + 360) / 2 if (h1p + h2p) < 360 else (h1p + h2p - 360) / 2
    T = (1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp))
         + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63)))
    dtheta = 30 * np.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / np.sqrt(20 + (Lbp - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2 * dtheta)) * Rc
    return float(np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2
                         + Rt * (dCp / Sc) * (dHp / Sh)))


# ---------------------------------------------------------------- image io
def load_rgb(path) -> np.ndarray:
    """Load an image as float32 sRGB in [0,1], HxWx3, RGB order."""
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return im[:, :, ::-1].astype(np.float32) / 255.0


def save_rgb(path, rgb: np.ndarray, quality: int | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    im = (np.clip(rgb, 0, 1) * 255.0 + 0.5).astype(np.uint8)[:, :, ::-1]
    params = []
    if str(path).lower().endswith((".jpg", ".jpeg")):
        params = [cv2.IMWRITE_JPEG_QUALITY, quality or 92, cv2.IMWRITE_JPEG_OPTIMIZE, 1,
                  cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    cv2.imwrite(str(path), im, params)


def save_gray(path, a: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (np.clip(a, 0, 1) * 255.0 + 0.5).astype(np.uint8))


def load_gray(path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    return im.astype(np.float32) / 255.0


# ---------------------------------------------------------------- filters
def box(a: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(a, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)


def guided_filter_color(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """He et al. colour guided filter. I: HxWx3 guide in [0,1], p: HxW input."""
    I = I.astype(np.float32)
    p = p.astype(np.float32)
    mI = [box(I[..., c], r) for c in range(3)]
    mp = box(p, r)
    cov_Ip = [box(I[..., c] * p, r) - mI[c] * mp for c in range(3)]
    var = np.empty(I.shape[:2] + (3, 3), np.float32)
    for i in range(3):
        for j in range(i, 3):
            v = box(I[..., i] * I[..., j], r) - mI[i] * mI[j]
            var[..., i, j] = v
            var[..., j, i] = v
    var += eps * np.eye(3, dtype=np.float32)
    cov = np.stack(cov_Ip, axis=-1)[..., None]
    a = np.linalg.solve(var, cov)[..., 0]
    b = mp - sum(a[..., c] * mI[c] for c in range(3))
    ma = [box(a[..., c], r) for c in range(3)]
    mb = box(b, r)
    return mb + sum(ma[c] * I[..., c] for c in range(3))


def masked_blur(img: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised (weight-aware) Gaussian blur: only pixels with weight contribute."""
    k = int(sigma * 3) * 2 + 1
    num = cv2.GaussianBlur(img * (w[..., None] if img.ndim == 3 else w), (k, k), sigma,
                           borderType=cv2.BORDER_REFLECT)
    den = cv2.GaussianBlur(w, (k, k), sigma, borderType=cv2.BORDER_REFLECT)
    den = np.maximum(den, 1e-6)
    return num / (den[..., None] if img.ndim == 3 else den)


def poly_mask(shape, polys, ss: int = 4) -> np.ndarray:
    """Exact-ish area coverage of polygons (pixel i spans [i, i+1)), via ss x ss supersampling."""
    H, W = shape[:2]
    hi = np.zeros((H * ss, W * ss), np.uint8)
    for p in polys:
        pts = np.array(p, np.float64) * ss - 0.5          # hi-res pixel j is filled if its centre is inside
        cv2.fillPoly(hi, [np.round(pts * 16).astype(np.int32)], 255, lineType=cv2.LINE_8, shift=4)
    return cv2.resize(hi, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
