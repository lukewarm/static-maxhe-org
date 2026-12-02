"""Hand-placed regions (pixel coords in original.png, 1024x683).

The polygons are *regions of interest*: the colour classifier in 01_masks.py decides
pixel-by-pixel what is really stucco / painted trim inside them, and a guided filter
snaps the feathered edge to the photo. Coordinates were read off zoomed crops and
eave/fascia intensity profiles.
"""
import numpy as np


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _interp(pts, x):
    xs, ys = zip(*pts)
    return float(np.interp(x, xs, ys))


# Bottom edge of the white bargeboards on the front gable.
def left_rake_y(x):   # eave corner (300,350) -> peak (440,276.5)
    return 350.0 - 0.525 * (x - 300.0)


def right_rake_y(x):  # peak (440,276.5) -> porch-side eave (609,337)
    return 276.5 + 0.357 * (x - 440.0)


# Where the wall's eave shadow begins (= bottom of gutter/fascia), from L*/C* profiles.
MAIN_EAVE = [(609, 332.6), (612, 332.5), (650, 331.0), (700, 329.8), (760, 327.8),
             (820, 324.8), (880, 322.6), (909, 321.6)]
GARAGE_EAVE = [(160, 354.2), (179.8, 353.5), (300, 349.6)]


def main_eave_y(x):
    return _interp(MAIN_EAVE, x)


def garage_eave_y(x):
    return _interp(GARAGE_EAVE, x)


def _band_below(curve, x0, x1, top_off, bot_off, step=8):
    xs = list(np.arange(x0, x1, step)) + [x1]
    top = [(x, curve(x) + top_off) for x in xs]
    bot = [(x, curve(x) + bot_off) for x in reversed(xs)]
    return top + bot


# ------------------------------------------------------------------ STUCCO ROIs
STUCCO_ROI = {
    # garage wing incl. its body-coloured downspout at x~180-183 (door removed below)
    "garage_wall": [(179.8, garage_eave_y(179.8)), (300, garage_eave_y(300)), (300, 476.5), (179.8, 476.5)],
    "gable_left": [(299, garage_eave_y(299)), (300, left_rake_y(300) + 1.5),
                   (346.5, left_rake_y(346.5) + 1.5), (346.5, 477), (299, 477)],
    "gable_front": _rect(346, 330.5, 566.5, 477.5),
    "porch_beam": [(561, 341.5), (611, 336.0), (611, 343.5), (561, 347.0)],
    "main_wall": [(566, 346.8), (611, 343.3)] + [(x, main_eave_y(x)) for x in (612, 650, 700, 760, 820, 880)]
                 + [(896.5, main_eave_y(896.5)), (896.5, 384), (895, 479), (566, 479)],
    "chimney": [(835.5, 241.5), (843.5, 226.5), (877.5, 226.5), (877.5, 300), (835.5, 294)],
}

# Inside these, the pixel is stucco unless excluded (deep shadow / weathering defeats the colour model).
STUCCO_FORCE = {
    "chimney_core": [(837.3, 242.5), (844.6, 228.3), (875.8, 228.3), (875.8, 297.8), (837.3, 292.5)],
    "gable_corner_shadow": _rect(342.5, 331.5, 361.0, 436.0),
    "garage_downspout": _rect(180.4, 354.5, 183.4, 466.0),
    # plain wall around the porch light / address / mailbox (objects themselves are excluded)
    "porch_wall": _rect(574.5, 346.5, 611.0, 398.0),
}

# Vegetation / clutter near the walls: the relaxed model is gated by "not green" + "not dark".
STUCCO_VEG = {
    "flower_bush": _rect(486, 370, 568, 478),
    "base_strip": _rect(176, 467, 898, 481),
    "right_grass": _rect(700, 425, 812, 480),
    "agave": _rect(820, 393, 892, 480),
    "stoop_plants": _rect(578, 438, 702, 480),
}
# Dark objects in front of the wall (hose reel, iron railing): gate by lightness only.
STUCCO_DARK_OBJECTS = {
    "hose": _rect(348, 436, 406, 478),
    "railing": _rect(563, 405, 637, 476),
}
# Porch column behind the flowering bush: stucco unless the pixel is leaf (green) or flower (white).
STUCCO_COLUMN = {"porch_column": _rect(555.5, 338.0, 566.4, 476.0)}
# Dried ornamental grass is the same hue as shaded stucco: gate harder on lightness here.
STUCCO_DARK_PLANTS = {"dried_grass": _rect(452, 425, 500, 478)}

# Address digits are dark strokes on the wall: keep them by darkness, recolour the wall between.
ADDRESS_DIGITS = _rect(583.0, 360.5, 601.0, 369.5)

# Hard exclusions.
STUCCO_EXCLUDE = {
    "garage_door": _rect(195.0, 370.3, 290.8, 478),
    # sashes + glass only: the shaded stucco reveals around them get repainted
    "window_left": _rect(365.3, 339.6, 446.8, 403.4),
    "window_right": _rect(653.8, 337.0, 777.6, 418.3),
    "stepping_stone": _rect(399.0, 462.0, 418.5, 477.5),
    "door_casing": _rect(566.5, 343, 574, 444),
    "chimney_cap": _rect(846, 205, 866, 226.5),
    "porch_light": [(590.3, 345.8), (598.6, 345.8), (599.6, 353.0), (598.8, 362.0),
                    (590.2, 362.0), (589.4, 353.0)],
    "mailbox": _rect(583.4, 374.4, 600.6, 386.8),
    "garage_jamb": _rect(188.4, 368.0, 195.5, 476.5),   # dark wood return of the door opening
}

# ------------------------------------------------------------------ TRIM ROIs
# "bright": next to grey roof shingles -> require bright paint. "any": plain neutral test.
TRIM_ROI_BRIGHT = {
    "left_rake": [(295, 352), (295, 344), (440, 268), (443, 271.5), (300, 352.5)],
    "right_rake": [(437, 271.5), (440, 268), (612, 330.5), (612, 338.5)],
}
TRIM_ROI_ANY = {
    "garage_door": _rect(195.4, 370.4, 290.7, 476),
    "garage_fascia": _band_below(garage_eave_y, 160, 300, -5.0, -0.3),
    "main_fascia": _band_below(main_eave_y, 609, 909, -5.0, -0.3),
    "gable_siding": [(346, 331.5), (346, 323), (440, 273.5), (562, 316), (562, 331.5)],
    "door_casing": _rect(566.5, 343, 574, 444),
    "win_l_frame": _rect(364.5, 337.5, 447, 405.5),
    "win_r_frame": _rect(652.5, 335.5, 780, 420.5),
}

# Glass panes (never recoloured; reflections stay exactly as photographed).
WINDOW_PANES = {
    "l_tl": _rect(369.5, 343.8, 401.8, 368.2), "l_bl": _rect(369.5, 373.3, 401.8, 398.8),
    "l_tr": _rect(408.2, 343.8, 443.0, 368.2), "l_br": _rect(408.2, 373.3, 443.0, 398.8),
    "r_lu": _rect(657.8, 341.8, 680.4, 375.4), "r_ll": _rect(657.8, 381.0, 680.4, 413.8),
    "r_c": _rect(686.0, 341.8, 742.0, 413.8),
    "r_ru": _rect(747.6, 341.8, 773.0, 375.4), "r_rl": _rect(747.6, 381.0, 773.0, 413.8),
}

# Patches that are unambiguously painted stucco (x0, x1, y0, y1): seeds for the colour model.
STUCCO_SEEDS = [
    (785, 880, 340, 380), (785, 825, 385, 425), (450, 500, 340, 370), (370, 440, 410, 435),
    (305, 340, 370, 430), (605, 640, 372, 400), (852, 875, 245, 285), (200, 285, 356, 366),
    (633, 650, 425, 460), (300, 340, 440, 466), (184, 188, 380, 460), (690, 800, 424, 431),
    (650, 700, 425, 460),
]
