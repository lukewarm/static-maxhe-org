"""Step 3 - assemble the single-file app: ./index.html (no external dependencies).

Embeds the base photo(s), the light map(s) and the mask PNG produced by 02_render.py as
base64 data URLs, plus colours.json and the calibration, into app/index.template.html.
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, PIPE, ROOT  # noqa: E402

APP = OUT / "app"


def data_url(path: Path) -> str:
    mime = "image/png" if path.suffix == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def main() -> None:
    meta = json.loads((APP / "meta.json").read_text())
    colors = json.loads((PIPE / "colors.json").read_text())
    bases = {}
    for name, b in meta["bases"].items():
        bases[name] = {
            "base": data_url(APP / f"base_{name}.jpg"),
            "light": data_url(APP / f"light_{name}.jpg"),
            "lightScale": b["lightScale"],
            "wallLight": b["wallLight"],
            "wallLightLit": b["wallLightLit"],
        }
    cal = meta["calibration"]
    data = {
        "size": meta["size"],
        "colors": colors,
        "calibration": {k: cal[k] for k in ("exposure", "rho_old_stucco", "rho_old_trim", "lrv_old_stucco")},
        "bases": bases,
        "masks": data_url(APP / "masks.png"),
        "generated": dt.date.today().isoformat(),
    }
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = (PIPE / "app" / "index.template.html").read_text()
    assert html.count("__APP_DATA__") == 1
    out = ROOT / "index.html"
    out.write_text(html.replace("__APP_DATA__", blob))
    kb = out.stat().st_size / 1024
    print(f"wrote {out.relative_to(ROOT.parent)}  ({kb:,.0f} KB; bases: {', '.join(bases)})")


if __name__ == "__main__":
    main()
