#!/usr/bin/env python3
"""Build static.maxhe.org: copy every page folder into an output dir and generate the index.

Every top-level folder that contains an index.html is a page. Its card on the index uses:
  title        the page's <title>                      (fallback: folder name)
  description  <meta name="description">
  image        <meta property="og:image"> (relative, or an absolute static.maxhe.org URL),
               else preview.jpg / preview.png / preview.webp in the folder
  updated      date of the last git commit touching the folder
Put an empty `.unlisted` file in a folder to publish it without listing it.

Not published: dot-files/folders, anything starting with "_", source folders named
`pipeline`, `__pycache__`, `node_modules`, and README.md files.

Runs in GitHub Actions on every push (.github/workflows/pages.yml); stdlib only.
Local preview:  python3 .github/build_site.py --out _site && open _site/index.html
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
SITE_URL = "https://static.maxhe.org"
REPO_URL = "https://github.com/lukewarm/static-maxhe-org"
TZ = ZoneInfo("America/Los_Angeles")   # dates on the index are shown in Pacific time
SKIP_DIRS = {"pipeline", "__pycache__", "node_modules"}
SKIP_FILES = {"README.md", ".DS_Store"}
PREVIEWS = ("preview.jpg", "preview.png", "preview.webp")


def published(path: Path) -> bool:
    rel = path.relative_to(ROOT).parts
    if any(p.startswith((".", "_")) for p in rel):
        return False
    if any(p in SKIP_DIRS for p in rel[:-1]) or (path.is_dir() and path.name in SKIP_DIRS):
        return False
    return path.name not in SKIP_FILES


class Head(HTMLParser):
    """Collect <title> and <meta> tags from the document head."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title, self.meta, self._in_title, self.done = "", {}, False, False

    def handle_starttag(self, tag, attrs):
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "title":
            self._in_title = True
        elif tag == "meta":
            key = (a.get("name") or a.get("property") or "").lower()
            if key and "content" in a:
                self.meta.setdefault(key, a["content"])
        elif tag == "body":
            self.done = True

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data


def read_head(index: Path) -> Head:
    text = index.read_text(encoding="utf-8", errors="replace")
    end = text.lower().find("<body")
    p = Head()
    p.feed(text[: end if end > 0 else 200_000])
    return p


def last_updated(folder: Path) -> dt.datetime:
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%cI", "--", folder.name], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        if out:
            return dt.datetime.fromisoformat(out)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    newest = max((f.stat().st_mtime for f in folder.rglob("*") if f.is_file()), default=0)
    return dt.datetime.fromtimestamp(newest, dt.timezone.utc)


def page_image(folder: Path, og: str) -> str | None:
    if og:
        u = urlparse(og)
        if u.scheme and f"{u.scheme}://{u.netloc}" == SITE_URL:
            og = u.path.lstrip("/")
            if og.startswith(folder.name + "/"):
                og = og[len(folder.name) + 1:]
        elif u.scheme:
            og = ""
        if og and (folder / og).is_file():
            return f"{folder.name}/{og}"
    for name in PREVIEWS:
        if (folder / name).is_file():
            return f"{folder.name}/{name}"
    return None


def collect_pages() -> list[dict]:
    pages = []
    for folder in sorted(p for p in ROOT.iterdir() if p.is_dir() and published(p)):
        index = folder / "index.html"
        if not index.is_file() or (folder / ".unlisted").exists():
            continue
        head = read_head(index)
        title = " ".join(head.title.split()) or folder.name.replace("-", " ").title()
        pages.append({
            "path": f"{folder.name}/",
            "title": title,
            "description": head.meta.get("description") or head.meta.get("og:description") or "",
            "image": page_image(folder, head.meta.get("og:image", "")),
            "updated": last_updated(folder).isoformat(),
        })
    pages.sort(key=lambda p: p["updated"], reverse=True)
    return pages


CSS = """
:root { --bg:#f4f3ef; --card:#fff; --ink:#1d1c1a; --ink2:#55534d; --ink3:#85827a; --line:#e3e0d9; --ph:#e9e6df;
  --sans: ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif; }
@media (prefers-color-scheme: dark) { :root { --bg:#141413; --card:#1d1d1b; --ink:#f1f0ec; --ink2:#c4c2ba;
  --ink3:#8f8c84; --line:#2f2e2b; --ph:#2a2926; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 var(--sans); -webkit-font-smoothing:antialiased; }
a { color:inherit; }
.wrap { max-width:1120px; margin:0 auto; padding:0 clamp(16px,4vw,32px); }
header { padding:clamp(36px,7vw,72px) 0 26px; display:flex; flex-wrap:wrap; gap:12px 24px; align-items:flex-end; justify-content:space-between; }
h1 { margin:0; font-size:clamp(26px,4vw,34px); letter-spacing:-.02em; line-height:1.1; }
.sub { margin:6px 0 0; color:var(--ink2); }
nav a { color:var(--ink2); text-decoration:none; font-size:14px; margin-left:18px; }
nav a:first-child { margin-left:0; }
nav a:hover { color:var(--ink); text-decoration:underline; }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:20px; padding-bottom:28px; }
.card { display:flex; flex-direction:column; background:var(--card); border:1px solid var(--line); border-radius:14px;
  overflow:hidden; text-decoration:none; box-shadow:0 1px 2px rgba(20,18,14,.05),0 6px 24px rgba(20,18,14,.05);
  transition:transform .15s ease, box-shadow .15s ease; }
.card:hover, .card:focus-visible { transform:translateY(-2px); box-shadow:0 2px 4px rgba(20,18,14,.06),0 14px 34px rgba(20,18,14,.10); }
.card:focus-visible { outline:2px solid #2f6fd6; outline-offset:2px; }
.thumb { aspect-ratio:3/2; background:var(--ph); display:grid; place-items:center; overflow:hidden; }
.thumb img { width:100%; height:100%; object-fit:cover; display:block; }
.thumb span { font-size:34px; font-weight:700; letter-spacing:-.02em; color:var(--ink3); }
.body { padding:14px 16px 16px; display:flex; flex-direction:column; gap:6px; flex:1; }
.body h2 { margin:0; font-size:16.5px; line-height:1.25; letter-spacing:-.01em; }
.body p { margin:0; color:var(--ink2); font-size:13.5px; display:-webkit-box; -webkit-line-clamp:3; -webkit-box-orient:vertical; overflow:hidden; }
.meta { margin-top:auto; padding-top:6px; font-size:12px; color:var(--ink3); display:flex; justify-content:space-between; gap:10px; }
.meta code { font:12px ui-monospace,"SF Mono",Menlo,monospace; }
.empty { padding:48px; text-align:center; color:var(--ink3); border:1px dashed var(--line); border-radius:14px; }
footer { padding:8px 0 40px; color:var(--ink3); font-size:12.5px; }
"""


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def render_index(pages: list[dict], built: dt.datetime) -> str:
    cards = []
    for p in pages:
        initials = "".join(w[0] for w in p["path"].strip("/").replace("_", "-").split("-") if w)[:3].upper()
        thumb = (f'<img src="{esc(p["image"])}" alt="" loading="lazy" decoding="async">' if p["image"]
                 else f'<span aria-hidden="true">{esc(initials)}</span>')
        when = dt.datetime.fromisoformat(p["updated"]).astimezone(TZ)
        cards.append(f"""
    <a class="card" href="{esc(p['path'])}">
      <div class="thumb">{thumb}</div>
      <div class="body">
        <h2>{esc(p['title'])}</h2>
        {f'<p>{esc(p["description"])}</p>' if p['description'] else ''}
        <div class="meta"><code>/{esc(p['path'])}</code><time datetime="{esc(p['updated'])}">Updated {when:%b} {when.day}, {when:%Y}</time></div>
      </div>
    </a>""")
    body = "".join(cards) or '\n    <div class="empty">No pages yet.</div>'
    n = len(pages)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>static.maxhe.org</title>
<meta name="description" content="Small, self-contained pages and tools.">
<meta name="robots" content="noindex, nofollow">
<meta name="color-scheme" content="light dark">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect x='4' y='4' width='10' height='10' rx='2' fill='%231d1c1a'/%3E%3Crect x='18' y='4' width='10' height='10' rx='2' fill='%23b8b3a8'/%3E%3Crect x='4' y='18' width='10' height='10' rx='2' fill='%23b8b3a8'/%3E%3Crect x='18' y='18' width='10' height='10' rx='2' fill='%23b8b3a8'/%3E%3C/svg%3E">
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>static.maxhe.org</h1>
      <p class="sub">Small, self-contained pages and tools.</p>
    </div>
    <nav><a href="https://maxhe.org/">maxhe.org</a><a href="{REPO_URL}">Source</a></nav>
  </header>
  <main class="grid">{body}
  </main>
  <footer>{n} page{'s' if n != 1 else ''} · rebuilt automatically on every push · last build {built:%b} {built.day}, {built:%Y}</footer>
</div>
</body>
</html>
"""


def render_404() -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Not found · static.maxhe.org</title>
<meta name="robots" content="noindex">
<meta name="color-scheme" content="light dark">
<style>{CSS} main {{ padding:18vh 0; }} h1 {{ font-size:28px; }}</style>
</head>
<body><div class="wrap"><main>
  <h1>Nothing here.</h1>
  <p class="sub">That page doesn't exist (or moved). <a href="/">See everything on static.maxhe.org →</a></p>
</main></div></body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="_site")
    out = (ROOT / ap.parse_args().out).resolve()
    if out == ROOT or ROOT not in out.parents and not str(out).startswith("/tmp") and not str(out).startswith("/private"):
        raise SystemExit(f"refusing to write to {out}")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    copied = 0
    for src in sorted(ROOT.rglob("*")):
        if src.is_file() and published(src) and out not in src.parents:
            dst = out / src.relative_to(ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1

    pages = collect_pages()
    built = dt.datetime.now(TZ)
    (out / "index.html").write_text(render_index(pages, built), encoding="utf-8")
    (out / "404.html").write_text(render_404(), encoding="utf-8")
    (out / "index.json").write_text(json.dumps({"built": built.isoformat(), "pages": pages}, indent=1), encoding="utf-8")
    print(f"published {copied} files, {len(pages)} page(s) on the index -> {out}")
    for p in pages:
        print(f"  /{p['path']:28s} {p['title']}  (updated {p['updated'][:10]}, image: {p['image'] or 'none'})")


if __name__ == "__main__":
    main()
