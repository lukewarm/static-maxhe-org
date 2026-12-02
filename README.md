# static.maxhe.org

Small, self-contained pages, published by GitHub Pages at `https://static.maxhe.org/<folder>/`.

## Adding a page
Create a top-level folder with an `index.html` and push. That's it: the
[workflow](.github/workflows/pages.yml) runs [`build_site.py`](.github/build_site.py), which
copies the folders and regenerates the index at <https://static.maxhe.org/>. Each card uses:

| Card field | Taken from the page's `index.html` / folder |
|---|---|
| Title | `<title>` |
| Description | `<meta name="description">` |
| Image | `<meta property="og:image">` or a `preview.jpg` / `.png` / `.webp` file |
| Updated | last git commit touching the folder |

- An empty `.unlisted` file in a folder publishes it without listing it.
- Not published: dot-files, anything starting with `_`, `pipeline/` source folders, `README.md`.
- Local preview: `python3 .github/build_site.py --out _site && open _site/index.html`

DNS: Cloudflare `CNAME static → lukewarm.github.io` (proxied); custom domain set in the repo's Pages settings.

## Pages
- [`1206-birch-exterior/`](1206-birch-exterior/): exterior paint study for 1206 Birch.
