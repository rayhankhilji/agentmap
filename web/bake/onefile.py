"""Put the street page and everything it needs into one HTML file that opens offline with a double click.

    python web/bake/onefile.py web/demo/lille OUT.html

Standard library only. `web/demo/lille` is what street.py wrote.
"""

import base64
import json
import re
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent
KIND = {".webp": "image/webp", ".gz": "application/gzip", ".json": "application/json", ".txt": "text/plain;charset=utf-8", ".js": "text/javascript", ".woff2": "font/woff2"}  # fmt: skip


def inside(p: Path) -> str:
    return f"data:{KIND[p.suffix]};base64,{base64.b64encode(p.read_bytes()).decode()}"


def once(pattern: str, new: str, text: str) -> str:
    text, n = re.subn(pattern, lambda _: new, text)
    assert n == 1, (pattern, n)
    return text


def page(data: Path) -> str:
    css = (WEB / "css/street.css").read_text()
    css = once(r"@import url\(site\.css\);", (WEB / "css/site.css").read_text(), css)
    css = re.sub(r"url\(\.\./(fonts/[^)]+)\)", lambda m: f"url({inside(WEB / m[1])})", css)
    css = re.sub(r"[^}]*\{[^}]*url\(\.\./img/[^}]*\}", "", css)  # pictures of the front page
    js = (WEB / "js/street.js").read_text()
    js = once(r"import \* as T from '\.\./vendor/three\.module\.min\.js'\n", "const T = THREE_INSIDE\n", js)
    three = (WEB / "vendor/three.module.min.js").read_text()
    body, names = re.fullmatch(r"(.*)export\{([^}]*)\};?\s*", three, re.S).groups()
    names = [n.split(" as ") for n in names.split(",")]
    three = f"globalThis.THREE_INSIDE = (() => {{{body}\nreturn {{{','.join(f'{n[-1]}:{n[0]}' for n in names)}}}}})()"
    assert "</script" not in three + js
    files = json.dumps({p.name: inside(p) for p in sorted(data.iterdir()) if p.suffix in KIND})
    html = (WEB / "street/index.html").read_text()
    html = once(r'<link rel="preload".*\n', "", html)
    html = once(r'<link rel="stylesheet".*>', f"<style>{css}</style>", html)
    html = once(r'<script type="module".*</script>', f"<script>STREET_FILES={files}</script>\n<script>{three}</script>\n<script type=\"module\">{js}</script>", html)
    assert "../css" not in html and "url(../" not in html
    return html


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.write_text(page(Path(sys.argv[1])))
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB")
