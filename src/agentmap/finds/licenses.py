"""Turn the many ways archives write a licence into one `License`, and refuse to guess."""

from __future__ import annotations

import re

from agentmap.core import License

_CC = re.compile(r"creativecommons\.org/(licenses|publicdomain)/([a-z-]+)(?:/([\d.]+))?", re.I)
_SHORT = re.compile(r"^cc[ -](by(?:-nc)?(?:-nd|-sa)?)(?:[ -]([\d.]+))?", re.I)


def _cc(code: str, version: str | None, attribution: str | None) -> License:
    code, version = code.lower(), (version or "").strip(".")
    return License(
        id=f"CC-{code.upper()}" + (f"-{version}" if version else ""),
        url=f"https://creativecommons.org/licenses/{code}/{version}/" if version else None,
        attribution=attribution,
        share_alike="sa" in code.split("-"),
        commercial="nc" not in code.split("-"),
        derivatives="nd" not in code.split("-"),
    )


def parse(name: str | None = None, url: str | None = None, attribution: str | None = None) -> License:
    """Read a licence from its URL first, then its short name. Unknown stays unknown."""
    name, url = (name or "").strip(), (url or "").strip()
    found = _CC.search(url) or _CC.search(name)
    if found:
        family, code, version = found.group(1).lower(), found.group(2).lower(), found.group(3)
        if family == "licenses":
            return _cc(code, version, attribution)
        free = {"zero": "CC0-1.0", "mark": "PDM-1.0"}.get(code, "PDM-1.0")
        return License(id=free, url=url, attribution=attribution, commercial=True, derivatives=True)
    short = _SHORT.match(name)
    if short:
        return _cc(short.group(1), short.group(2), attribution)
    low = name.lower()
    if low.startswith(("cc0", "cc-zero")):
        return License(id="CC0-1.0", attribution=attribution, commercial=True, derivatives=True)
    if low.startswith(("public domain", "pd", "no known copyright", "no restrictions")):
        return License(
            id="public-domain", url=url or None, attribution=attribution, commercial=True, derivatives=True
        )
    if low.startswith(("fal", "free art")):
        return License(
            id="LAL-1.3", attribution=attribution, share_alike=True, commercial=True, derivatives=True
        )
    if low.startswith("gfdl"):
        return License(
            id="GFDL-1.2-or-later",
            attribution=attribution,
            share_alike=True,
            commercial=True,
            derivatives=True,
        )
    return License(id=name or "unknown", url=url or None, attribution=attribution)


def is_open(license: License) -> bool:
    """Whether the picture may be copied and adapted. Unknown counts as no."""
    return license.derivatives is True
