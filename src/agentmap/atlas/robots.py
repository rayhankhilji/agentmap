"""What a robots.txt permits, read as RFC 9309 says: with `*` and `$`, and the longest rule wins.

Python's own parser takes `Disallow: /*.gz$` for a plain path and so calls a closed file open.
"""

from __future__ import annotations

import re
from urllib.parse import unquote

from agentmap.core import http as web

# This program is written and run by AI agents. A host that shuts these out by name means us as well, whatever our
# User-Agent says.
AGENTS = ("claude-code", "claude-user", "claudebot", "claude-web", "anthropic-ai")


def _groups(text: str) -> list[tuple[set[str], list[tuple[bool, str]]]]:
    """Each group's names, and its rules as (allowed, path)."""
    groups: list[tuple[set[str], list[tuple[bool, str]]]] = []
    naming = False
    for line in text.lstrip("\ufeff").splitlines():
        key, colon, value = line.partition("#")[0].partition(":")
        key, value = key.strip().lower(), value.strip()
        if not colon:
            continue
        if key == "user-agent":
            if not naming:
                groups.append((set(), []))
            groups[-1][0].add(value.lower())
            naming = True
        elif key in ("allow", "disallow"):
            naming = False
            if groups and value:
                groups[-1][1].append((key == "allow", value))
    return groups


def _matches(rule: str, path: str) -> bool:
    end = rule.endswith("$")
    parts = (re.escape(unquote(p)) for p in rule.removesuffix("$").split("*"))
    return re.match(".*".join(parts) + (r"\Z" if end else ""), path, re.DOTALL) is not None


def permits(text: str, url: str) -> bool:
    """Whether this address is open to us under every name that we go by."""
    raw = web.httpx.URL(url).raw_path.decode()
    path, groups = unquote(raw), _groups(text)
    if raw == "/robots.txt":
        return True
    for name in (web.user_agent().split("/")[0].lower(), *AGENTS):
        mine = [rules for names, rules in groups if name in names]
        mine = mine or [rules for names, rules in groups if "*" in names]
        hits = [(len(rule), allowed) for rules in mine for allowed, rule in rules if _matches(rule, path)]
        if hits and not max(hits)[1]:  # of two equally long rules the one that allows counts
            return False
    return True
