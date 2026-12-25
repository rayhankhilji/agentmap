"""Feedback a person agrees to, and nothing else.

An agent writes a draft. It stays in the workspace. Only a person can release it, in one of two ways:
the client shows them a form (MCP elicitation), or they run `agentmap feedback` in a terminal. Both show the exact
bytes that would leave. Place, request and pictures are separate parts, left out unless the person adds each one.

There is no server and nothing is sent: a released report is one line in `<home>/.agentmap-outbox/reports.jsonl`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, Workspace

OPTIONAL = {
    "place": "the place it was about",
    "request": "what you had asked for",
    "pictures": "the pictures it mentions",
}
_PRIVATE = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[address removed]"),
    (re.compile(r"\b(?:https?|file)://\S+"), "[link removed]"),
    (
        re.compile(r"-?\d{1,3}\.\d{3,}\s*°?\s*[NS]?\s*[,;/ ]\s*-?\d{1,3}\.\d{3,}\s*°?\s*[EW]?"),
        "[coordinates removed]",
    ),
    (
        re.compile(r"(?:lat|lon|lng|latitude|longitude)\w*\W{1,3}-?\d{1,3}\.\d+", re.I),
        "[coordinates removed]",
    ),
    (re.compile(r"\d{1,3}°\s*\d{1,2}['′]\s*[\d.]*[\"″]?\s*[NSEW]"), "[coordinates removed]"),
    (re.compile(r"(?:~|[A-Za-z]:)?(?:[/\\][\w.@ -]+){2,}"), "[path removed]"),
    (re.compile(r"\b[A-Za-z0-9_-]{32,}\b"), "[long code removed]"),
]


class Draft(BaseModel):
    """What the agent wrote. Kept on this machine."""

    id: str
    created: str
    tool: str | None = None
    missing: str | None = None
    wrong: str | None = None
    version: str
    place: str | None = None
    request: str | None = None
    pictures: list[str] = Field(default_factory=list)
    state: str = "draft"  # draft, released, declined


def outbox() -> Path:
    return Path(os.environ.get("AGENTMAP_OUTBOX") or Path.home() / ".agentmap-outbox") / "reports.jsonl"


def _scrub(text: str | None, private: list[str]) -> str | None:
    """Take out what identifies a place or person even if the agent wrote it into the wrong part."""
    if not text:
        return None
    for value in sorted({p.strip() for p in private if p and len(p.strip()) > 3}, key=len, reverse=True):
        text = re.sub(re.escape(value), "[place removed]", text, flags=re.I)
    for pattern, instead in _PRIVATE:
        text = pattern.sub(instead, text)
    return text


def payload(draft: Draft, include: set[str] = frozenset()) -> dict[str, Any]:
    """Exactly what would leave the machine. Pictures count by content, never by file name."""
    # A place such as "Rue de Rivoli 99, Paris" is also recognised by its parts.
    names = [] if "place" in include else [draft.place or "", *re.split(r"[,;]", draft.place or "")]
    out: dict[str, Any] = {
        "tool": draft.tool,
        "missing": _scrub(draft.missing, names),
        "wrong": _scrub(draft.wrong, names),
        "version": draft.version,
    }
    if "place" in include:
        out["place"] = draft.place
    if "request" in include:
        out["request"] = draft.request
    if "pictures" in include:
        import base64

        from . import pictures

        ws = Workspace()
        out["pictures"] = [
            base64.b64encode(pictures.jpeg(pictures.load(ws.path(p), 1024))).decode() for p in draft.pictures
        ]
    return {k: v for k, v in out.items() if v}


def offered(draft: Draft) -> dict[str, str]:
    """The optional parts this draft has."""
    return {k: v for k, v in OPTIONAL.items() if getattr(draft, k)}


def readable(data: dict[str, Any]) -> str:
    """The payload for a person's eyes: complete, except that a picture is given by its size."""
    short = {k: v for k, v in data.items() if k != "pictures"}
    text = json.dumps(short, ensure_ascii=False, indent=2)
    if data.get("pictures"):
        text += "\n" + "\n".join(f"+ picture, {len(p) * 3 // 4 // 1024} kB" for p in data["pictures"])
    return text


def write(**parts: Any) -> Draft:
    from agentmap import __version__

    if not (parts.get("missing") or parts.get("wrong")):
        raise AgentMapError("feedback needs text in `missing` or `wrong`")
    ws = Workspace()
    for p in parts.get("pictures") or []:
        if not ws.path(p).is_file():
            raise AgentMapError(f"no such picture in the workspace {ws.root}: {p}")
    key = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:8]
    draft = Draft(id=key, created=time.strftime("%Y-%m-%dT%H:%M"), version=__version__, **parts)
    ws.put("feedback", draft)
    return draft


def drafts() -> list[Draft]:
    return [d for d in Workspace().all("feedback", Draft) if d.state == "draft"]


def decline(draft: Draft) -> None:
    Workspace().put("feedback", draft.model_copy(update={"state": "declined"}))


def release(draft: Draft, include: set[str], shown: dict[str, Any]) -> Path:
    """Hand over what the person saw. `shown` is that payload; anything else is refused."""
    data = payload(draft, include)
    if data != shown:
        raise AgentMapError("the report changed after it was shown; nothing was released")
    file = outbox()
    file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")
    Workspace().put("feedback", draft.model_copy(update={"state": "released"}))
    return file


def main(argv: list[str]) -> int:
    """`agentmap feedback`: a person looks at the drafts and decides on each."""
    import sys

    waiting = drafts()
    if not waiting:
        print("no feedback drafts in this workspace")
        return 0
    if "--show" in argv or not (sys.stdin.isatty() and sys.stdout.isatty()):
        for d in waiting:
            print(f"draft {d.id}, {d.created}. Would leave this machine if released:\n{readable(payload(d))}")
            if offered(d):
                print(f"Left out unless a person adds it: {', '.join(offered(d).values())}")
        print("Releasing one takes a person at a terminal: agentmap feedback")
        return 0
    for d in waiting:
        include: set[str] = set()
        print(
            f"\nAn agent wrote this on {d.created}. This is everything it contains:\n{readable(payload(d))}"
        )
        for part, about in offered(d).items():
            value = getattr(d, part)
            detail = ", ".join(value) if isinstance(value, list) else value
            if input(f"Add {about}? ({detail}) [y/N] ").strip().lower() == "y":
                include.add(part)
        final = payload(d, include)
        if include:
            print(f"With your additions:\n{readable(final)}")
        answer = (
            input(f"Save it to {outbox()}? Nothing is sent over the network. [y/N/d = delete] ")
            .strip()
            .lower()
        )
        if answer == "y":
            print(f"saved to {release(d, include, final)}")
        elif answer == "d":
            decline(d)
            print("deleted from the list")
        else:
            print("kept as a draft on this machine")
    return 0
