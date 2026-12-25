"""Reading what archives write into their fields: text, dates and years."""

from __future__ import annotations

import html
import re
from datetime import UTC, datetime


def text(value: str | list[str] | None) -> str | None:
    """Plain text from HTML, entities and lists of lines."""
    if isinstance(value, list):
        value = "; ".join(str(v) for v in value)
    plain = html.unescape(re.sub(r"<[^>]+>", " ", str(value or "")))
    return re.sub(r"\s+", " ", plain).strip() or None


def when(written: str | None) -> datetime | None:
    """A datetime only when one whole day is stated. Archives store a bare year as its first of January."""
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})(?:[T ][\d:.]+Z?)?", written or "")
    try:
        day = datetime(*map(int, m.groups()), tzinfo=UTC) if m else None
    except ValueError:
        return None
    return day if day and (day.month, day.day) != (1, 1) else None


def in_years(written: str | None, years: tuple[int, int] | None) -> bool:
    """Whether a date as written can fall within `years`. No date, or no question, cannot rule it out."""
    found = [
        (int(y), int(y) + 9 if s else int(y)) for y, s in re.findall(r"(?<!\d)(\d{4})(s?)", written or "")
    ]
    if not years or not found:
        return True
    return min(a for a, _ in found) <= years[1] and max(b for _, b in found) >= years[0]


def known(extra: dict) -> dict:
    """Only the keys the archive filled."""
    return {k: v for k, v in extra.items() if v not in (None, "", [])}
