"""Comparing names across scripts, accents and little words."""

from __future__ import annotations

import re
import unicodedata

_GAPS = re.compile(r"[\W_]+")
_LITTLE = set(
    "the of a an al as ar an ad at el de des du la le les l d di da do dos della und der die das".split()
)


def fold(text: str) -> str:
    """Lower case without accents, vowel marks or punctuation, for comparing names in any script."""
    if not text.isascii():
        text = "".join(
            c for c in unicodedata.normalize("NFKD", text).casefold() if not unicodedata.combining(c)
        )
    return _GAPS.sub(" ", text.lower()).strip()


def words(text: str) -> set[str]:
    """The words that tell names apart; articles only if there is nothing else."""
    everything = set(fold(text).split())
    return everything - _LITTLE or everything


def agree(asked: str, name: str, ignore: tuple[str, ...] = ()) -> float:
    """How far two names consist of the same words, 0 to 1. Extra words count against it on either side."""
    left, right = words(asked), words(name)
    if ignore:
        right = right - {w for n in ignore for w in words(n)} or right
    return 2 * len(left & right) / (len(left) + len(right)) if left and right else 0.0
