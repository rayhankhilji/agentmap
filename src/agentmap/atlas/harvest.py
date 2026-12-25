"""Keeps the atlas up to date from every source that permits it.

    python -m agentmap.atlas.harvest <atlas folder>              one round: ask every source that is due what is new
    python -m agentmap.atlas.harvest <atlas folder> --forever    a round a day, until stopped
    python -m agentmap.atlas.harvest <atlas folder> --status     what is known of each source, nothing is asked
    python -m agentmap.atlas.harvest <atlas folder> --allow NAME a person lifts the stop after a refusal

What it keeps to:
- Only positions, times, directions, sizes, licences and links are stored, never a picture.
- robots.txt of every host that is read is fetched before each round and obeyed.
- A refusal (status 401, 403, 451, a firewall's page, robots.txt) stops that source for good. Only a person lifts it.
  A server that is down is not a refusal: it is asked again at the next round. The same holds for one that says "too
  many requests" (429): that ends the round for this source at once.
- A changed source is read again as a whole and its layer replaced, so what the source deleted is gone here too. The
  old layer answers until the new one is complete. An interrupted reading goes on where it stopped.
- Nothing in a country listed in `left_out` is kept. A country newly listed there is taken out of every layer at the
  next round; when one is let back in, the sources are read again.
- One request at a time per source except Panoramax, whose export is made for this; rates are those of `core.http`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import traceback
import urllib.robotparser
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from agentmap.core import AgentMapError
from agentmap.core import http as web

from .build import apply_left_out
from .layout import bytes_of, layers_in
from .left_out import LEFT_OUT
from .remote import REFUSALS, Refused, RemoteFile

FREE_GB = 20  # room that a round needs: the largest layer twice, and its pieces


@dataclass(frozen=True)
class Source:
    name: str
    licence: str
    every: int  # days between two questions
    reads: tuple[str, ...]  # addresses, one per host and path, looked up in robots.txt
    version: Callable[[], object]  # what is there now, small and comparable as JSON
    build: Callable[[Path], dict]  # makes the layer anew and returns its manifest


def _panoramax_version():
    from .sources import panoramax

    f = RemoteFile(panoramax.URL)
    return {"etag": f.etag, "modified": f.modified}


def _panoramax_build(atlas: Path) -> dict:
    from .build import build_panoramax

    return build_panoramax(atlas)


def _vegbilder_version():
    from .sources import vegbilder

    service = vegbilder.Service(vegbilder.URL, "vegbilder_1_0")
    return {str(y): service.hits(vegbilder.layer_name(y)) for y in vegbilder.years(service)}


def _vegbilder_build(atlas: Path) -> dict:
    from .sources import vegbilder

    years = vegbilder.years(vegbilder.Service(vegbilder.URL, "vegbilder_1_0"))
    return vegbilder.build(atlas, years)


def _chania_version():
    from .sources import chania

    service = chania.Service(chania.URL, "chaniavec")
    return {name: service.hits(layer) for name, (layer, _) in chania.LAYERS.items()}


def _chania_build(atlas: Path) -> dict:
    from .sources import chania

    return chania.build(atlas)


def _osv5m_version():
    from .sources import osv5m

    return {split: RemoteFile(f"{osv5m.BASE}{split}.csv").etag for split in osv5m.ZIPS}


def _osv5m_build(atlas: Path) -> dict:
    from .sources import osv5m

    made = osv5m.build(atlas)
    shutil.rmtree(atlas / osv5m.NAME / "pieces")
    return made


SOURCES = (
    Source(
        "panoramax",
        "per picture: Licence Ouverte 2.0 or CC BY-SA 4.0",
        1,
        ("https://api.panoramax.xyz/data/geoparquet/panoramax.parquet",),
        _panoramax_version,
        _panoramax_build,
    ),
    Source(
        "vegbilder",
        "NLOD 2.0",
        7,
        ("https://ogckart-sn1.atlas.vegvesen.no/vegbilder_1_0/ows",),
        _vegbilder_version,
        _vegbilder_build,
    ),
    Source(
        "chania",
        "CC BY 4.0",
        30,
        ("https://gisservices.chania.gr/geoserver/wfs",),
        _chania_version,
        _chania_build,
    ),
    Source(
        "osv5m",
        "CC BY-SA 4.0",
        30,
        ("https://huggingface.co/datasets/osv5m/osv5m/resolve/main/train.csv",),
        _osv5m_version,
        _osv5m_build,
    ),
)
# Known, and left alone until somebody outside this program has said yes.
WAITING = {
    "mapillary": "no planet run without a written yes",
    "kartaview": "no list to download; at 100 questions an hour it would take years; an export or consent is needed",
    "kentucky": "asked for a bulk export; nothing is read in bulk before the answer",
}


def ask_robots(url: str) -> None:
    """Raise if robots.txt of this host keeps us away from this address (RFC 9309)."""
    parts = web.httpx.URL(url)
    response = web.client().get(f"{parts.scheme}://{parts.host}/robots.txt")
    if response.status_code in REFUSALS:
        raise Refused(f"{parts.host} refuses its robots.txt ({response.status_code})")
    if response.status_code >= 500 or response.status_code == 429:
        raise AgentMapError(f"{parts.host} cannot show its robots.txt now ({response.status_code})")
    if response.status_code != 200:
        return
    rules = urllib.robotparser.RobotFileParser()
    rules.parse(response.text.splitlines())
    if not rules.can_fetch(web.user_agent(), url):
        raise Refused(f"robots.txt of {parts.host} does not allow {parts.path}")


class State:
    """What is remembered of each source between rounds, in harvest.json; every round's result in harvest.jsonl."""

    def __init__(self, atlas: Path):
        self.path, self.log = atlas / "harvest.json", atlas / "harvest.jsonl"
        self.of: dict[str, dict] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.of, indent=1, ensure_ascii=False))
        tmp.replace(self.path)

    def rounds(self) -> list[dict]:
        return [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []

    def add(self, entry: dict) -> None:
        with self.log.open("a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def pictures_in(atlas: Path) -> dict[str, int]:
    """Pictures by source, without second uploads of the same exposure."""
    out = {}
    for layer in layers_in(atlas):
        m = json.loads((layer / "manifest.json").read_text())
        out[layer.name] = m["pictures"] - m["copies"]
    return out


def street_km(atlas: Path) -> dict[str, float]:
    """Kilometres of distinct street with a picture, and of these the walkable ones."""
    from .coverage import measure

    table = measure(atlas)
    tmp = atlas / "coverage.tmp"
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(atlas / "coverage.parquet")
    total = {n: float(table[n].to_numpy().astype(float).sum()) / 1000 for n in ("walk", "photo")}
    return {"any": total["walk"] + total["photo"], "walk": total["walk"]}


def lifted(layer: Path) -> bool:
    """Was a country let back in since this layer was read?"""
    path = layer / "manifest.json"
    return path.exists() and bool(set(json.loads(path.read_text()).get("left_out", ())) - set(LEFT_OUT))


def ids_in(layer: Path) -> np.ndarray:
    """A sorted number of 64 bits for every picture of a layer, to compare two states of it."""
    if not (layer / "manifest.json").exists():
        return np.empty(0, np.uint64)
    out = []
    for f in json.loads((layer / "manifest.json").read_text())["files"]:
        raw = bytes_of(pq.read_table(layer / "data" / f["name"], columns=["id"]).combine_chunks()["id"])
        rows = raw.view(np.uint8).reshape(f["rows"], -1)
        rows = np.pad(rows, ((0, 0), (0, -rows.shape[1] % 8)))
        number = np.zeros(len(rows), np.uint64)
        for word in rows.view("<u8").T:
            number = (number ^ word) * np.uint64(0x9E3779B97F4A7C15)
            number ^= number >> np.uint64(29)
        out.append(number)
    return np.sort(np.concatenate(out))


def compare(old: np.ndarray, new: np.ndarray) -> dict[str, int]:
    """How many pictures are only in the new state, and only in the old one."""
    if not len(old) or not len(new):
        return {"added": len(new), "removed": len(old)}
    at = np.minimum(np.searchsorted(old, new), len(old) - 1)
    stayed = int((old[at] == new).sum())
    return {"added": len(new) - stayed, "removed": len(old) - stayed}


def visit(source: Source, atlas: Path, state: State, now: datetime) -> bool:
    """Ask one source, read it if something changed. True if its layer is new."""
    s = state.of.setdefault(source.name, {})
    if "stopped" in s:
        return False
    again = lifted(atlas / source.name)
    if (
        not again
        and "checked" in s
        and now - datetime.fromisoformat(s["checked"]) < timedelta(days=source.every, hours=-1)
    ):
        return False
    try:
        for url in source.reads:
            ask_robots(url)
        version = source.version()
        changed = again or s.get("version") != version or not (atlas / source.name / "manifest.json").exists()
        if changed:
            if shutil.disk_usage(atlas).free < FREE_GB * 1e9:
                raise AgentMapError(f"less than {FREE_GB} GB free, not read")
            old = ids_in(atlas / source.name)
            source.build(atlas)
            s["updated"] = now.isoformat(timespec="seconds")
            s["last_change"] = compare(old, ids_in(atlas / source.name))
        # The version from before the reading: what came in meanwhile is found next time.
        s |= {"version": version, "checked": now.isoformat(timespec="seconds")}
        s.pop("failed", None)
        return changed
    except Refused as e:
        s["stopped"] = {"on": now.isoformat(timespec="seconds"), "why": str(e)}
    except Exception as e:  # one source in trouble must not keep the others from being asked
        traceback.print_exc()
        s["failed"] = {"on": now.isoformat(timespec="seconds"), "why": str(e)}
    finally:
        state.save()
    return False


def sentence(entry: dict, before: dict | None, today: date) -> str:
    """The one line of a round."""
    now, km = sum(entry["pictures"].values()), entry["km"]
    total = f"{now:,} pictures on {km['any']:,.0f} km of street, {km['walk']:,.0f} km of them walkable"
    trouble = "".join(f" {name} {what}." for name, what in entry["trouble"].items())
    if before is None:
        return f"First count: {total}.{trouble}"
    day = datetime.fromisoformat(before["at"]).date()
    since = (
        "yesterday"
        if today - day == timedelta(days=1)
        else f"{day:%-d %B %Y}"
        if day != today
        else "this morning"
    )
    more = now - sum(before["pictures"].values())
    far = km["any"] - before["km"]["any"]
    return f"Since {since}: {more:+,} pictures, {far:+,.0f} km of street. In all: {total}.{trouble}"


def go(atlas: Path, sources=SOURCES, now: datetime | None = None, measure=street_km) -> str:
    now = now or datetime.now(UTC)
    state = State(atlas)
    rounds = state.rounds()
    new = [apply_left_out(layer) is not None for layer in layers_in(atlas)]
    new += [visit(source, atlas, state, now) for source in sources]
    km = measure(atlas) if any(new) or not rounds else rounds[-1]["km"]
    trouble = {}
    for name, s in state.of.items():
        if "stopped" in s:
            trouble[name] = f"refused us on {s['stopped']['on'][:10]} and waits for a person"
        elif "failed" in s:
            trouble[name] = f"could not be read this time ({s['failed']['why']})"
    entry = {
        "at": now.isoformat(timespec="seconds"),
        "pictures": pictures_in(atlas),
        "km": km,
        "trouble": trouble,
    }
    earlier = [r for r in rounds if datetime.fromisoformat(r["at"]).date() < now.date()] or rounds
    line = sentence(entry, earlier[-1] if earlier else None, now.date())
    state.add(entry | {"line": line})
    return line


def status(atlas: Path) -> str:
    state, have = State(atlas), pictures_in(atlas)
    out = []
    for source in SOURCES:
        s = state.of.get(source.name, {})
        say = (
            f"STOPPED on {s['stopped']['on'][:10]}: {s['stopped']['why']}"
            if "stopped" in s
            else f"asked {s.get('checked', 'never')[:10]}, every {source.every} days"
        )
        failed = f"; last failure: {s['failed']['why']}" if "failed" in s else ""
        if change := s.get("last_change"):
            say += f"; last change {s['updated'][:10]}: +{change['added']:,} -{change['removed']:,}"
        out.append(f"{source.name:10} {have.get(source.name, 0):>13,}  {source.licence}; {say}{failed}")
    return "\n".join(out + [f"{name:10} {'-':>13}  waiting: {why}" for name, why in WAITING.items()])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("atlas", type=Path)
    p.add_argument("--forever", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--allow", metavar="NAME")
    a = p.parse_args()
    if a.allow:
        state = State(a.atlas)
        if "stopped" not in state.of.get(a.allow, {}):
            p.error(f"{a.allow} is not stopped")
        del state.of[a.allow]["stopped"]
        state.save()
    if a.status or a.allow:
        print(status(a.atlas))
        return
    while True:
        began = time.time()
        print(go(a.atlas), flush=True)
        if not a.forever:
            return
        time.sleep(max(60, 86_400 - (time.time() - began)))


if __name__ == "__main__":
    main()
