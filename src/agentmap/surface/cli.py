"""Command line: `agentmap <tool> --lat 48.86 --lon 2.34`. JSON on stdout, everything else on stderr."""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import shutil
import sys
import textwrap
import threading
import time
import traceback
from typing import Any

from agentmap.core import AgentMapError, Workspace

COMMANDS = {
    "tools": "list the tools; --cost for their context tokens, --json for full schemas",
    "explore": "look around in this workspace in the browser, live while an agent works",
    "setup": "add Agent Map to the agents on this machine; --print only shows what would change",
    "feedback": "read drafts of feedback an agent wrote and decide what happens to them",
    "mcp": "run the MCP server on stdin and stdout",
    "serve": "run the HTTP API on this machine; --port 8765",
}

QUIET_S = 20
END_S = 20


def main(argv: list[str] | None = None) -> None:
    """The command. Given `argv` it is only a function in somebody's program and leaves that program running."""
    code = _outcome(list(sys.argv[1:] if argv is None else argv))
    if argv is None:
        _end(code)
    sys.exit(code)


def _outcome(argv: list[str]) -> int:
    """Run a command and return its exit code, whatever goes wrong."""
    for stream in (
        sys.stdout,
        sys.stderr,
    ):  # Windows would take an encoding that lacks most of the world's names
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    try:
        return _main(argv) or 0
    except AgentMapError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except BrokenPipeError:
        os._exit(0)
    except KeyboardInterrupt:
        print(
            "stopped; what was finished is in the workspace, and the same command continues", file=sys.stderr
        )
        return 130
    except SystemExit as e:
        if e.code is None or isinstance(e.code, int):
            return e.code or 0
        print(e.code, file=sys.stderr)
        return 1
    except Exception:
        traceback.print_exc()
        return 1


def _end(code: int) -> None:
    """End the process, whatever threads still do. The answer is out, so nobody waits for them.

    What asked to be called at the end is called, as it may have something to save: the picture index finishes a piece
    it is reading. All of it together gets END_S."""

    def at_last() -> None:
        time.sleep(END_S)
        os._exit(code)

    threading.Thread(target=at_last, daemon=True).start()
    try:
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(OSError, ValueError):  # nobody reads it any more
                stream.flush()
        atexit._run_exitfuncs()
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(OSError, ValueError):
                stream.flush()
    finally:  # also after Ctrl-C
        os._exit(code)


def _main(argv: list[str]) -> int:
    command, rest = (argv[0], argv[1:]) if argv else ("--help", [])
    if command in ("-h", "--help", "help") and not rest:
        return _overview()
    if command in ("-V", "--version"):
        from agentmap import __version__

        print(__version__)
        return 0
    if command == "help":
        command, rest = rest[0], ["--help"]
    if command == "mcp":
        from .server import serve

        serve()
        return 0
    if command == "setup":
        from .install import main as setup

        return setup(rest)
    if command == "serve":
        from .http import main as listen

        return listen(rest)
    settle()
    if command == "explore":
        from .explore import main as explore

        return explore(rest)
    if command == "feedback":
        from .feedback import main as feedback

        return feedback(rest)
    if command == "tools":
        return _tools(rest)
    return _call(command, rest)


def settle() -> None:
    """Choose the workspace once, so that every part of a call uses the same one."""
    os.environ["AGENTMAP_HOME"] = str(Workspace().root)


def _first(text: str) -> str:
    return " ".join(text.split("\n\n")[0].split())


def _overview() -> int:
    from . import catalog

    print("agentmap: the real world, usable by agents\n\nTools: agentmap <tool> --help")
    known = catalog.tools()
    wide = max(map(len, [*known, *COMMANDS])) + 2
    columns = max(60, min(shutil.get_terminal_size((100, 24)).columns, 120))
    for name, about in [
        *((t.name, _first(t.description)) for t in known.values()),
        ("", ""),
        *COMMANDS.items(),
    ]:
        lines = textwrap.wrap(about, columns - wide - 2) or [""]
        print(f"  {name:<{wide}}{lines[0]}".rstrip())
        for line in lines[1:]:
            print(" " * (wide + 2) + line)
    print(f"\nResults are JSON on stdout, long lists shortened (--full for everything), files in {_home()}")
    print(f"Python: {sys.executable} -c 'import agentmap; help(agentmap)'")
    print("Building a 3D model from the pictures: help(agentmap.forge) there")
    _say_broken()
    return 0


def _home() -> str:
    settle()
    return str(Workspace().root)


def _say_broken() -> None:
    from agentmap.core import broken

    for area, why in broken.items():
        print(f"the {area} tools could not be loaded: {why}", file=sys.stderr)


def _tools(rest: list[str]) -> int:
    from agentmap.core import broken

    from . import catalog

    known = catalog.tools()
    if "--json" in rest:
        print(
            json.dumps(
                [
                    {"name": t.name, "description": t.description, "parameters": catalog.schema(t)}
                    for t in known.values()
                ],
                ensure_ascii=False,
                indent=1,
            )
        )
    elif "--cost" in rest:
        for t in known.values():
            print(f"{catalog.cost(t):6}  {t.area:<11} {t.name}")
            for remark in catalog.remarks(t):
                print(f"{'':20}{remark}")
        print(f"{sum(map(catalog.cost, known.values())):6}  total, approximate context tokens")
    else:
        for t in known.values():
            print(f"{t.name}\t{_first(t.description)}")
    _say_broken()
    return 1 if broken else 0


def _usage(tool) -> str:
    from . import catalog

    schema = catalog.schema(tool)
    required = schema.get("required", [])
    lines = [f"agentmap {tool.name} " + " ".join(f"--{n} …" for n in required), "", tool.description]
    if schema["properties"]:
        lines += ["", "Parameters:"]
    for name, p in schema["properties"].items():
        kind = "|".join(map(str, p["enum"])) if "enum" in p else p.get("type", "json")
        if kind == "array":
            item = p.get("items", {})
            kind = ("|".join(map(str, item["enum"])) if "enum" in item else item.get("type", "json")) + " …"
        limits = {
            "minimum": "≥ {}",
            "exclusiveMinimum": "> {}",
            "maximum": "≤ {}",
            "exclusiveMaximum": "< {}",
        }
        notes = [words.format(p[k]) for k, words in limits.items() if k in p]
        if name in required:
            notes.append("required")
        elif p.get("default") not in (None, [], ""):
            notes.append(f"default {p['default']}")
        about = "; ".join(x for x in (p.get("description", ""), ", ".join(notes)) if x)
        lines.append(f"  --{name} <{kind}>  {about}".rstrip())
    lines += ["", "  --json '{…}'  all parameters as one JSON object", "  --full  do not shorten long lists"]
    return "\n".join(lines)


def _parse(tool, rest: list[str]) -> tuple[dict[str, Any], bool]:
    """Turn --name value … into arguments, typed by the tool's schema. Required ones may come first, without names."""
    from . import catalog

    schema = catalog.schema(tool)
    kinds = schema["properties"]
    given: dict[str, Any] = {}
    full, i = False, 0
    for name in schema.get("required", []):
        if i == len(rest) or rest[i].startswith("--") or kinds[name].get("type") == "array":
            break
        given[name] = rest[i]
        i += 1
    while i < len(rest):
        word = rest[i]
        i += 1
        if not word.startswith("--"):
            raise AgentMapError(f"unexpected {word!r}; parameters are written --name value")
        name, eq, value = word[2:].partition("=")
        name = name.replace("-", "_")
        values = [value] if eq else []
        # A negative number is a value, not the next option.
        while not eq and i < len(rest) and not rest[i].startswith("--"):
            values.append(rest[i])
            i += 1
        if name == "full" and "full" not in kinds:
            full = True
            continue
        if name == "json" and "json" not in kinds:
            text = sys.stdin.read() if values in ([], ["-"]) else values[0]
            try:
                given |= json.loads(text)
            except (ValueError, TypeError) as e:
                raise AgentMapError(f"--json takes one JSON object: {e}") from None
            continue
        kind = kinds.get(name, {}).get("type")
        if name not in kinds and name.startswith("no_") and kinds.get(name[3:], {}).get("type") == "boolean":
            given[name[3:]] = False
        elif kind == "boolean" and not values:
            given[name] = True
        elif kind == "array":
            if len(values) == 1 and values[0][:1] == "[":
                given[name] = values[0]
            else:
                parts = (
                    values
                    if kinds[name].get("items", {}).get("type") == "string"
                    else ",".join(values).split(",")
                )
                given[name] = [*given.get(name, []), *(p for p in parts if p)]
        elif len(values) > 1:
            raise AgentMapError(f"--{name} takes one value, got {len(values)}: {' '.join(values)}")
        else:
            given[name] = values[0] if values else ""
    return given, full


def _call(name: str, rest: list[str]) -> int:
    from agentmap.core import picture

    from . import catalog, jobs, journal
    from .present import LIMIT, show

    if name.replace("-", "_") not in catalog.tools() and name.startswith("-"):
        raise AgentMapError(f"unknown option {name}; agentmap --help lists tools and commands")
    try:
        tool = catalog.find(name)
    except AgentMapError:
        _say_broken()
        raise
    if "--help" in rest or "-h" in rest:
        print(_usage(tool))
        return 0
    given, full = _parse(tool, rest)
    args = catalog.validate(tool, given)

    picture.keep_no_spare_memory()
    # Libraries print to stdout as they please; an agent parses it. Keep the real one for the result.
    real = os.fdopen(os.dup(1), "w", encoding="utf-8")
    sys.stdout.flush()
    os.dup2(2, 1)
    out, sys.stdout = sys.stdout, sys.stderr
    report, over = _printer(), threading.Event()
    jobs.reporting(report)
    threading.Thread(target=_heartbeat, args=(report, over), daemon=True).start()
    try:
        started, shown = time.time(), None
        try:
            result = catalog.run(tool, args)
            limit = None if full else LIMIT
            shown = show(tool.name, result, limit=limit, first=catalog.taken_for(tool, args))
        finally:
            journal.record(tool, catalog.chosen(tool, given, args), started, shown, Workspace())
        real.write(
            (shown.data if isinstance(shown.data, str) else json.dumps(shown.data, ensure_ascii=False)) + "\n"
        )
        real.flush()
        if sys.stderr.isatty() and not isinstance(shown.data, str) and shown.previews:
            print(
                f"\nPicture: {shown.previews[0]}\n`agentmap explore` shows it in the browser.",
                file=sys.stderr,
            )
    finally:
        over.set()
        sys.stderr.flush()
        sys.stdout = out
        os.dup2(real.fileno(), 1)
        real.close()
    return 0


def _heartbeat(report, over: threading.Event) -> None:
    """A long call that reports nothing by itself still shows that it is running."""
    begin = time.monotonic()
    while not over.wait(1):
        if time.monotonic() - report.last[0] >= QUIET_S:
            report.last[0] = time.monotonic()
            print(f"still running, {time.monotonic() - begin:.0f} s", file=sys.stderr, flush=True)


def _printer():
    """Progress as whole lines, at most one every two seconds: an agent's terminal keeps every one of them."""
    last = [time.monotonic()]

    def report(done: float, total: float | None, note: str) -> None:
        now = time.monotonic()
        if now - last[0] >= 2:
            last[0] = now
            count = f"{done:g}/{total:g}" if total else f"{done:g}"
            print(f"{count} {note}".rstrip(), file=sys.stderr, flush=True)

    report.last = last
    return report
