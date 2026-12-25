"""`agentmap setup`: register the MCP server in the agents installed on this machine.

A config file is changed by a small text edit, never rewritten: comments, order and formatting stay. Every edit is
parsed again and compared with the expected result before it is saved; anything unexpected leaves the file alone.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

NAME = "agentmap"
SOURCE = "git+https://github.com/rayhankhilji/agentmap"
NETWORK = ("HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "UV_SYSTEM_CERTS")


class SetupError(Exception):
    """Something the person has to know; the text says what happened."""


# --- the machine -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Machine:
    """Where things are. Built from the real machine, or from a fake home in tests."""

    os: str  # "darwin", "win32" or "linux"
    home: Path
    env: dict[str, str]
    cwd: Path

    @classmethod
    def here(cls) -> Machine:
        system = sys.platform if sys.platform in ("darwin", "win32") else "linux"
        return cls(system, Path.home(), dict(os.environ), Path.cwd())

    def folder(self, variable: str, *default: str) -> Path:
        """The folder an environment variable names, or a default below the home folder."""
        value = self.env.get(variable, "").strip()
        return Path(value).expanduser() if value else self.home.joinpath(*default)

    def appdata(self) -> Path:
        return self.folder("APPDATA", "AppData", "Roaming")

    def config(self) -> Path:
        """Where most programs keep their settings: %APPDATA% on Windows, ~/.config elsewhere."""
        return self.appdata() if self.os == "win32" else self.home / ".config"

    def program(self, name: str) -> str | None:
        extra = [self.home / ".local" / "bin", Path("/opt/homebrew/bin"), Path("/usr/local/bin")]
        path = os.pathsep.join([self.env.get("PATH", ""), *(str(p) for p in extra)])
        return shutil.which(name, path=path)

    def app(self, name: str) -> bool:
        folders = [Path("/Applications"), self.home / "Applications"]
        return self.os == "darwin" and any((f / f"{name}.app").exists() for f in folders)

    def short(self, path: Path) -> str:
        try:
            return str(Path("~") / path.relative_to(self.home))
        except ValueError:
            return str(path)


def _run(args: list[str], *, timeout: float = 300, stdin: str = "") -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            args,
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        raise SetupError(f"{Path(args[0]).name} did not finish within {timeout:.0f} s") from e
    except OSError as e:
        raise SetupError(f"could not run {args[0]}: {e}") from e


# --- the clients -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Client:
    key: str
    label: str
    path: Callable[[Machine], Path]
    found: Callable[[Machine], bool]
    after: str  # what it takes for the client to notice
    table: str = "mcpServers"
    project: str | None = None  # file below the project folder
    extra: dict[str, Any] = field(default_factory=dict)  # fields besides command and args, user level only


def _claude_desktop(m: Machine) -> Path:
    file = "claude_desktop_config.json"
    if m.os == "darwin":
        return m.home / "Library" / "Application Support" / "Claude" / file
    if m.os == "win32":
        # The packaged (MSIX) app reads a private copy of %APPDATA%; the plain folder is ignored there.
        packages = m.folder("LOCALAPPDATA", "AppData", "Local") / "Packages"
        for package in sorted(packages.glob("Claude_*")):
            return package / "LocalCache" / "Roaming" / "Claude" / file
        return m.appdata() / "Claude" / file
    return m.folder("XDG_CONFIG_HOME", ".config") / "Claude" / file


def _claude_code(m: Machine) -> Path:
    return m.folder("CLAUDE_CONFIG_DIR") / ".claude.json"


def _zed(m: Machine) -> Path:
    if m.os == "win32":
        return m.appdata() / "Zed" / "settings.json"
    if m.os == "darwin":
        return m.home / ".config" / "zed" / "settings.json"
    return m.folder("XDG_CONFIG_HOME", ".config") / "zed" / "settings.json"


def _vscode_or_copilot(m: Machine) -> bool:
    return bool(m.program("code") or m.program("copilot") or m.app("Visual Studio Code")) or any(
        p.is_dir() for p in (m.home / ".vscode", m.folder("COPILOT_HOME", ".copilot"))
    )


def _cline(m: Machine) -> Path:
    return m.folder("CLINE_MCP_SETTINGS_PATH", ".cline", "data", "settings", "cline_mcp_settings.json")


CLIENTS = [
    Client(
        "claude",
        "Claude Code",
        _claude_code,
        lambda m: bool(m.program("claude")) or _claude_code(m).exists(),
        "in sessions started from now on",
        project=".mcp.json",
        extra={"type": "stdio"},
    ),
    Client(
        "claude-desktop",
        "Claude Desktop",
        _claude_desktop,
        lambda m: _claude_desktop(m).parent.is_dir() or m.app("Claude"),
        "after quitting Claude Desktop completely and opening it again",
    ),
    Client(
        "cursor",
        "Cursor",
        lambda m: m.home / ".cursor" / "mcp.json",
        lambda m: (m.home / ".cursor").is_dir() or bool(m.program("cursor")) or m.app("Cursor"),
        "after restarting Cursor",
        project=".cursor/mcp.json",
        extra={"type": "stdio"},
    ),
    Client(
        "vscode",
        "VS Code and Copilot CLI",
        lambda m: m.folder("COPILOT_HOME", ".copilot") / "mcp-config.json",
        _vscode_or_copilot,
        "after reloading the VS Code window, and in new Copilot CLI sessions",
        project=".mcp.json",
        extra={"type": "stdio", "tools": ["*"]},
    ),
    Client(
        "codex",
        "Codex",
        lambda m: m.folder("CODEX_HOME", ".codex") / "config.toml",
        lambda m: m.folder("CODEX_HOME", ".codex").is_dir() or bool(m.program("codex")),
        "in sessions started from now on; the desktop app and IDE extension after a restart",
        table="mcp_servers",
        project=".codex/config.toml",
    ),
    Client(
        "gemini",
        "Gemini CLI",
        lambda m: m.folder("GEMINI_CLI_HOME") / ".gemini" / "settings.json",
        lambda m: (
            bool(m.program("gemini")) or (m.folder("GEMINI_CLI_HOME") / ".gemini/settings.json").exists()
        ),
        "in sessions started from now on",
        project=".gemini/settings.json",
    ),
    Client(
        "windsurf",
        "Windsurf (Cascade)",
        lambda m: m.home / ".codeium" / "windsurf" / "mcp_config.json",
        lambda m: (m.home / ".codeium" / "windsurf").is_dir(),
        "after a restart, or Refresh in its MCP settings",
    ),
    Client(
        "devin",
        "Devin Desktop and CLI",
        lambda m: m.config() / "devin" / "mcp_config.json",
        lambda m: (m.config() / "devin").is_dir() or bool(m.program("devin")) or m.app("Devin"),
        "in sessions started from now on",
        project=".devin/mcp_config.json",
    ),
    Client(
        "zed",
        "Zed",
        _zed,
        lambda m: _zed(m).parent.is_dir() or m.app("Zed"),
        "at once",
        table="context_servers",
        project=".zed/settings.json",
    ),
    Client(
        "cline",
        "Cline",
        _cline,
        lambda m: _cline(m).parent.is_dir() or (m.home / ".cline").is_dir() or bool(m.program("cline")),
        "at once in the editor, in new sessions of its command line",
    ),
]
ALIASES = {
    "claude-code": "claude",
    "copilot": "vscode",
    "code": "vscode",
    "vs-code": "vscode",
    "gemini-cli": "gemini",
    "codex-cli": "codex",
}


# --- JSON with comments and trailing commas ---------------------------------------------------------------------------


@dataclass
class _Node:
    value: Any
    start: int
    end: int
    members: list[_Member] | None = None  # only for objects


@dataclass
class _Member:
    key: str
    start: int  # of the key
    node: _Node
    comma: int | None = None  # position of the comma after the value


_SPACE = re.compile(r"(?:\s++|//[^\n]*+|/\*.*?\*/)*+", re.DOTALL)
_SCALAR = re.compile(r'"(?:[^"\\\x00-\x1f]|\\.)*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null')


def _parse(text: str) -> _Node:
    """Read JSON, keeping where every object member stands."""

    def space(i: int) -> int:
        return _SPACE.match(text, i).end()  # type: ignore[union-attr]

    def fail(i: int, what: str) -> SetupError:
        return SetupError(f"line {text.count(chr(10), 0, i) + 1}: {what}")

    def value(i: int) -> _Node:
        opening = text[i : i + 1]
        if opening == "{":
            return items(i, "}")
        if opening == "[":
            return items(i, "]")
        match = _SCALAR.match(text, i)
        if not match:
            raise fail(i, "not valid JSON")
        try:
            return _Node(json.loads(match.group()), i, match.end())
        except ValueError as e:
            raise fail(i, "not valid JSON") from e

    def items(start: int, closing: str) -> _Node:
        members: list[_Member] = []
        values: list[Any] = []
        i = space(start + 1)
        while text[i : i + 1] != closing:
            key = ""
            begin = i
            if closing == "}":
                name = value(i)
                if not isinstance(name.value, str):
                    raise fail(i, "not valid JSON")
                key = name.value
                if any(m.key == key for m in members):
                    raise fail(i, f'"{key}" appears twice')
                i = space(name.end)
                if text[i : i + 1] != ":":
                    raise fail(i, "a colon is missing")
                i = space(i + 1)
            node = value(i)
            i = space(node.end)
            comma = i if text[i : i + 1] == "," else None
            values.append(node.value)
            if closing == "}":
                members.append(_Member(key, begin, node, comma))
            if comma is not None:
                i = space(i + 1)
            elif text[i : i + 1] != closing:
                raise fail(i, "a comma or closing bracket is missing")
        if closing == "]":
            return _Node(values, start, i + 1)
        return _Node({m.key: m.node.value for m in members}, start, i + 1, members)

    try:
        root = value(space(0))
    except RecursionError as e:
        raise SetupError("nested too deeply") from e
    if space(root.end) != len(text):
        raise fail(root.end, "text after the end of the JSON value")
    return root


def _indent_at(text: str, position: int) -> str:
    line = text[text.rfind("\n", 0, position) + 1 :]
    return line[: len(line) - len(line.lstrip(" \t"))]


def _set(text: str, path: list[str], new: Any) -> str:
    """Put one value at a path. Members that are already there keep their text."""
    node = _parse(text)
    while True:
        if node.members is None:
            raise SetupError(f'"{path[0]}" cannot be added: its place in the file is not an object')
        match = next((m for m in node.members if m.key == path[0]), None)
        if match is None:
            break
        node, path = match.node, path[1:]
        if not path:
            return text[: node.start] + json.dumps(new, ensure_ascii=False) + text[node.end :]
    for key in reversed(path[1:]):
        new = {key: new}
    key = json.dumps(path[0], ensure_ascii=False)
    members, close = node.members, node.end - 1
    newline = "\r\n" if "\r\n" in text else "\n"
    outer = _indent_at(text, node.start)
    unit = next((m.group(1) for m in [re.search(r"\n([ \t]+)[^\s/*]", text)] if m), "  ")

    if members and "\n" not in text[node.start : node.end]:  # everything on one line: stay on it
        last = members[-1]
        at = last.node.end if last.comma is None else last.comma + 1
        return f"{text[:at]}{',' if last.comma is None else ''} {key}: {json.dumps(new, ensure_ascii=False)}{text[at:]}"

    inner = _indent_at(text, members[-1].start) if members else outer + unit
    if members and inner == outer:
        inner = outer + unit
    body = json.dumps(new, ensure_ascii=False, indent=unit).replace("\n", newline + inner)
    at = len(text[:close].rstrip())
    tail = text[at:close] if "\n" in text[at:close] else newline + outer
    trailing = "," if members and members[-1].comma is not None else ""
    text = f"{text[:at]}{newline}{inner}{key}: {body}{trailing}{tail}{text[close:]}"
    if members and members[-1].comma is None:
        end = members[-1].node.end
        text = f"{text[:end]},{text[end:]}"
    return text


def _drop(text: str, path: list[str]) -> str:
    node = _parse(text)
    for key in path[:-1]:
        node = next(m.node for m in node.members or [] if m.key == key)
    members = node.members or []
    index = next(i for i, m in enumerate(members) if m.key == path[-1])
    gone = members[index]
    end = gone.node.end if gone.comma is None else gone.comma + 1
    start = len(text[: gone.start].rstrip(" \t"))
    if text[:start].endswith("\n"):  # the member had lines of its own
        start = len(text[:start].removesuffix("\n").removesuffix("\r"))
    else:
        start = gone.start
    text = text[:start] + text[end:]
    if gone.comma is None and index and members[index - 1].comma is not None:
        comma = members[index - 1].comma or 0
        text = text[:comma] + text[comma + 1 :]
    return text


class Json:
    @staticmethod
    def load(text: str) -> dict[str, Any]:
        value = _parse(text).value if _SPACE.fullmatch(text) is None else {}
        if not isinstance(value, dict):
            raise SetupError("the file does not hold a JSON object")
        return value

    @staticmethod
    def put(text: str, table: str, old: dict[str, Any] | None, new: dict[str, Any]) -> str:
        if _SPACE.fullmatch(text) is not None:
            text += "{}\n"
        if old is None:
            return _set(text, [table, NAME], new)
        for key, value in new.items():
            if isinstance(value, dict) and isinstance(old.get(key), dict):
                for name, inner in value.items():
                    if old[key].get(name) != inner:
                        text = _set(text, [table, NAME, key, name], inner)
            elif key not in old or old[key] != value:
                text = _set(text, [table, NAME, key], value)
        return text

    @staticmethod
    def drop(text: str, table: str) -> str:
        return _drop(text, [table, NAME])

    @staticmethod
    def snippet(table: str, entry: dict[str, Any]) -> str:
        return json.dumps({table: {NAME: entry}}, indent=2, ensure_ascii=False)


# --- TOML -------------------------------------------------------------------------------------------------------------


class Toml:
    @staticmethod
    def load(text: str) -> dict[str, Any]:
        try:
            return tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            raise SetupError(str(e)) from e

    @staticmethod
    def snippet(table: str, entry: dict[str, Any]) -> str:
        return "\n".join([f"[{table}.{NAME}]", *(f"{k} = {Toml._value(v)}" for k, v in entry.items())])

    @staticmethod
    def _value(value: Any) -> str:
        if isinstance(value, dict):
            return "{ " + ", ".join(f"{k} = {Toml._value(v)}" for k, v in value.items()) + " }"
        return json.dumps(value, ensure_ascii=False)  # a JSON string or list of strings is also valid TOML

    @staticmethod
    def _sections(text: str, table: str) -> list[tuple[int, int, bool]]:
        """Start, end and whether it is the entry itself, for our table and the tables below it."""
        header = re.compile(rf"\s*\[\s*{table}\s*\.\s*([\"']?){NAME}\1\s*([.\]])")
        sections, start, own, position = [], None, False, 0
        for line in text.splitlines(keepends=True):
            if line.lstrip().startswith("["):
                if start is not None:
                    sections.append((start, position, own))
                match = header.match(line)
                start, own = (position, match.group(2) == "]") if match else (None, False)
            position += len(line)
        if start is not None:
            sections.append((start, position, own))
        return sections

    @classmethod
    def put(cls, text: str, table: str, old: dict[str, Any] | None, new: dict[str, Any]) -> str:
        newline = "\r\n" if "\r\n" in text else "\n"
        if old is None:
            before = "" if not text.strip() else text.rstrip() + newline * 2
            return before + cls.snippet(table, new).replace("\n", newline) + newline
        own = [s for s in cls._sections(text, table) if s[2]]
        if not own:
            raise SetupError("the existing entry is written in a form this command does not edit")
        start, end, _ = own[0]
        section = text[start:end]
        for key, value in new.items():
            if old.get(key) == value:
                continue
            line = f"{key} = {cls._value(value)}"
            if key in old:
                section = re.sub(
                    rf"(?m)^[ \t]*{key}[ \t]*=[^\r\n]*", lambda _, line=line: line, section, count=1
                )
            else:
                first = section.index("\n") + 1 if "\n" in section else len(section)
                section = section[:first] + line + newline + section[first:]
        return text[:start] + section + text[end:]

    @classmethod
    def drop(cls, text: str, table: str) -> str:
        for start, end, _ in reversed(cls._sections(text, table)):
            lines = text[start:end].splitlines(keepends=True)
            while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("#")):
                lines.pop()  # blank lines and comments before the next table belong to that table
            rest = text[start + len("".join(lines)) :]
            text = text[:start].rstrip() + ("\n" if text[:start].strip() else "") + rest
        return text


# --- changing a file --------------------------------------------------------------------------------------------------


def _read(path: Path) -> tuple[bytes | None, str, str]:
    """The raw bytes (None without a file), a byte order mark if there is one, and the text."""
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8")
    except FileNotFoundError:
        return None, "", ""
    except (OSError, UnicodeDecodeError) as e:
        raise SetupError(f"could not be read: {e}") from e
    return (raw, "\ufeff", text[1:]) if text.startswith("\ufeff") else (raw, "", text)


def _backup(path: Path) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    copy_, n = path.with_name(f"{path.name}.agentmap-backup-{stamp}"), 1
    while copy_.exists():
        n += 1
        copy_ = path.with_name(f"{path.name}.agentmap-backup-{stamp}-{n}")
    shutil.copy2(path, copy_)
    return copy_


def _save(path: Path, raw: bytes | None, text: str) -> Path | None:
    """Replace a file in one step, after a copy beside it. A linked file is changed where it really is."""
    target = path.resolve()
    temporary = ""
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        saved = _backup(target) if raw is not None else None
        handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
        with os.fdopen(handle, "wb") as f:
            f.write(text.encode("utf-8"))
        if raw is not None:
            shutil.copymode(target, temporary)
        if (target.read_bytes() if target.exists() else None) != raw:
            raise SetupError("another program changed the file at the same moment; nothing was written")
        os.replace(temporary, target)
        temporary = ""
        return saved
    except OSError as e:
        raise SetupError(f"could not be written: {e}") from e
    finally:
        if temporary:
            Path(temporary).unlink(missing_ok=True)


def _servers(data: dict[str, Any], table: str) -> dict[str, Any]:
    servers = data.get(table, {})
    if not isinstance(servers, dict) or not isinstance(servers.get(NAME, {}), dict):
        raise SetupError(f'"{table}" does not have the documented form')
    return servers


def _merged(old: dict[str, Any] | None, new: dict[str, Any]) -> dict[str, Any]:
    old = old or {}
    env = {"env": {**(old.get("env") or {}), **new["env"]}} if "env" in new else {}
    return {**old, **new, **env}


def edit(path: Path, table: str, entry: dict[str, Any] | None) -> tuple[str, Path | None]:
    """Set our entry, or remove it with None. Returns what happened and the backup.

    Fields the person added to an existing entry (env, timeout, disabled) stay.
    """
    form: type[Json] | type[Toml] = Toml if path.suffix == ".toml" else Json
    raw, mark, text = _read(path)
    data = form.load(text)
    old = _servers(data, table).get(NAME)
    if entry is None:
        if old is None:
            return "not there", None
        new = form.drop(text, table)
        expected = copy.deepcopy(data)
        del expected[table][NAME]
    else:
        entry = _merged(old, entry)
        if entry == old:
            return "already there", None
        new = form.put(text, table, old, entry)
        expected = copy.deepcopy(data)
        expected.setdefault(table, {})[NAME] = entry
    try:
        result = form.load(new)
    except SetupError:
        result = None
    if result is not None and not expected.get(table):
        result, expected = ({k: v for k, v in d.items() if k != table or v} for d in (result, expected))
    if result != expected:
        raise SetupError("this command cannot edit the file without risk")
    saved = _save(path, raw, mark + new)
    return ("removed" if entry is None else "added" if old is None else "updated"), saved


def _claude_cli(m: Machine, path: Path, entry: dict[str, Any] | None) -> tuple[str, Path | None] | None:
    """Claude Code writes to its file while it runs, so its own command does it. None when that does not apply."""
    program = m.program("claude")
    if not program:
        return None
    raw, _, text = _read(path)
    old = _servers(Json.load(text), "mcpServers").get(NAME)
    if (old is None) == (entry is None):
        return None  # nothing to do, or an entry to update: the command would drop fields the person added
    saved = _backup(path) if raw is not None else None
    if entry is None:
        args = [program, "mcp", "remove", "--scope", "user", NAME]
    else:
        env = [part for k, v in entry.get("env", {}).items() for part in ("-e", f"{k}={v}")]
        args = [program, "mcp", "add", "--scope", "user", NAME, *env, "--", entry["command"], *entry["args"]]
    done = _run(args, timeout=60)
    now = _servers(Json.load(_read(path)[2]), "mcpServers").get(NAME)
    if (now is None) != (entry is None):
        said = (done.stderr or done.stdout).strip()[:300]
        raise SetupError(f"`claude mcp {args[2]}` did not work: {said or f'exit code {done.returncode}'}")
    return ("removed" if entry is None else "added"), saved


# --- the command that gets registered ---------------------------------------------------------------------------------


# Several packages come ready-made only for Python versions that have been out for a while, so not simply the newest.
FIRST = "Go to the church of Saint-Germain-l'Auxerrois in Paris, walk around it and show me its best side."
UV_INSTALL = ["tool", "install", "--quiet", "--upgrade", "--python", "3.13"]


def _source() -> str:
    """Where this copy was installed from, so that a permanent copy comes from the same place."""
    try:
        origin = json.loads(metadata.distribution(NAME).read_text("direct_url.json") or "{}")
    except (metadata.PackageNotFoundError, ValueError):
        origin = {}
    url = origin.get("url", "")
    if "vcs_info" in origin:
        revision = origin["vcs_info"].get("requested_revision")
        return f"{origin['vcs_info']['vcs']}+{url}" + (f"@{revision}" if revision else "")
    return url or SOURCE


def complete(source: str) -> str:
    """The same source with the packages of every area that offers tools."""
    extras = metadata.metadata(NAME).get_all("Provides-Extra") or []
    wanted = ",".join(sorted(e for e in extras if importlib.util.find_spec(f"agentmap.{e}.tools")))
    return f"{NAME}[{wanted}] @ {source}" if wanted else source


def _temporary(prefix: Path) -> str | None:
    """Which tool made this environment, if it is one that gets thrown away (`uvx`, `pipx run`)."""
    if prefix.parent.name.startswith(("archive-v", "environments-v", "builds-v")):
        return "uv"
    return "pipx" if "pipx" in prefix.parts and "venvs" not in prefix.parts else None


def _script(folder: Path, system: str) -> Path:
    return folder / (f"{NAME}.exe" if system == "win32" else NAME)


def server_command(m: Machine, *, install: bool) -> tuple[Path, list[str] | None]:
    """The program to register, by its full path, and the install command it takes if this copy is temporary.

    Apps started from a desktop do not see ~/.local/bin in PATH, so a bare name or `uvx` is not found there.
    """
    prefix = Path(sys.prefix)
    tool = _temporary(prefix)
    if tool is None:
        try:  # in a uv tool environment the link outside it is the address that stays
            receipt = tomllib.loads((prefix / "uv-receipt.toml").read_text(encoding="utf-8"))
            for entry in receipt["tool"]["entrypoints"]:
                if entry["name"] == NAME and Path(entry["install-path"]).exists():
                    return Path(entry["install-path"]), None
        except (OSError, tomllib.TOMLDecodeError, KeyError):
            pass
        script = _script(prefix / ("Scripts" if m.os == "win32" else "bin"), m.os)
        if not script.exists():
            raise SetupError(f"no {script.name} program in {prefix}; install with: uv tool install {SOURCE}")
        return script, None

    program = (m.env.get("UV") if tool == "uv" else None) or m.program(tool)
    if not program:
        raise SetupError(f"this is a temporary copy and {tool} was not found to install a permanent one")
    source = _source()
    if tool == "uv":
        command = [program, *UV_INSTALL, source]
        where = [program, "tool", "dir", "--bin"]
    else:
        command = [program, "install", "--force", source]
        where = [program, "environment", "--value", "PIPX_BIN_DIR"]
    if install:
        print(f"Installing the program, about 110 MB: {' '.join([tool, *command[1:]])}", flush=True)
        done = _run(command)
        if done.returncode:
            raise SetupError(f"the installation failed:\n{done.stderr.strip()[-1500:]}")
    folder = _run(where).stdout.strip()
    if not folder:
        raise SetupError(f"{tool} did not say where it puts programs")
    script = _script(Path(folder), m.os)
    if install and not script.exists():
        raise SetupError(f"{tool} finished, but {script} is not there")
    return script, command


def add_rest(m: Machine) -> str:
    """Add the packages for surveying and 3D to the installed program, and say how that went.

    It comes last and may be interrupted: the program works without them, except for the tools that need them.
    """
    prefix = Path(sys.prefix)
    tool = _temporary(prefix)
    if tool is None:
        in_uv = (prefix / "uv-receipt.toml").exists()
        tool = "uv" if in_uv else "pipx" if "venvs" in prefix.parts else None
    program = tool and ((m.env.get("UV") if tool == "uv" else None) or m.program(tool))
    if not program:
        return f"Not added: this copy was not installed by uv or pipx. The packages: {complete(NAME)}"
    options = UV_INSTALL if tool == "uv" else ["install", "--force"]
    begin = time.monotonic()
    done = _run([program, *options, complete(_source())], timeout=3600)
    if done.returncode:
        return f"Not added, the rest works without them:\n{done.stderr.strip()[-800:]}"
    return f"Added in {time.monotonic() - begin:.0f} s."


def network(m: Machine) -> tuple[dict[str, str], list[str]]:
    """Proxy and certificate settings for the entry, and the names left out because they hold a password.

    Several clients do not pass these on to a server, and apps started from a desktop never see them.
    """
    found: dict[str, str] = {}
    left_out = []
    for name in NETWORK:
        spelled = next((n for n in (name, name.lower()) if m.env.get(n)), None)
        if spelled is None:
            continue
        if "@" in m.env[spelled]:
            left_out.append(spelled)
        else:
            found[spelled] = m.env[spelled]
    return found, left_out


def check(command: list[str]) -> float:
    """Start the server as a client would and return the seconds until it answers."""
    hello = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "agentmap-setup", "version": "1"},
        },
    }
    begin = time.monotonic()
    done = _run(command, timeout=60, stdin=json.dumps(hello) + "\n")
    if '"serverInfo"' not in done.stdout:
        raise SetupError(f"{command[0]} does not start:\n{done.stderr.strip()[-1500:]}")
    return time.monotonic() - begin


# --- the command line -------------------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    keys = ", ".join(c.key for c in CLIENTS)
    parser = argparse.ArgumentParser(
        prog="agentmap setup",
        description="Add the Agent Map MCP server to the agents installed on this machine.",
        epilog=f"Clients: {keys}. Without a name, every one that is found.",
    )
    parser.add_argument("clients", nargs="*", metavar="client", help="only these clients")
    parser.add_argument(
        "--project", action="store_true", help="write the files of the project in this folder instead"
    )
    parser.add_argument("--small", action="store_true", help="leave out the packages for surveying and 3D")
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--print", action="store_true", dest="show", help="show what would be added, change nothing"
    )
    action.add_argument("--remove", action="store_true", help="take the entry out again")
    return parser


def _choose(m: Machine, names: list[str], project: bool, parser: argparse.ArgumentParser) -> list[Client]:
    known = {c.key: c for c in CLIENTS}
    if not names:
        return [c for c in CLIENTS if (c.project or not project) and c.found(m)]
    chosen: list[Client] = []
    for name in names:
        client = known.get(ALIASES.get(name.lower(), name.lower()))
        if client is None:
            parser.error(f"unknown client '{name}'; known: {', '.join(known)}")
        if project and not client.project:
            parser.error(f"{client.label} has no project file")
        if client not in chosen:
            chosen.append(client)
    return chosen


def main(argv: list[str]) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    m = Machine.here()
    clients = _choose(m, args.clients, args.project, parser)
    if not clients and args.remove:
        print("No entry to remove: no known agent was found here.")
        return 0

    command: list[str] = []
    try:
        if args.remove:
            pass
        elif args.project:  # a shared file cannot hold a path on one person's machine
            command = ["uvx", "--from", _source(), NAME, "mcp"]
        else:
            program, needs = server_command(m, install=not args.show)
            command = [str(program), "mcp"]
            if args.show and needs:
                print(f"First: {' '.join([Path(needs[0]).stem, *needs[1:]])}\n")
            if not args.show:
                print(f"{program} answers in {check(command):.1f} s\n")
    except SetupError as e:
        print(f"Nothing was changed: {e}", file=sys.stderr)
        return 1

    env, left_out = ({}, []) if args.project or args.remove else network(m)
    if env:
        print(f"Network settings of this shell that go into the entries: {', '.join(env)}")
    if left_out:
        print(f"Left out because it holds a user name or password: {', '.join(left_out)}")

    if args.show:
        print()
        return _show(m, clients or CLIENTS, command, env, args.project)

    failed = False
    done: set[Path] = set()
    if not clients:
        name = _typed(m, command)
        print(f"No agent found here among: {', '.join(c.key for c in CLIENTS)}.")
        print(f"To add one anyway: {name} setup <name>. For any other: {name} setup --print")
    for client in clients:
        path = m.cwd / client.project if args.project and client.project else client.path(m)
        entry = None if args.remove else _entry(client, command, env, args.project)
        if path in done:
            print(f"{client.label}: the same file, {m.short(path)}")
            continue
        done.add(path)
        try:
            result = _claude_cli(m, path, entry) if client.key == "claude" and not args.project else None
            what, saved = result or edit(path, client.table, entry)
        except SetupError as e:
            failed = True
            print(f"{client.label}: NOT changed, {m.short(path)}: {e}")
            if entry is not None:
                form = Toml if path.suffix == ".toml" else Json
                print("  To add by hand:\n" + _shift(form.snippet(client.table, entry)))
            continue
        print(f"{client.label}: {what}, {m.short(path)}")
        if saved:
            print(f"  backup: {m.short(saved)}")
        if what in ("added", "updated", "removed"):
            print(f"  takes effect {client.after}")
    if not (args.remove or args.project or args.small):
        print("\nReady to use. Adding the packages for surveying and 3D, several hundred MB.", flush=True)
        try:
            print(add_rest(m))
        except KeyboardInterrupt:
            print("Stopped. `agentmap setup` adds them later.")
    if not args.remove and not failed:
        if clients:
            print(f"\nNow ask your agent, after the restart if one is named above:\n  {FIRST}")
        name = _typed(m, command)
        print(f'\nLook for yourself:\n  {name} look "Louvre, Paris"\n  {name} explore')
    if args.remove:
        print(f"\nThe program itself stays until `uv tool uninstall {NAME}`.")
    return int(failed)


def _typed(m: Machine, command: list[str]) -> str:
    """What to type to start the program: its name, or in full if its folder is not in the PATH."""
    if m.program(NAME) or command[0] == "uvx":
        return NAME
    return f'"{command[0]}"' if " " in command[0] else command[0]


def _entry(client: Client, command: list[str], env: dict[str, str], project: bool) -> dict[str, Any]:
    extra = {k: v for k, v in client.extra.items() if not (project and k == "tools")}
    return {**extra, "command": command[0], "args": command[1:], **({"env": env} if env else {})}


def _shift(text: str) -> str:
    return "\n".join(f"    {line}" for line in text.splitlines())


def _show(m: Machine, clients: list[Client], command: list[str], env: dict[str, str], project: bool) -> int:
    for client in clients:
        if project and not client.project:
            continue
        path = m.cwd / client.project if project and client.project else client.path(m)
        form = Toml if path.suffix == ".toml" else Json
        print(
            f"{client.label}: {m.short(path)}\n{_shift(form.snippet(client.table, _entry(client, command, env, project)))}\n"
        )
    return 0
