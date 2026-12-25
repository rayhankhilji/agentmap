from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from agentmap.surface import install
from agentmap.surface.install import Json, Machine, SetupError, Toml, edit

PROGRAM = Path("/opt/a b/agentmap")
ENTRY = {"command": str(PROGRAM), "args": ["mcp"]}


@pytest.fixture
def machine(tmp_path, monkeypatch) -> Machine:
    """An empty home; no program is found and nothing is started."""
    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir()
    project.mkdir()
    m = Machine("linux", home, {"PATH": ""}, project)
    monkeypatch.setattr(Machine, "here", classmethod(lambda cls: m))
    monkeypatch.setattr(Machine, "program", lambda self, name: None)
    monkeypatch.setattr(Machine, "app", lambda self, name: False)
    monkeypatch.setattr(install, "server_command", lambda m, install: (PROGRAM, None))
    monkeypatch.setattr(install, "add_rest", lambda m: "added")
    monkeypatch.setattr(install, "check", lambda command: 0.1)
    return m


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())
    return path


def backups(path: Path) -> list[Path]:
    return sorted(path.parent.glob(f"{path.name}.agentmap-backup-*"))


# --- where files are ---


@pytest.mark.parametrize(
    ("system", "client", "expected"),
    [
        ("darwin", "claude", ".claude.json"),
        ("darwin", "claude-desktop", "Library/Application Support/Claude/claude_desktop_config.json"),
        ("win32", "claude-desktop", "AppData/Roaming/Claude/claude_desktop_config.json"),
        ("linux", "claude-desktop", ".config/Claude/claude_desktop_config.json"),
        ("win32", "cursor", ".cursor/mcp.json"),
        ("win32", "vscode", ".copilot/mcp-config.json"),
        ("darwin", "codex", ".codex/config.toml"),
        ("linux", "gemini", ".gemini/settings.json"),
        ("darwin", "windsurf", ".codeium/windsurf/mcp_config.json"),
        ("darwin", "devin", ".config/devin/mcp_config.json"),
        ("win32", "devin", "AppData/Roaming/devin/mcp_config.json"),
        ("darwin", "zed", ".config/zed/settings.json"),
        ("win32", "zed", "AppData/Roaming/Zed/settings.json"),
        ("linux", "cline", ".cline/data/settings/cline_mcp_settings.json"),
    ],
)
def test_paths(tmp_path, system, client, expected):
    found = next(c for c in install.CLIENTS if c.key == client).path(Machine(system, tmp_path, {}, tmp_path))
    assert found == tmp_path / expected


def test_paths_follow_the_documented_variables(tmp_path):
    env = {"CODEX_HOME": "/c", "COPILOT_HOME": "/p", "CLAUDE_CONFIG_DIR": "/k", "XDG_CONFIG_HOME": "/x"}
    m = Machine("linux", tmp_path, env, tmp_path)
    path = {c.key: c.path(m) for c in install.CLIENTS}
    assert path["codex"] == Path("/c/config.toml")
    assert path["vscode"] == Path("/p/mcp-config.json")
    assert path["claude"] == Path("/k/.claude.json")
    assert path["zed"] == Path("/x/zed/settings.json")


def test_packaged_claude_desktop_on_windows(tmp_path):
    package = tmp_path / "AppData/Local/Packages/Claude_abc"
    package.mkdir(parents=True)
    path = install._claude_desktop(Machine("win32", tmp_path, {}, tmp_path))
    assert path == package / "LocalCache/Roaming/Claude/claude_desktop_config.json"


# --- JSON ---


def test_comments_and_trailing_commas_survive(tmp_path):
    before = """// my settings
{
    "theme": "dark", // keep
    /* servers */
    "context_servers": {
        "other": {
            "command": "x", // path // not a comment end
        }, // after other
    },
}
"""
    path = write(tmp_path / "settings.json", before)
    assert edit(path, "context_servers", ENTRY)[0] == "added"
    after = path.read_text(encoding="utf-8")
    assert set(before.splitlines()) <= set(after.splitlines())
    assert Json.load(after)["context_servers"] == {"other": {"command": "x"}, "agentmap": ENTRY}
    assert '        "agentmap": {\n            "command"' in after
    assert edit(path, "context_servers", None)[0] == "removed"
    assert path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    "before",
    [
        "",
        "  \n",
        "{}",
        "{ }\n",
        '{"a": 1}',
        '{"a": 1,}',
        '{\n  "a": 1\n}\n',
        '{\n\t"a": [1, {"b": "}"}] // last\n}',
        '{\r\n  "a": 1\r\n}\r\n',
        '{"mcpServers": {}}',
        '{\n  "mcpServers": {\n    // none yet\n  }\n}',
        '{"mcpServers": {"x": {"command": "é\\u00e9\\" // no"}}, "z": null}',
        '{\n  "mcpServers": {"x": {"url": "http://a"}},\n  "z": -1.5e3}',
        "// only a comment\n",
    ],
)
def test_add_and_remove_change_nothing_else(tmp_path, before):
    path = write(tmp_path / "c.json", before)
    data = Json.load(before)
    assert edit(path, "mcpServers", ENTRY)[0] == "added"
    text = path.read_bytes().decode()
    expected = {**data, "mcpServers": {**data.get("mcpServers", {}), "agentmap": ENTRY}}
    assert Json.load(text) == expected
    assert text.count("//") == before.count("//")
    assert "\r\n" not in before or "\n" not in text.replace("\r\n", "")
    assert edit(path, "mcpServers", ENTRY) == ("already there", None)
    assert path.read_bytes().decode() == text
    edit(path, "mcpServers", None)
    left = Json.load(path.read_text(encoding="utf-8"))
    assert left == {**data, "mcpServers": data.get("mcpServers", {})}
    assert edit(path, "mcpServers", None) == ("not there", None)


def test_plain_json_stays_plain_json(tmp_path):
    path = write(tmp_path / "c.json", '{\n  "mcpServers": {\n    "x": {}\n  }\n}\n')
    edit(path, "mcpServers", ENTRY)
    json.loads(path.read_text(encoding="utf-8"))
    edit(path, "mcpServers", None)
    assert path.read_text(encoding="utf-8") == '{\n  "mcpServers": {\n    "x": {}\n  }\n}\n'


def test_update_keeps_what_the_person_added(tmp_path):
    entry = '{"command": "old", "args": ["mcp"], /* mine */ "env": {"K": "v"}, "disabled": true}'
    path = write(tmp_path / "c.json", '{"mcpServers": {"agentmap": ' + entry + "}}")
    assert edit(path, "mcpServers", {"type": "stdio", **ENTRY})[0] == "updated"
    assert Json.load(path.read_text(encoding="utf-8"))["mcpServers"]["agentmap"] == {
        **ENTRY,
        "type": "stdio",
        "env": {"K": "v"},
        "disabled": True,
    }
    assert "/* mine */" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "broken",
    [
        '{"mcpServers": {',
        '{"a": 1 "b": 2}',
        '{"a": 1, "a": 2}',
        "[1]",
        '{"mcpServers": []}',
        '{"mcpServers": {"agentmap": 3}}',
        "{'a': 1}",
        '{"a": /* open }',
        '{"a": 1}}',
        '{"a": "\\x"}',
        "[" * 100_000,
    ],
)
def test_broken_json_is_left_alone(tmp_path, broken):
    path = write(tmp_path / "c.json", broken)
    with pytest.raises(SetupError):
        edit(path, "mcpServers", ENTRY)
    assert path.read_text(encoding="utf-8") == broken
    assert list(tmp_path.iterdir()) == [path]


def test_long_blank_file_is_read_quickly():
    assert Json.load(" \n" * 50_000) == {}
    with pytest.raises(SetupError):
        Json.load(" \n" * 50_000 + "!")


def test_not_text(tmp_path):
    path = tmp_path / "c.json"
    path.write_bytes(b"\xff\xfe{")
    with pytest.raises(SetupError):
        edit(path, "mcpServers", ENTRY)
    assert path.read_bytes() == b"\xff\xfe{"


# --- TOML ---

CODEX = """# codex
model = "x"

[mcp_servers.other] # note
command = "y"

[mcp_servers.other.env]
A = "b"
"""


def test_toml_add_and_remove(tmp_path):
    path = write(tmp_path / "config.toml", CODEX)
    assert edit(path, "mcp_servers", ENTRY)[0] == "added"
    text = path.read_text(encoding="utf-8")
    assert text.startswith(CODEX)
    assert tomllib.loads(text)["mcp_servers"]["agentmap"] == ENTRY
    assert edit(path, "mcp_servers", ENTRY) == ("already there", None)
    assert edit(path, "mcp_servers", None)[0] == "removed"
    assert path.read_text(encoding="utf-8") == CODEX


def test_toml_update_and_remove_in_the_middle(tmp_path):
    ours = '[mcp_servers."agentmap"]\ncommand = "old" # c\nenabled = false\n\n[mcp_servers.agentmap.env]\nK = "v"\n'
    path = write(tmp_path / "config.toml", "a = 1\n\n" + ours + "\n# about b\n[b]\nc = 1\n")
    assert edit(path, "mcp_servers", ENTRY)[0] == "updated"
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert data["mcp_servers"]["agentmap"] == {**ENTRY, "enabled": False, "env": {"K": "v"}}
    edit(path, "mcp_servers", None)
    assert path.read_text(encoding="utf-8") == "a = 1\n\n# about b\n[b]\nc = 1\n"


@pytest.mark.parametrize(
    "text",
    [
        "a = \n",
        'mcp_servers = {other = {command = "x"}}\n',
        'mcp_servers = {agentmap = {command = "x"}}\n',
        '[mcp_servers]\nagentmap = {command = "x"}\n',
        '[mcp_servers.agentmap]\ncommand = """\nx\n"""\n',
    ],
)
def test_toml_that_cannot_be_edited_is_left_alone(tmp_path, text):
    path = write(tmp_path / "config.toml", text)
    with pytest.raises(SetupError):
        edit(path, "mcp_servers", ENTRY)
    assert path.read_text(encoding="utf-8") == text
    assert list(tmp_path.iterdir()) == [path]


def test_toml_text_that_looks_like_our_table(tmp_path):
    text = 's = """\n[mcp_servers.agentmap]\ncommand = "x"\n"""\n'
    path = write(tmp_path / "config.toml", text)
    edit(path, "mcp_servers", ENTRY)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert data["s"] == tomllib.loads(text)["s"]
    assert data["mcp_servers"]["agentmap"] == ENTRY


def test_windows_path_in_both_formats():
    entry = {"command": r"C:\Users\Zoë\.local\bin\agentmap.exe", "args": ["mcp"]}
    assert Toml.load(Toml.snippet("mcp_servers", entry))["mcp_servers"]["agentmap"] == entry
    assert Json.load(Json.snippet("mcpServers", entry))["mcpServers"]["agentmap"] == entry


# --- files ---


@pytest.mark.skipif(sys.platform == "win32", reason="needs links and file modes")
def test_links_modes_and_backups(tmp_path):
    real = write(tmp_path / "dotfiles" / "mcp.json", "{}")
    real.chmod(0o600)
    link = tmp_path / "mcp.json"
    link.symlink_to(real)
    _, saved = edit(link, "mcpServers", ENTRY)
    assert link.is_symlink()
    assert real.stat().st_mode & 0o777 == 0o600
    assert (
        saved is not None
        and saved.read_text(encoding="utf-8") == "{}"
        and saved.stat().st_mode & 0o777 == 0o600
    )
    edit(link, "mcpServers", None)
    assert len(backups(real)) == 2


def test_byte_order_mark_stays(tmp_path):
    path = write(tmp_path / "mcp.json", '\ufeff{"a": 1}')
    edit(path, "mcpServers", ENTRY)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf{")


def test_a_change_by_another_program_wins(tmp_path, monkeypatch):
    path = write(tmp_path / "mcp.json", "{}")
    backup = install._backup

    def meanwhile(p):
        saved = backup(p)
        path.write_text('{"b": 1}')
        return saved

    monkeypatch.setattr(install, "_backup", meanwhile)
    with pytest.raises(SetupError, match="another program"):
        edit(path, "mcpServers", ENTRY)
    assert path.read_text(encoding="utf-8") == '{"b": 1}'
    assert not list(tmp_path.glob(".mcp.json.*"))


# --- the command ---


def test_only_found_clients_are_changed(machine, capsys):
    (machine.home / ".cursor").mkdir()
    write(machine.home / ".codex/config.toml", CODEX)
    assert install.main([]) == 0
    files = {p.relative_to(machine.home).as_posix() for p in machine.home.rglob("*") if p.is_file()}
    assert {f for f in files if "backup" not in f} == {".cursor/mcp.json", ".codex/config.toml"}
    cursor = json.loads((machine.home / ".cursor/mcp.json").read_text(encoding="utf-8"))
    assert cursor == {"mcpServers": {"agentmap": {"type": "stdio", **ENTRY}}}
    out = capsys.readouterr().out
    assert f"Cursor: added, ~{os.sep}{Path('.cursor/mcp.json')}" in out and "restarting" in out
    assert "Now ask your agent" in out and 'agentmap" look "Louvre, Paris"' in out  # not in the PATH: in full

    assert install.main([]) == 0
    assert "Cursor: already there" in capsys.readouterr().out
    assert install.main(["--remove"]) == 0
    assert (machine.home / ".codex/config.toml").read_text(encoding="utf-8") == CODEX


def test_every_client_by_name(machine):
    names = [c.key for c in install.CLIENTS]
    assert install.main(names) == 0
    for client in install.CLIENTS:
        path = client.path(machine)
        form = Toml if path.suffix == ".toml" else Json
        assert form.load(path.read_text(encoding="utf-8"))[client.table]["agentmap"] == {
            **client.extra,
            **ENTRY,
        }


def test_nothing_found(machine, capsys):
    assert install.main([]) == 0  # the program is there for the shell all the same
    out = capsys.readouterr().out
    assert "No agent found here" in out and "setup <name>" in out
    assert "Look for yourself" in out and "ask your agent" not in out
    assert install.main(["--remove"]) == 0
    assert not list(machine.home.iterdir())


def test_unknown_name(machine):
    with pytest.raises(SystemExit):
        install.main(["notepad"])


def test_print_changes_nothing(machine, capsys, monkeypatch):
    seen = []
    monkeypatch.setattr(install, "server_command", lambda m, install: seen.append(install) or (PROGRAM, None))
    assert install.main(["--print", "zed", "codex"]) == 0
    out = capsys.readouterr().out
    assert '"context_servers"' in out and "[mcp_servers.agentmap]" in out
    assert seen == [False]
    assert not list(machine.home.iterdir())


def test_project_files_hold_no_personal_path(machine, capsys):
    assert install.main(["--project", "claude", "copilot", "codex"]) == 0
    entry = json.loads((machine.cwd / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]["agentmap"]
    assert entry["command"] == "uvx" and entry["args"][-2:] == ["agentmap", "mcp"]
    assert (machine.cwd / ".codex/config.toml").exists()
    assert "the same file" in capsys.readouterr().out
    assert not list(machine.home.iterdir())
    with pytest.raises(SystemExit):
        install.main(["--project", "claude-desktop"])


def test_broken_file_gives_the_snippet_and_the_others_go_on(machine, capsys):
    write(machine.home / ".cursor/mcp.json", "{oops")
    write(machine.home / ".gemini/settings.json", "{}")
    assert install.main([]) == 1
    out = capsys.readouterr().out
    assert "Cursor: NOT changed" in out and '"mcpServers"' in out and "Gemini CLI: added" in out
    assert (machine.home / ".cursor/mcp.json").read_text(encoding="utf-8") == "{oops"


def test_claude_code_uses_its_own_command(machine, monkeypatch):
    path = write(machine.home / ".claude.json", '{"projects": {}}')
    calls = []

    def run(args, **_):
        calls.append(args[1:])
        servers = {"agentmap": {"type": "stdio", **ENTRY, "env": {}}} if args[2] == "add" else {}
        path.write_text(json.dumps({"projects": {}, "mcpServers": servers}))
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(Machine, "program", lambda self, name: name if name == "claude" else None)
    monkeypatch.setattr(install, "_run", run)
    assert install.main(["claude"]) == install.main(["claude"]) == install.main(["claude", "--remove"]) == 0
    assert calls == [
        ["mcp", "add", "--scope", "user", "agentmap", "--", str(PROGRAM), "mcp"],
        ["mcp", "remove", "--scope", "user", "agentmap"],
    ]
    monkeypatch.setattr(install, "_run", lambda args, **_: subprocess.CompletedProcess(args, 1, "", "no"))
    assert install.main(["claude"]) == 1


def test_network_settings_go_into_the_entry(machine, capsys):
    env = {
        "HTTPS_PROXY": "http://p:1",
        "http_proxy": "http://me:secret@p:1",
        "SSL_CERT_FILE": "/ca.pem",
        "KEY": "k",
    }
    machine.env.update(env)
    path = write(
        machine.home / ".cursor/mcp.json",
        '{"mcpServers": {"agentmap": {"command": "old", "env": {/* mine */ "A": "b", "HTTPS_PROXY": "http://old"}}}}',
    )
    assert install.main(["cursor", "codex", "windsurf"]) == 0
    expected = {"HTTPS_PROXY": "http://p:1", "SSL_CERT_FILE": "/ca.pem"}
    servers = Json.load(path.read_text(encoding="utf-8"))["mcpServers"]
    assert servers["agentmap"]["env"] == {"A": "b", **expected}
    assert "/* mine */" in path.read_text(encoding="utf-8")
    codex = machine.home / ".codex/config.toml"
    assert tomllib.loads(codex.read_text(encoding="utf-8"))["mcp_servers"]["agentmap"]["env"] == expected
    out = capsys.readouterr().out
    assert "password: http_proxy" in out and "secret" not in out
    machine.env["HTTPS_PROXY"] = "http://q:2"
    assert install.main(["codex"]) == 0
    assert (
        tomllib.loads(codex.read_text(encoding="utf-8"))["mcp_servers"]["agentmap"]["env"]["HTTPS_PROXY"]
        == "http://q:2"
    )
    assert install.main(["--project", "cursor"]) == 0
    assert "HTTPS_PROXY" not in (machine.cwd / ".cursor/mcp.json").read_text(encoding="utf-8")


# --- which program is registered ---


def test_temporary_copy_installs_a_permanent_one(tmp_path, monkeypatch):
    folder = tmp_path / "bin"
    calls = []

    def run(args, **_):
        calls.append(args[1:])
        if args[1:3] == ["tool", "install"]:
            write(folder / "agentmap", "")
        return subprocess.CompletedProcess(args, 0, f"{folder}\n", "")

    monkeypatch.setattr(install, "_run", run)
    monkeypatch.setattr(install, "_source", lambda: install.SOURCE)
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "uv" / "archive-v0" / "abc"))
    m = Machine("linux", tmp_path, {"UV": "/x/uv", "PATH": ""}, tmp_path)
    program, command = install.server_command(m, install=False)
    assert program == folder / "agentmap" and not program.exists()
    assert command == ["/x/uv", *install.UV_INSTALL, install.SOURCE]
    assert install.server_command(m, install=True)[0].exists()
    assert [*install.UV_INSTALL, install.SOURCE] in calls


def test_installed_copy_is_registered_by_the_path_that_stays(tmp_path, monkeypatch):
    link = write(tmp_path / "bin/agentmap", "")
    entry = f'entrypoints = [{{ name = "agentmap", install-path = {json.dumps(str(link))} }}]'
    write(tmp_path / "tools/agentmap/uv-receipt.toml", f"[tool]\n{entry}\n")
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "tools/agentmap"))
    m = Machine("linux", tmp_path, {}, tmp_path)
    assert install.server_command(m, install=True) == (link, None)


@pytest.mark.parametrize(
    ("prefix", "tool"),
    [
        ("/h/.cache/uv/archive-v0/x", "uv"),
        ("/h/.cache/pipx/60c2", "pipx"),
        ("/h/.local/pipx/.cache/60c2", "pipx"),
        ("/h/.local/share/pipx/venvs/agentmap", None),
        ("/h/.local/share/uv/tools/agentmap", None),
        ("/w/.venv", None),
    ],
)
def test_temporary(prefix, tool):
    assert install._temporary(Path(prefix)) == tool


@pytest.mark.parametrize(
    ("origin", "source"),
    [
        ({"url": "https://h/r", "vcs_info": {"vcs": "git", "commit_id": "1"}}, "git+https://h/r"),
        (
            {"url": "https://h/r", "vcs_info": {"vcs": "git", "commit_id": "1", "requested_revision": "b"}},
            "git+https://h/r@b",
        ),
        ({"url": "https://h/r.zip", "archive_info": {}}, "https://h/r.zip"),
        ({}, install.SOURCE),
    ],
)
def test_source(monkeypatch, origin, source):
    class Distribution:
        def read_text(self, _):
            return json.dumps(origin)

    monkeypatch.setattr(install.metadata, "distribution", lambda _: Distribution())
    assert install._source() == source


def test_the_complete_install_names_areas_with_tools():
    spec = install.complete("git+https://example.org/x")
    assert (
        spec.startswith("agentmap[") and spec.endswith("] @ git+https://example.org/x") and "ground" in spec
    )


ADD_REST = install.add_rest  # the fixture above replaces it, so that no test installs anything


@pytest.mark.parametrize("code,said", [(0, "Added in"), (1, "the rest works without them:\nno network")])
def test_the_rest_is_added_to_an_installed_copy(tmp_path, monkeypatch, code, said):
    calls = []

    def run(args, **_):
        calls.append(args)
        return subprocess.CompletedProcess(args, code, "", "no network")

    monkeypatch.setattr(install, "_run", run)
    write(tmp_path / "tools/agentmap/uv-receipt.toml", "")
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "tools/agentmap"))
    assert said in ADD_REST(Machine("linux", tmp_path, {"UV": "/x/uv", "PATH": ""}, tmp_path))
    assert calls[0][:3] == ["/x/uv", "tool", "install"] and calls[0][-1].startswith("agentmap[")
