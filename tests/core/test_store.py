"""Where results go when nobody says so."""

import subprocess
import sys

import pytest

from agentmap.core import Workspace


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENTMAP_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    folder = tmp_path / "home" / "trip" / "paris"
    folder.mkdir(parents=True)
    monkeypatch.chdir(folder)
    return folder.resolve()


def test_visible_for_a_person_hidden_beside_code(folder):
    assert Workspace().root == folder / "agentmap"
    (folder.parent / ".git").mkdir()
    assert Workspace().root == folder / ".agentmap"


def test_what_exists_stays_in_use(folder, monkeypatch):
    Workspace().write("street", "a.jpg", b"a")
    (folder / ".git").mkdir()  # the folder became a repository later
    (folder / "below").mkdir()
    monkeypatch.chdir(folder / "below")
    assert Workspace().root == folder / "agentmap"
    (folder / ".agentmap").mkdir()
    assert Workspace().root == folder / ".agentmap"


def test_something_else_of_that_name_is_left_alone(folder):
    clone = folder / "agentmap"
    (clone / ".git").mkdir(parents=True)
    (clone / "files").mkdir()
    assert Workspace().root == folder / ".agentmap"


def test_the_one_in_the_home_is_not_for_every_folder_below(folder, monkeypatch):
    home = folder.parents[1]
    (home / "agentmap" / "records").mkdir(parents=True)
    assert Workspace().root == folder / "agentmap"
    monkeypatch.chdir(home)
    assert Workspace().root == home / "agentmap"


def test_the_environment_wins(folder, monkeypatch):
    (folder / ".agentmap").mkdir()
    monkeypatch.setenv("AGENTMAP_HOME", str(folder / "mine"))
    assert Workspace().root == folder / "mine"


def test_a_folder_of_that_name_does_not_hide_the_package(folder):
    Workspace().write("street", "a.jpg", b"a")
    code = "import agentmap.core; print(agentmap.core.Workspace().root)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=folder)
    assert done.stdout.strip() == str(folder / "agentmap"), done.stderr
