from __future__ import annotations

from pydantic import BaseModel

from agentmap.core import Workspace, tool


class WorkspaceSummary(BaseModel):
    root: str
    records: dict[str, int]
    files: int


@tool("workspace_summary", read_only=True)
def workspace_summary() -> WorkspaceSummary:
    """The current workspace folder, its record lines per kind, and its number of files."""
    ws = Workspace()
    records = {
        p.stem: sum(1 for _ in p.open(encoding="utf-8"))
        for p in sorted((ws.root / "records").glob("*.jsonl"))
    }
    files = sum(1 for p in (ws.root / "files").rglob("*") if p.is_file())
    return WorkspaceSummary(root=str(ws.root), records=records, files=files)
