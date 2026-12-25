"""Give one test run its own Agent Map, and print the text that goes after the footer.

    python3 proof/tasks/connect.py <installed agentmap program> <folder of the run> <folder for the starter>

The text is what a connected program shows an agent: the server's instructions and every tool with its description and
parameters, unchanged. The starter keeps results in the folder of the run and begins with an empty cache.
"""

import json
import subprocess
import sys
from pathlib import Path

program, run, home = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
home.mkdir(parents=True, exist_ok=True)
starter = home / "agentmap"
starter.write_text(f'#!/bin/sh\nexport AGENTMAP_HOME="{run}/agentmap" AGENTMAP_CACHE="{home}/cache"\n'
                   f'export AGENTMAP_OUTBOX="{home}/outbox"\nexec "{program}" "$@"\n')
starter.chmod(0o755)
code = "from agentmap.surface.server import INSTRUCTIONS; print(INSTRUCTIONS)"
says = subprocess.run([program.parent / "python", "-c", code], capture_output=True, text=True, check=True).stdout.strip()
tools = json.loads(subprocess.run([starter, "tools", "--json"], capture_output=True, text=True, check=True).stdout)
print(f"\nConnected tools: agentmap. {says}\nCall: {starter} <tool> --json '<parameters>'\n")
for tool in tools:
    print(f"## {tool['name']}\n{tool['description']}\nParameters: {json.dumps(tool['parameters'], ensure_ascii=False)}\n")
