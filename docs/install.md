# Install

Agent Map runs on your computer, as an MCP server inside the agent you already use. One line adds it:

    uvx --from git+https://github.com/rayhankhilji/agentmap agentmap setup

It installs the program for your user (110 MB), looks for the agents on this machine and adds an entry named `agentmap` to
each one. It says which file it changed and what that agent needs to notice the change. Running the same line again
updates the program.

Then it adds the packages for surveying and 3D, several hundred MB. The agent can already be used meanwhile, and Ctrl+C
skips them.

It needs [uv](https://docs.astral.sh/uv/) and git; uv brings Python along if there is none.

- **No uv, macOS or Linux:** `curl -LsSf https://astral.sh/uv/install.sh | sh`, then the line above in a new terminal.
- **No uv, Windows:** `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`, then the
  same.
- **No git:** `uvx --from https://github.com/rayhankhilji/agentmap/archive/HEAD.zip agentmap setup`
- **pipx instead of uv** (needs Python 3.11 or newer):
  `pipx run --spec git+https://github.com/rayhankhilji/agentmap agentmap setup`

`uvx agentmap` and `pip install agentmap` install something else: that name on PyPI belongs to another project.

## Choosing, looking, undoing

Put these after the line above. Once installed, `agentmap setup ...` alone does the same if `~/.local/bin` is in your
PATH.

| | |
|---|---|
| `cursor codex` | only these agents, found or not |
| `--print` | show the exact entries, change nothing |
| `--small` | without the packages for surveying and 3D |
| `--project` | write the files of the project in this folder instead of your own |
| `--remove` | take the entries out; `uv tool uninstall agentmap` removes the program |

| agent | name | your file | project file |
|---|---|---|---|
| Claude Code | `claude` | `~/.claude.json` | `.mcp.json` |
| Claude Desktop | `claude-desktop` | `claude_desktop_config.json` in the app's settings folder | |
| Cursor | `cursor` | `~/.cursor/mcp.json` | `.cursor/mcp.json` |
| VS Code (Copilot), Copilot CLI | `vscode` | `~/.copilot/mcp-config.json` | `.mcp.json` |
| Codex | `codex` | `~/.codex/config.toml` | `.codex/config.toml` |
| Gemini CLI | `gemini` | `~/.gemini/settings.json` | `.gemini/settings.json` |
| Windsurf (Cascade) | `windsurf` | `~/.codeium/windsurf/mcp_config.json` | |
| Devin Desktop and CLI | `devin` | `~/.config/devin/mcp_config.json`, on Windows in `%APPDATA%` | `.devin/mcp_config.json` |
| Zed | `zed` | `~/.config/zed/settings.json`, on Windows in `%APPDATA%\Zed` | `.zed/settings.json` |
| Cline | `cline` | `~/.cline/data/settings/cline_mcp_settings.json` | |

Any other agent that takes a local (stdio) MCP server: the command is the full path of `agentmap`, the argument `mcp`.

## What happens to your files

- A file is changed only where the entry goes. Comments, order and formatting stay.
- A copy named `....agentmap-backup-<time>` is put beside the file before each change.
- A file that cannot be edited safely is left as it is, and the entry is printed so you can add it yourself.
- Fields you add to the entry, such as `env` or `timeout`, stay when setup runs again.
- `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`, `SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE` and `UV_SYSTEM_CERTS`, if set when
  setup runs, are written into your own entries, because several agents do not pass them on. A value with a user name
  or password is left out, and setup says so.

## If it does not appear

- Claude Desktop, Cursor: quit the app completely and open it again. Claude Desktop can overwrite its file while open.
- Claude Code, Copilot CLI, Gemini CLI: project files, and in Gemini CLI also your own, are ignored in a folder you
  have not marked as trusted. Gemini CLI without a person at the terminal leaves out tools that need approval.
- VS Code: older versions with the "Local" agent read other files. The current documentation names the one above.
- `--project` writes `uvx`, not a full path, because the file is shared. Everyone needs uv, each start contacts
  GitHub, and an app started from the desktop may not find `uvx`.
- Windows: updating while an agent is running can fail, because the program is in use. Close the agent first.

---

# For developers

Checked on 24 and 25 December 2026.

## Why an installed program and not `uvx` in the entry

Measured on one Linux machine with a fast connection, from start to the answer to `initialize`:

| | seconds |
|---|---|
| `uvx --from git+...`, nothing cached, Python has to be downloaded too | 5.4 |
| `uvx --from git+...`, nothing cached | 2.8 |
| `uvx --from git+...`, cached | 0.8 |
| `uvx --from git+...`, cached, no network | fails: uv asks the git server at every start |
| installed program, first start | 1.0 |
| installed program, later | 0.4 |

- Codex builds its first tool list after waiting 1 second for a server that is not marked as required. A server that
  took 3 seconds was missing from the first request to the model (tried with 0.180.0).
- Apps started from a desktop do not have `~/.local/bin` in PATH, so neither `uvx` nor `agentmap` is found there. The
  entry holds the full path.
- With `uvx`, a new version would start whenever the repository changes. Installed, it changes when setup runs.
- The environment `uvx` runs from is in uv's cache, which `uv cache clean` empties. Setup notices that it runs from
  there (or from `pipx run`) and installs a permanent copy from the same source first.

Setup edits files itself, except for a new or removed entry in Claude Code: that program writes to `~/.claude.json`
while it runs, so `claude mcp add` and `claude mcp remove` do it. The commands of the others add nothing, are often
not in PATH when only the desktop app is installed, and `code --add-mcp` writes to a file that VS Code no longer
recommends.

## What the clients do

**ran** = seen on this machine with the real client and a local stand-in for the model. **docs** and **source** =
read there. "not found" = no statement found, not "no".

| client | start limit | tool call limit | output limit | picture reaches the model |
|---|---|---|---|---|
| Claude Code 2.1.358 | 30 s [1] | about 28 h; 30 min without progress; moves to the background after 2 min [1] | 25,000 tokens; text over 50,000 characters goes to a file [2] | yes (ran), original also saved as a file |
| Claude Desktop | not found | 240 s [3] | about 150,000 characters [3] | yes [3] |
| Cursor | not found | editor "around 60 minutes", CLI over ACP 60 s [4] | not found | yes, if the model takes images [5] |
| Copilot CLI 1.0.129, VS Code (Copilot) | at least 60 s [6] | docs: 30 s, up to ten times that with progress [6]; ran: a silent 75 s call succeeded | 20 KiB [6] | yes (ran, CLI) |
| Codex 0.180.0 | docs 10 s [7], source 30 s [8] | docs 60 s [7], source 300 s [8]; ran: 75 s succeeded | 10,000 tokens for every model listed in the source, 10,000 bytes for unknown ones [8] | **only without `structuredContent`** (ran) |
| Gemini CLI 0.74.1 | 10 min [9] | 10 min [9] | 40,000 characters [10] | yes (ran) |
| Windsurf, Devin | not found | not found | not found | not found |
| Zed | 60 s [11] | 60 s [11] | not found | yes (source) [12] |
| Cline | 60 s [13] | 60 s [13] | not found | not found |

| client | result with `content` and `structuredContent`: the model gets | elicitation | roots | sends a progress token |
|---|---|---|---|---|
| Claude Code | pictures and `structuredContent`; the text is dropped (ran) | form, url (ran) | yes (ran) | yes (ran) |
| Claude Desktop | not found | yes, depends on protocol version [3] | not found | not found |
| Cursor | the text; `structuredContent` alone arrives empty [14] | yes [5] | yes [5] | not found; does not extend the limit in the CLI [4] |
| Copilot CLI | everything, so the data twice (ran) | form, url (ran) | not announced (ran) | yes (ran) |
| VS Code, older Local agent | `structuredContent` and pictures; the text is dropped (source) [15] | yes | yes [16] | yes (source) |
| Codex | **only `structuredContent`; text and pictures are dropped** (ran) | form, url (ran) | not announced (ran) | yes (ran) |
| Gemini CLI | text and pictures; `structuredContent` is dropped (ran) | not announced (ran) | yes (ran) | yes (ran) |
| Windsurf, Devin | not found | not found | not found | not found |
| Zed | text and pictures; `structuredContent` is ignored (source) [12] | no [17] | no (source) | not found |
| Cline | not found | not announced (source) [18] | not announced (source) [18] | not found |

What a server started by the client sees of the shell's environment (ran, names only): Claude Code and Copilot CLI
pass everything on. Codex keeps `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` and drops the proxy variables. Gemini CLI
keeps the proxy variables and drops `SSL_CERT_FILE` and `UV_SYSTEM_CERTS`. Cline passes the short default list of the
MCP library (source [18]). The others were not checked.

What follows from this for the server:

- Only `content` works everywhere. `structuredContent` beside a picture hides the picture in Codex.
- A call becomes a job after 25 seconds: under every limit seen at work, and under the 30 seconds that Copilot
  documents.
- Ready in under 1 second, or Codex starts its first turn without the tools.
- Copilot CLI, Codex, Zed and Cline announce no roots, so the project folder has to come from the working directory there.
- The smallest output limits found are 20 KiB (Copilot CLI) and 10,000 tokens (Codex, known models).

### Sources

1. [Claude Code, environment variables](https://code.claude.com/docs/en/env-vars) and
   [time limits](https://code.claude.com/docs/en/mcp)
2. [Claude Code, MCP output limits](https://code.claude.com/docs/en/mcp#mcp-output-limits-and-warnings)
3. [Claude, building connectors](https://claude.com/docs/connectors/building/index.md): the table for claude.ai and
   Desktop. It is written for remote servers; that it holds for local ones is not stated.
4. [Cursor forum, staff reply of 2 July 2026](https://forum.cursor.com/t/agent-acp-mcp-tools-call-times-out-at-60s-with-no-way-to-configure-it/163925)
5. [Cursor, MCP](https://cursor.com/docs/mcp)
6. [Copilot CLI command reference](https://docs.github.com/en/copilot/reference/copilot-cli-reference/cli-command-reference).
   VS Code reads the same file: [MCP configuration](https://code.visualstudio.com/docs/agents/reference/mcp-configuration)
7. [Codex, MCP](https://developers.openai.com/codex/mcp)
8. Codex source at `e5704dc`: `codex-rs/codex-mcp/src/rmcp_client.rs`, `codex-rs/core/src/tools/context.rs`,
   `codex-rs/models-manager/models.json` and `src/model_info.rs`
9. Gemini CLI source at `6506765`: `packages/core/src/tools/mcp-client.ts`
10. [Gemini CLI, configuration](https://github.com/google-gemini/gemini-cli/blob/main/docs/reference/configuration.md)
11. Zed source at `51241d4`: `assets/settings/default.json`, `context_server_timeout`
12. Zed source at `51241d4`: `crates/agent/src/tools/context_server_registry.rs`
13. Cline source at `9989d14`: `sdk/packages/shared/src/mcp.ts`
14. [Cursor forum, staff reply of 4 August 2026](https://forum.cursor.com/t/mcp-tool-results-containing-only-structuredcontent-are-silently-dropped/167346/6)
15. VS Code source at `318fc67`: `src/vs/workbench/contrib/mcp/common/mcpLanguageModelToolContribution.ts`
16. [VS Code, MCP for developers](https://code.visualstudio.com/api/extension-guides/ai/mcp)
17. [Zed, MCP](https://zed.dev/docs/ai/mcp)
18. Cline source at `9989d14`: `apps/vscode/src/services/mcp/McpHub.ts`

Where the files are, beyond the above: [Claude Desktop](https://modelcontextprotocol.io/docs/develop/connect-local-servers),
[Devin](https://docs.devin.ai/cli/extensibility/mcp/configuration.md),
[Devin importing Windsurf files](https://docs.devin.ai/cli/reference/configuration/read-config-from.md),
[Cline](https://docs.cline.bot/mcp/configuring-mcp-servers). The packaged Claude Desktop for Windows reads a private
copy below `%LOCALAPPDATA%\Packages\Claude_...`; that is known from
[user reports](https://github.com/anthropics/claude-code/issues/26073), not from documentation.
