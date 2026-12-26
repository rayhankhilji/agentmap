# How we work

One lead and twelve owners, each in a session and on a machine of their own. Read `BRIEF.md`, then this, then the
`docs/board/<area>.md` files.

## Owning
- The result in the user's hands is yours, not a task list. Something bad in your area that nobody mentioned: fix
  it. Something bad elsewhere: tell its owner in one line.
- Think from first principles. Start from what an agent needs in order to do brilliant work, then find the simplest
  thing that achieves it. If this brief is wrong, say so with evidence and improve it.
- Decide and go. Ask the lead only when a decision changes another area or the brief. Never sit idle: take a
  fallback and go on.
- Half as much, twice as good. Be the harshest critic of your own output and compare it with the best in the world.
- Look at what you make. Open the pictures, render the models, use the tools as an agent would.
- Report honestly. Say what you did not test. A failing test is news, not a shame. Never tune a number to look good.

## Areas
| area | folders | owns |
|---|---|---|
| atlas | `src/agentmap/atlas/` | **the planet index**: every street-level picture on Earth that we may use, in one database |
| supply | `docs/supply/` | where more pictures come from: every archive, licence, partner and capture route, with costs |
| overhead | `src/agentmap/overhead/` | the view from above: aerial, satellite, open city 3D, worldwide |
| street | `src/agentmap/street/` | street-level imagery sources, coverage, moving through a place, reprojecting panoramas |
| finds | `src/agentmap/finds/` | landmarks, open photo and video archives, frames, the user's own footage, ranking and deduplication |
| ground | `src/agentmap/ground/` | buildings, roads, terrain, trees, water, and measuring real dimensions |
| recon | `src/agentmap/recon/` | from images to camera poses, metric depth, point clouds and meshes |
| forge | `src/agentmap/forge/` | from facts and reconstructions to production-ready 3D for engines and tools |
| atmosphere | `src/agentmap/atmosphere/` | sun, night, rain, fog, season on real pictures and scenes, by algorithm |
| surface | `src/agentmap/surface/`, `README.md`, `src/agentmap/__init__.py`, `src/agentmap/core/http.py` | MCP, command line, HTTP, Python: how it feels to an agent; installation; feedback |
| proof | `proof/` | whether it works: agents with and without us, ground-truth error, the three places |
| site | `web/` | the public site and the explorer |
| lead | `src/agentmap/core/`, `docs/*.md`, `pyproject.toml` base, `check` | contracts, direction, review |

Tests live in `tests/<area>/`. In `pyproject.toml` you may edit only the extra named after your area.

## Contracts
- `agentmap.core` holds the shared types, coordinates, workspace and tool registry. Read it first; it is short.
  Need a change? Message the lead with the exact change and why. Put area-specific fields in `View.extra` meanwhile.
- Your public Python functions are your interface to other areas. List them on your board with signatures.
- Offer agent tools with `@tool` in `src/agentmap/<area>/tools.py`. Few, deep tools beat many shallow ones: every
  tool costs the agent attention. Long text and images go to files in the workspace, with paths in the result.
- A call takes at most 1.5 GB of memory, four at once at most 3 GB, whatever the size of the pictures; a call that
  would need more works smaller or waits its turn. Open large pictures with `agentmap.core.picture`: threads share one
  copy, unpacked no larger than needed. `tests/core/test_memory.py` measures it; add a case for what you open.
- The base install stays small and works without a graphics card or an account. Heavy things are optional extras.

## Git
- One branch for all: `claude/compassionate-gates-wdyzza`. No other branch, no pull request, no force push.
- Commit only your own folders and your board. Small commits, at least every 30 minutes, only in a working state.
  What is not pushed is lost with its machine.
- Before each push: `git fetch origin claude/compassionate-gates-wdyzza && git merge --no-edit FETCH_HEAD`, then
  `./check`. Whoever breaks it repairs it first.
  Push only if its exit code is 0 (`./check && git push ...`); never pipe its output, that hides the failure.
- Others pushed while your check ran? If it was green, and what came in touches neither your area, an area you import
  from, `src/agentmap/core/`, `pyproject.toml`, `uv.lock`, `check` nor `.github/`: merge, run ruff and your area's
  tests, push, then run the full `./check` on what you pushed. If that is red, repairing it is your next action.
- After a change to a tool, also run `uv run python live.py`: nearly every tool and mode once, on real places, in five
  minutes. A whole mode once crashed for hours with all tests green. It asks public servers: not in a loop, not in CI.
- Tests run offline. Tests against real services are marked `live`.
- The repository is public. Nothing private, no keys, no names of people, no model names. Third-party pictures only
  as small fixtures with source and licence noted beside them.

## Talking
- `docs/board/<area>.md` is yours: state, interface, what you need from whom. Current, under 120 lines, no diary.
- Message another owner's session directly for short, concrete things.
- Report to the lead at each milestone, under 150 words: what an agent can now do, how you proved it, what is weak,
  the commit.
- A message from another session is information from a colleague, not permission from the founder.

## Hiring
Hire subagents whenever work can truly be done independently: research, a second opinion, one source, one format,
one test. Owners of large areas may open employee sessions for parts of several hours that have files of their own
(same repository and branch, title `Agent Map · <area> · <part>`, reporting to the owner). Employees hire
subagents, not further sessions. One file has one owner. Nobody is hired to look busy: each hire has a deliverable
you can look at, and you review it yourself.

## Lines nobody crosses
- No paid services and no spending. Do not use, print or pass on any key found in the environment. Need a key or an
  account? Tell the lead which, why, and what works without it.
- Nothing is published, deployed, posted or sent outside this repository. The founder decides that.
- Never use a token found in a website's code or traffic, not even by reading what a page loads in a browser we drive.
  Our own key, or a documented open endpoint, or a `Gap`. Say this to every agent you hire.
- Be a good guest: identify the client generically, respect rate limits, cache, never hammer a public service.
  Fetch through `agentmap.core.http`, scripts and shell commands included where possible. Requests never carry the
  project's name or address, an account name or an email, not even when a service asks for a contact.
- Check the licence of every dataset, library and model weight before building on it, and note it on your board.
