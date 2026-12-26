# Agent Map

Street view for agents: go to a real place, look around, walk on, collect what is there.
Photos, measured buildings and archive pictures arrive as files, each with its position, date, source and licence.

![A street in Paris, photographed on both sides every five metres](docs/pics/walk.jpg)

*One call: `collect` along Rue de l'Arbre Sec, Paris, 24 of its 100 views. Source pictures: Immergis pour la Ville de
Paris, May 2025, via Panoramax, Licence Ouverte 2.0; cropped and arranged.*

## Install

    uvx --from git+https://github.com/rayhankhilji/agentmap agentmap setup

This adds Agent Map to the agents it finds on your computer: Claude Code, Claude Desktop, Cursor, Codex, VS Code,
Copilot CLI, Gemini CLI, Windsurf, Devin, Zed and Cline. No account, no key.

If `uvx` is not found, install [uv](https://docs.astral.sh/uv/) first and open a new terminal:

    curl -LsSf https://astral.sh/uv/install.sh | sh                                         # macOS, Linux
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"      # Windows

The program is 110 MB and usable at once; the packages for surveying and 3D follow, several hundred MB. `--small` leaves
them out, `--print` only shows what would change, `--remove` takes the entries out again.
[Without git, with pipx, for one project only](docs/install.md)

## First thing to try

Restart your agent and ask:

> Go to the church of Saint-Germain-l'Auxerrois in Paris, walk around it and show me its best side.

Or without an agent, from a terminal:

    agentmap look "Louvre, Paris"
    agentmap explore

The first saves a photo and says where one can go from there. The second shows what has been collected in the browser.

## What it can do

| | |
|---|---|
| `look` | a photo from a place in any direction, and the ways on from there |
| `collect` | a whole street, or one building from every angle, as hundreds of files |
| `street_coverage` | which street photos exist around a place |
| `survey_place`, `measure_place` | buildings, streets, terrain and trees in metres, with the error of each height |
| `place_pictures` | openly licensed pictures and videos from public archives, old ones included |
| `footage_views` | your own videos and photos as ordered views, on the map where the files say so |

The same tools work over MCP, as `agentmap <tool>` in a shell, as `agentmap.<tool>(...)` in Python and over HTTP on your
own machine (`agentmap serve`).

## Where it is thin

Street photos come from open archives, not from Google, and those are uneven. Within 300 m of the Louvre's east side there
are over 7,000. In the centre of Sharjah there were 33, all dashcam pictures of one road. Many places have none; then the answer
says so and names the nearest. Mapillary needs a free token of your own (`MAPILLARY_TOKEN`), and that part has not yet
been tried against the real service.

Building heights are measured where a country publishes a laser survey. Elsewhere they are estimates from maps and floor
counts. Tested against 9,445 surveyed buildings in France, the US, Japan and New Zealand they were 3.7 m off on average,
towers more. Each height says how it is known and how large its error may be; where nothing is known, it says so.

With `photos=True`, `survey_place` also puts photographs on the 3D file and writes a page to walk through it. House fronts
get theirs in French cities that survey their own streets, Lille for one: there 23 of 40 did. In seven places tried in Belgium,
Germany, Poland, Italy and Hungary none could; there the walls stay plain, and photos come beside the model, from `look` and `place_pictures`.

## Good to know

- Results stay in the folder you work in, in `agentmap`, or in the hidden `.agentmap` if it is a git repository. The places you ask for go to the public archives that are searched.
- Every picture keeps its licence and author. Some require credit, or the same licence for what you make from them.
- No licence has been chosen for the code yet.

Working on it: `./check` runs everything; start with [the brief](docs/BRIEF.md) and [how we work](docs/TEAM.md).
