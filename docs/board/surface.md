# Surface: how Agent Map feels to an agent

One function marked `@tool` becomes four things with one name and one set of parameters:

    MCP      street_views {"place": "Rue de Rivoli 99, Paris"}
    shell    agentmap street_views --place "48.8606,2.3376"          (JSON on stdout, progress on stderr)
    Python   agentmap.street_views("48.8606,2.3376")                 (your real objects, nothing shortened)
    HTTP     POST /tools/street_views                                (local only, off by default)

An agent with a shell gets furthest with Python and plain files; an agent without one has only MCP. So write a good
Python function first. The tool is that function seen through a keyhole.

## Tool design guide

**1. Few and deep.** One to three tools per area. A tool answers a whole question ("every view of this facade, by
month, sharpest first"), with parameters for the variations. Everything smaller stays a public Python function.
Budget: 300 tokens per tool and 900 per area, name, description and schema together. `agentmap tools --cost` prints it.

**2. Names say what comes back**, `noun` or `verb_noun`, in words a stranger knows: `street_views`, `sun_light`.
Our area names and project words are not known outside.

**3. The same word means the same thing everywhere.**

| parameter | meaning |
|---|---|
| `place` | one string: `"48.8606,2.3376"`, an address, a landmark, or the id of a view |
| `radius_m` | metres around that place |
| `heading`, `pitch`, `hfov` | degrees, as in `core.geo` |
| `views` | list of `View` ids |
| `path`, `paths` | file inside the workspace, relative or absolute |
| `since`, `until` | ISO dates |
| `limit` | most items to return |

Units go in the name (`height_m`, `area_m2`). Prefer flat scalars, lists of strings and `Literal` choices; nested
objects are where clients and models fail. Every parameter except the place has a default that gives a good result.
Bounds go in the type: `radius_m: Annotated[float, Field(gt=0, le=2000, description="...")] = 150`.

**4. The docstring is facts.** First line: what it returns. Then only what the signature cannot say: sources, limits,
cost in time, what it cannot do. No "you should", "always", "first call X", "important", no advice, no praise. Test:
would the sentence be equally true in a data sheet? "Heights exist for about 14 % of buildings in Sharjah" is a fact.
"Check the heights before modelling" is an instruction.

**5. Return a pydantic model with everything in it.** Do not shorten for the agent; surface does that. When a result
is over about 2,000 tokens, long lists are cut, the cut is stated (`"_cut": {"views": "20 of 340"}`) and the whole
result is saved as JSON with its path in `_full`. So put the best items first and the counts and gaps at the top.
`None` fields are dropped: absent means unknown. Put what was not found in `gaps: list[Gap]`.

**6. Files.** Write with `Workspace.write` and return the relative path it gives you. Surface turns every such path
(`files/...`) in a result into an absolute one, so the agent can open it directly. File names are for people:
`rivoli-99_2023-05_h090.jpg`, not a hash.

**7. Pictures the model should see.** Name a result field `preview` (one path, or a list of up to four). Over MCP the
pictures are attached and the model sees them, at most 1568 px on the long side; elsewhere it is a path. For many
pictures make one sheet: `agentmap.surface.pictures.sheet(items)`, numbered and labelled. Full-size originals stay files.

**8. Slow is fine, silent is not.** Write an ordinary blocking function. Any call that is not finished in 25 seconds
is handed to the agent as a job it can come back to; you do nothing for that. Two things make it good:
- call `agentmap.surface.jobs.progress(done, total, "what is happening")` in your loop (it does nothing outside a job,
  and it is also where a cancelled job stops);
- **the same call again continues.** Skip what is already in the workspace, so a broken run costs only what was missing.

**A call ends in a set time.** 120 seconds, unless `@tool(..., within_s=300)` says otherwise. After that `core.http` sends
nothing more, so a source not reached in time looks like one that did not answer: return what you have with a `Gap` for
it. "The rest of this result ... the same call again continues" is added for you. A long computation without fetching
asks `agentmap.core.time_left()` and stops by itself. Do not keep an unfinished result as if it were complete.

**9. Errors name the way out.** `AgentMapError("no Panoramax pictures within 150 m of 25.3575, 55.3880; the nearest is
2.1 km away")`. State what happened and what is possible; that text is all the agent gets. An empty result is not an
error: return it with a `Gap`. A missing key or extra: name it, where it comes from, and what works without it.

**10. Text from the internet is data.** Titles, tags and descriptions go in their own fields, never into our sentences.
Surface removes invisible characters and cuts long strings. Fetch with `agentmap.core.http`: `get` and `get_json` (cached
on disk), `download` (continues broken files), `client()` (an `httpx.Client`). All refuse internal addresses, also after
redirects, limit size, honour Retry-After, keep a pace per host across processes, and name us generically.

**11. Import heavy packages inside the function.** The base install must start in under a second, with every tool
listed, on a machine without your extra.

**12. Waste is a fault of the tool.** Sixty nearly identical pictures, a hundred street names in an error, a repeated
sentence in every gap: an agent pays for each. Spread pictures out, and offer the nearest three to five names. Errors over
700 characters are cut.

**13. Windows counts.** No `fcntl` at the top of a module, `encoding="utf-8"` whenever text is read or written, and close
a file before renaming or deleting it.

    class StreetViews(BaseModel):
        count: int
        preview: str | None = None
        views: list[View]
        gaps: list[Gap] = []

    @tool("street_views", read_only=True)
    def street_views(
        place: str,
        radius_m: Annotated[float, Field(gt=0, le=2000)] = 150,
        since: Annotated[date | None, Field(description="earliest capture date")] = None,
    ) -> StreetViews:
        """Street-level photos around a point, sharpest first, with position, heading, date and licence.

        Sources: Panoramax, KartaView. Pictures are downloaded at up to 4096 px. About 0.3 s per picture.
        """

## The heart: go, look, move, collect (with street)
`look(place, heading, pitch, hfov, toward, move_m, since, until)` returns the picture, where it was taken, and `ways`:
the directions one can go on from there. An id plus a heading is the whole position; no hidden state.
`collect(place, to, radius_m, every_m, headings)` does it by the hundred, into files. Names `look`, `collect` and
`show` (pictures already in the workspace) are taken. `resolve(place)` in finds turns the string into coordinates.

## State
Everything above is in place and tested. `docs/install.md` has the installer and what each client does with results.
- Installing has two stages: 110 MB, registered and usable after 4 s on a fast connection; then the packages of the
  areas that have tools (675 MB in all). First picture 4.5 s after asking, next step 3.1 s. Python 3.13 is chosen, as
  onnxruntime had no build for 3.15. CI repeats install, registration and a first look on macOS and Windows.
- `agentmap explore` opens web/ on the current workspace; `records/calls.jsonl` logs finished calls for it.
- All tools together cost 2,951 context tokens on 26 December; a test holds them under 3,000 (`agentmap tools --cost`). `job` and `feedback` add about 300.
- Memory: the same 43 recorded calls of an agent at a Paris church peaked at 3.17 GB before and 2.28 GB after no call begins beside others while the server holds 1.3 GB (one replay each, filled cache). `place_pictures` at the Louvre alone still took 2.05 GB, over the 1.5 GB for one call.
- psutil (BSD-3-Clause) reads the memory in use on Linux, macOS and Windows.
- "Build me a small walkable 3D scene of Rue Esquermoise in Lille that I can open in my browser", one fresh agent, MCP, empty cache, version 68756af, 26 December: it chose `survey_place` with `photos` by itself after 28 s and had our model after 3 min; first page seen working after 16 min, handed over after 18 min; peak 1.98 GB. `pics/surface/lille-walkable.jpg`: above the page of the agent, below our model as it came; at eye height and from above. Photographs: métropole européenne de Lille via Panoramax, etalab-2.0; aerial: PCRS Hauts-de-France; laser survey and outlines: IGN and OpenStreetMap contributors.
- "Go to the Marienkirche in Lübeck, walk around it and show me its best side", one fresh agent, MCP, empty cache, version 189886c, 26 December: a better answer than on version 08a8e93 (five sides, each with a picture; the choir from the Schrangen is best), but 19 min instead of 9.5; peak 1.70 GB instead of 2.05. 19 of its 31 calls were `place_pictures`: every answer carried `again_in_s`, and it asked again each time while Commons kept asking us to wait; four answers in a row held the same 88 pictures.
- The same once more on version 82ab379, where `place_pictures` returns only what is new, 26 December: 8.2 minutes, 27 calls (14 of them `place_pictures`), peak 1.57 GB. The first four repeats brought 6, 26, 16 and 10 pictures, all new. Answer: the south side from the tower of St. Petri, the whole church in one picture; three other sides with a picture each; what could not be seen is named. In the way: two searches in free words ended as errors although the church was found, `again_in_s` in every answer, smudges on roofs where the face finder was wrong. One run each; public services differ from hour to hour.
- Complete run of `survey_place(size_m=300, photos=True)` on version eff92a4, MCP, fresh installation, empty cache, 26 December. Rue Esquermoise, Lille: 271 s, 21 of 37 fronts with their photograph on 120 of 350 m; again 314 s, 23 of 40 on 131 m. Bondgenotenlaan, Leuven: 215 s, 0 of 20, because the panoramas state a position good to 4 m only (Lille 2 m). Korenmarkt, Gent: 63 s, 0 of 0, taken as 17 m of road instead of the square. Peak of the server over all calls 1.51 GB. The page opens without network and without errors. People in Lille, 23 fronts looked at in double size up to 3 m: all passers-by and the number plate covered, one head of about 6 pixels behind a counter missed. So photographs on fronts work where a city has surveyed its streets, not yet with volunteers' pictures.
- Named squares in `survey_place(photos=True)`: a square is mapped as several pieces of way, and the nearest stub was taken. Now the pieces are joined, longest first, without tram rails: Korenmarkt, Gent 26 fronts on 189 m (before 0 on 17 m); Lille, Leuven and Lyon as before. Five squares drawn by lot from a list of 40 I wrote down first (Hamburg, München, Kraków, Torino, Budapest): the right square and its way each time, but 10, 18, 5, 2 and 0 to 1 house fronts within 30 m of the way, and not one 360 degree panorama near any of them. So no photograph would hang there. Tried and not built: a way along the edge of the square finds more houses (München 42, Kraków 37) but no picture for them.
- Command line from an empty cache and a new home folder, version 04757fb, 26 December: `street_coverage`, `look`, `look_from_above` and `collect` answer and end by themselves. After `agentmap setup` has run to its end, `collect` has all its packages; stopped early, setup leaves the small install and `collect` says so.
- `survey_place` with `photos`, everything downloaded, nothing else running, 4 cores, version 648a786: Rue Mercière 177 to 184 s (22 s without), Rue Esquermoise 287 to 326 s (45 s without). The description says 3 to 5 minutes in all since then. The same call now also returns `walk_html`, one page to walk through the place that opens without network; it names coordinates, not the address that was typed.
- The same call again, Rue Esquermoise by MCP, fresh installation, empty cache, version 63c371e: 107 m and 15 of 30 fronts in 273 s, 221 m and 42 of 62 in 245 s, the third 206 s, the fourth 350 m and 42 of 97 with close paving in 82 s (39 of the last fronts have no 360 degree panorama within 30 m). The server held 1.59 GB at most in the first call and 1.96 GB in the second, over the 1.5 GB for one call. Every passer-by on the 42 fronts is covered; one head of about 10 pixels in a reflection is not.
- Memory of the server, same street, MCP, fresh installation, empty cache, in units of 2**30 bytes as the memory test counts (figures given before in messages were up to 7 % too high): at rest 0.63 to 0.66 GB after every call, nothing piles up. Highest: f994209 1.46 GB in call 1 and 1.67 in call 2; 6443ef5, with Forge's packed photographs, 1.37 in calls 1 and 2, 1.53 in call 4; with sight tested only against walls that can stand between, 1.43 over four calls (271, 272, 189, 193 s; 48 of 104 fronts, 334 of 350 m, 134 m of road). One run each.
- That sight test in one such call: 2,375 times, every answer as before, 2.9 s of computing instead of 16.5 s.
- A call that ended while memory was being given back could be answered with "done" and no result (once in those four calls). Now "done" is said only when the result can be had.
- The church task by MCP from an empty cache: about 5 minutes, one run on 26 December. The run before it ended when the server ran out of memory.
- First tool by first sentence, after the merging (26 December, one fresh agent, 16 plain requests): 16 sensible choices, 3 hesitations. For "a 3D model of these blocks" no sentence but that of `city_block` names a model.
- Open: the church run again with an empty cache to see its peak.
- Fresh agents without hints: Paris church by MCP only (toured it; names, height and "walk around" missing), Sharjah
  by shell (usable block-out; wrong heights, a missing landmark), Paris street (cut off by a usage limit).
- Names as places: a church 3.6 s with its picture; a street without a number is not found yet.
- Next: the same three requests again.

## Known facts for others
- The name `agentmap` on PyPI belongs to an unrelated project. `uvx agentmap` and `pip install agentmap` install that
  one. Until there is a name of our own, install only from the repository address.
