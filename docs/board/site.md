# site

**State: 26 December 2026. The street to walk through is part of the package.** Front page and explorer
work locally on real data. Nothing is deployed or linked from anywhere. Pictures: `docs/board/pics/site/`.

    python web/serve.py [workspace]        # http://localhost:8420, standard library only, read only, localhost only

## The idea
**Black is what nobody photographed.** Survey data gives the shape of a street, so it stands there as a matte black
model. Photographs colour only what their camera could see. What stays black is the gap. Vermilion is reserved for
what was measured. Light overcast ground, Overpass (a road sign typeface), no gradients, no glow.

Three directions were built from the same real data before choosing:
1. **Black model** (chosen): the only one that shows viewpoints, 3D, measurement and gaps in one picture.
2. **Unrolled street**, every front as a true-scale elevation: beautiful, but says nothing about missing or 3D.
3. **Contact sheet**, one tower from 48 places: proves "angles by script" at once. Became the second section.

## What exists
- `web/index.html`: hero that paints itself, one photograph thrown back onto the street from where it was taken
  (occlusion tested on the graphics card), 51 more, three measurements with error, what is missing, install.
- `web/explore/`: opens any workspace. Finds views, measurements and gaps by their fields, `files/ground/*/scene.json`
  from ground, and a painted place if there is one. Stand in a photograph, fade between photo and model, click a
  surface to learn which photograph it came from, sun by hour with shadows, everything also as a list with source
  and licence. On a local workspace it looks for changes every two seconds.
- Looks: observed and measured solid, derived hatched, assumed dotted, no height black.
- `web/bake/`: how the Paris street is made (fetch, surfaces, paint, publish, demo, stills). About three minutes.

## Method worth reusing (recon, forge)
Outlines moved to their own laser hits (165 of 189 walls, median shift 0.27 m), laser surface for roofs and ground,
one photograph per patch of 4 m, ray-cast visibility, one exposure gain per photograph. Metadata poses were enough.

## The street to walk through: `src/agentmap/walk/` (extra `walk`: opencv)
GLB of a surveyed place in, one HTML file out, beside it. `survey_place(photos=True)` returns it as `walk_html` (tried
with the real call on Lille and Ghent, 26 December):

    from agentmap import walk
    path = walk.save(scene, "files/forge/<id>.glb", ws, title="Rue Esquermoise, Lille",
                     call={"tool": "survey_place", "arguments": {...}, "seconds": 156})   # -> "files/forge/<id>.html"
    text = walk.page(glb_bytes, credits=text, scene=scene)                                # the same without a workspace

- Walk (keys, mouse, touch), rise to 40 m, click a wall: photograph, date, source, licence, misfit in cm drawn on the
  wall, or why it has none. All text is copied from the file and its credits. The licences of every source are in it.
- Opens offline with a double click. It fetches nothing, not even `data:` addresses, so a sandboxed frame shows it too.
- What nobody photographed is black in the street and grey from above. Where no front at all is photographed it is grey
  at eye height as well: black would be everything.
- `call` is shown as given, and whoever passes the file on passes it on too. So give it the street's name or the
  coordinates from the reply as `place`, not what the person typed: that can be a home address.
- `title`, `call` and `scene` may be missing. Without `scene` the line of the street is unknown: the map then does not
  mark fronts without a photograph.

| place, 26 December, morning | GLB | page | time |
|---|---|---|---|
| Rue Esquermoise, Lille, whole street, 35 of 78 fronts | 24.6 MB | 11.3 MB | 3.7 s |
| Rue Mercière, Lyon, 1 of 30 fronts | 12.7 MB | 5.8 MB | 2.4 s |
| Voldersstraat, Ghent, 0 of 27 fronts | 4.3 MB | 2.0 MB | 0.7 s |
| Lane near Ghent, no buildings | 1.6 MB | 1.2 MB | 0.5 s |
| Open field near Chartres, no street | 0.6 MB | 0.9 MB | 0.2 s |

- Memory: fronts, model and page in one process, Lille: peak 1.42 GB, reached before the page; the page adds nothing to
  it. By itself it takes 0.5 GB.
- `tests/walk/`: places with and without fronts, buildings, aerial picture; no outside address; every source credited;
  positions; memory with 40 fronts. They do not open a browser. By hand in Chromium with software rendering, offline:
  all five places, on Lille also keys, walls stop you, touch, all 78 fronts.
- Not tested: a real phone, frame rate, Safari, Firefox, a screen reader. The longer Lille street takes 170 to 220 MB of
  texture memory on a desktop.
- **Faces in Lille:** made anew after da2089b (forge) the cyclist and the passers-by in the street are covered. One head
  of about 8 pixels is not: a person behind the glass of the open door of the coffee shop (Bonvalot). The finder misses
  it; site's look at contact sheets missed it too, lead found it at five-fold size and covered it by hand in lead's file.
  **That file is the only one to show.** Every new run chooses other photographs: look at each shop window at five-fold
  size before showing one. Files made before da2089b are shown to nobody. The two board pictures are of site's file, where
  that shop is too small to make anybody out.
- The street's ground from panoramas (`paving`) is drawn, sharp when near, and credited. The first page kept the coarse copies until one
  walked: a check for sharp pictures was dropped when a frame was drawn first. Fixed. Its road was also packed too hard, and
  the first view stood on the softest piece; it now prefers the sharper ones. Near the crossing the panoramas are soft. One call takes about 130 m of
  street in its 300 s, and with a second call beside it no paving came: "no time was left".
- Lyon with 1 of 30 fronts and Ghent with 0 of 27 stay test cases (`street-less.jpg`).
- Seen in the file, for forge: jagged white rims of sky on top of some fronts; cars flat on the ground and on fronts;
  black slits between neighbouring fronts.

## Next, in this order (lead's review, 25 December)
1. The agent walking a street by itself opens the page: a real recorded run, sharp photographs at full size, its calls
   beside them. The pictures are the product, the model is the supporting act.
2. Seen must be beautiful and unseen must look deliberate. Torn black shreds, speckled roofs and stretched tarmac read
   as a failed scan. Clean surfaces, calm edges; try recon's textures.
3. Hero text must never run over the model, at any width.
4. The world map of coverage from Atlas: the product aims at the whole planet.
Keep: "Your agent has never been outside." and dotted outlines for assumed buildings.
No UAE data in the public repository until the lead says so: the Sharjah demo was removed on 25 December. The site needs
another place where many heights are assumed to show that look.

## Not good enough yet
- **The lead's new centre is not built:** an agent moving down a real street by itself, its calls beside what it
  sees. First thing to do on return: record a real run with `look` and `collect` and play it back, never staged.
- Hero text touches the far roof at about 1440 px. Buses and cars smear on the ground. Roofs are speckled points.
- No documentation pages. The hour slider lights the survey model only. No weather.
- `web/demo/paris` is 11 MB; `points.bin` (5.7 MB) should be halved. A phone loads about 3 MB of it, if the host
  answers byte ranges.
- **Not tested:** a real phone or graphics card (only software rendering in Chromium), frame rate, Safari, Firefox,
  a screen reader, keyboard use end to end, live updates while an agent writes, the install commands on the page
  (they need the repository to be public). There are no automated tests for `web/`, only for `src/agentmap/walk/`.
- `js/sun.js` was not compared with atmosphere's sun yet.

## Wanted
- lead: an optional place on `Measurement` (such as `line: list[LatLon]`). Lines are kept in `place.json` until then.

## Delivered by surface (f663d47), to build on
- `agentmap explore` serves this explorer from the installed package.
- **Changed by surface in `js/explore.js` while site was paused, agreed with the lead:** without a survey or a painted
  place the page opens inside the newest photograph (`newest`, `follow`) and moves along when a newer one arrives, unless
  the person has gone elsewhere; if it lies in another town, the frame moves there. Reason: after a first photograph a
  person saw an empty grey ground. The picker lists demo places only if their data is there. Tabs, the dock and the
  slider from model to photograph appear only when there is something behind them (`show`, `list`). Checked by hand in
  Chromium with a survey (as before), one photograph, none, and an agent moving from Paris to Berlin. No automated test:
  CI has no browser.
- `records/calls.jsonl`: finished tool calls in order, with arguments, seconds, preview and result. This is the source
  for replaying a real walk.

## Licences
three.js 0.170 (MIT), Overpass (OFL 1.1). Data: `web/demo/README.md`.
