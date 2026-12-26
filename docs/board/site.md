# site

**State: 26 December 2026. A street to walk through, second version.** Front page and explorer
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

## The street (`web/street/`, first version)
Rue Esquermoise, Lille, from one call of `survey_place(photos=True)`. Walk (keys, mouse, touch), rise to 40 m, click a
wall: photograph, date, source, licence, misfit in cm drawn on the wall, or why it has none. All text is copied from the
file, its credits and the recorded call.

    AGENTMAP_HOME=WS agentmap survey_place --place "Rue Esquermoise, Lille" --size_m 240 --photos true --full > OUT.json
    python web/bake/street.py WS OUT.json web/demo/lille --typed "THE COMMAND"     # 4 s; then /street/ of serve.py

- **One file:** `python web/bake/onefile.py web/demo/lille OUT.html` puts all of it into one page of 9.2 MB that opens
  offline with a double click (tested from `file://` with the network off: no outside requests). This is what
  `survey_place` can write beside the .glb. Open with surface: where the code lives in the package, and the format.
- It fetches nothing, not even `data:` addresses, so it also runs in a sandboxed frame with a strict policy.
- `web/demo/lille` is **not in the repository** (lead, 26 December); `bake/street.py` makes it. The file of 20.1 MB
  becomes 2.4 MB up to the first picture, code and fonts included; sharp pictures follow for what is near.
- What nobody photographed is black in the street and fades to a shaded light grey as one rises. The visitor starts where both sides are photographed. A small map, and
  "What is real here" with the numbers of the call.
- Load, for judging a phone: 44 000 triangles, 36 draw calls, textures 94 MB in the street and 82 MB at 40 m on a phone
  (169 and 180 MB on a desktop), computed from picture sizes with mipmaps. Draws only when something moves.
- Faces and plates: the lower 40 % of the 22 photographs was looked at; three people and one plate, all blurred.
- Seen in the file, for forge: jagged white rims of sky on top of some fronts; cars flat on the ground and on fronts;
  black slits between neighbouring fronts.
- The recorded call has no address, because `journal.py` keeps only text that the reply repeats. The page says so and
  shows the typed command beside it.
- Tested in Chromium with software rendering: keys, clicks, walls stop you, touch walking while looking, all 37 fronts.
  Not tested: a real phone, frame rate, Safari, Firefox, a screen reader.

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
  (they need the repository to be public). There are no automated tests for `web/`.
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
