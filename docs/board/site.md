# site

**State: paused on the lead's request (budget), 25 December 2026.** Front page and explorer work locally on real
data. Not deployed, not linked from anywhere. Pictures: `docs/board/pics/site/`.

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
- No documentation pages. The hour slider lights the survey model only. No weather. No GLB from forge.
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
