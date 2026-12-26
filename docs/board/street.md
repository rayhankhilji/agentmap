# street: Street View for agents

**State:** go, look, move and collect run live wherever Panoramax or KartaView has pictures. Checked by eye in Paris,
Strasbourg, Lille, Lyon, Reims and one sparse place outside Europe with a single dashcam drive.
Mapillary is written to its documentation and **has never been run against the real service**: it needs a token of
our own in `MAPILLARY_TOKEN`. Without one the answers say it was not asked. Samples: `docs/board/street/`.

## Agent tools
- `look(place, heading, pitch, hfov, toward, move_m, since, until)`: one picture, where it was taken, `ways` on,
  `other_dates` from the same spot, `gaps` where imagery ends. The picture faces the `heading` asked for, also after
  a move; `moved_heading` says where the street led. `target_visible` tells whether a building hides `toward`,
  `below_street` whether the camera seems to be in an underpass. Without a `pitch` the view is tilted up past the
  camera car (`camera_car` says so); flat pictures stay whole and `usable` gives the part without it. The returned `id` is the whole position.
- `collect(place, what="sides"|"fronts"|"streets"|"facade"|"building"|"nearby", start, to, length_m, every_m, heading, reach_m, limit, since, until)`:
  hundreds of views as files with contact sheets.
- `street_coverage(place, radius_m, since, until)`: what exists, before promising anything.

## Python
```python
from agentmap import street
p = LatLon(lat=48.860, lon=2.341)
street.look("48.860,2.341", heading=90, hfov=60)          # Look
street.walk(p, street="Rue de l'Arbre Sec", length_m=250, every_m=5, look=("left", "right"))   # Walk
street.walk(p, to=LatLon(...))                            # shortest way over places where pictures exist
street.angles(p, toward=None, reach_m=60, limit=40, rectified=3)     # Angles: one facade from everywhere
street.around(p, reach_m=60, limit=80)                   # Views: every side of one building, gaps for the others
street.coverage(p, radius_m=250)                          # Coverage
street.index(p, radius_m)                                 # list[Found]: every listed picture, nothing downloaded
street.fetch(views, width=None)                           # untouched source pictures (whole panoramas), for recon
```
- `Walk` and `Angles` hold `views: list[View]`, `gaps`, `licenses` (counts), `preview` (contact sheets). Views are also
  stored as record kind `views`; files are in `files/street/<look | walk_... | facade_...>/`.
- A derived view is an exact pinhole camera: position, heading, pitch, roll 0, hfov, principal point in the centre.
  `provenance.parents[0]` is the source panorama; `fetch([view])` gets it whole (12288 x 6144 in Paris).
- `View.extra`: `quality` {sharpness, brightness, clipped, foliage}, `sequence`, `camera_model`,
  `source_px_per_degree`; in walks `step`, `at_m`, `side`, `wall_m`; for facades `distance_m`, `off_square_deg`,
  `visible`, `px_per_m`; rectified ones `metres_per_pixel`, `facade_width_m` and what was `assumed`.
- `agentmap.street.optics`: `rotation`, `angles`, `view_rays`, `plane_rays`, `pixels_of`, `reproject`.
  `agentmap.street.quality.measure(image)` works on any picture.
- Panoramas: the image centre looks along `camera.heading`; pitch and roll are given where the source has them.

- `no_share_alike=True` everywhere: only pictures whose licence is known and has no share-alike condition, applied
  before choosing. What was left out is counted in `gaps`.

- `collect(place="Rue de l'Arbre-Sec, Paris", start="Rue de Rivoli", to="Rue Saint-Honoré")` needs no survey first.
  Names may differ in case, accents, hyphens, apostrophes, short forms or one letter; the answer has `street` as mapped
  and `route`. 12 views took 16 s from an empty cache, 44 views 34 s; the camera car is in none of them.

- `collect(what="ahead")`: only the views along the way, pitch 0. Where the camera car reaches into a level view, the view is
  narrowed to 75 degrees at most and `extra["camera_car"]` says how much of the picture it still fills. A camera that leaned
  without recording it still gives a leaning picture. A walk now ends in the middle of the street named in `to`, and every
  walk writes `index.md` (`index` in the answer): file, metres, side, position, heading, pitch, date, credit, original.
  Tried on Rue de l'Arbre Sec, Rue Mouffetard, Rue de la Bourse (Lyon) and Rue Nationale (Lille): all reach the end street,
  15 to 24 s. 350 m from an empty cache take about 20 s (Toulouse 20 s, Bordeaux 22 s).
- `collect(what="fronts")` / `street.fronts(...)`: every front on both sides of a street, straightened, with side, metres
  along the way, width, height, what hides it (`hidden`), lean and roof line, plus one drawing per side at one scale.
  Fronts over 16 m are joined from several cameras; missing parts stay grey. The drawing has a ruler in metres and
  evened brightness; the files per front keep the brightness they had.
  Each panorama is levelled from its own picture first (`level.py`: upright edges give the tilt, ledges against the
  mapped walls the heading; `extra["levelled"]`, `extra["recorded_heading"]`). Panoramas tilted on purpose by up to
  9 degrees were solved to about 1 degree. A front whose ledges or uprights still lean, or whose pose nothing confirms,
  is left out with the reason, and shown "from the side" if any picture has it (`oblique`, `oblique_part`).
  Scale: `scale.py` measures how far the camera really stood from the wall by drawing two pictures of the same drive onto it.
  Recorded positions were 0.3 to 1 m off to the side in Rue de l'Arbre Sec (Paris) and 0.5 m in Lyon, 5 to 20 % of the size;
  measured, the houses fill their outline to within 1 to 3 % where checked by eye (six fronts). `scale_measured` is False
  where no second picture matched or the source gives rough positions (4 m); then 20 % is possible.
  Each front has `building` (Ground's id), `height_m` and `height_from` (the basis and its error; mostly floors, not laser).
  Buildings at the street without a front are named in `gaps`.
  A rough position counts against a picture the more, the narrower the house; if it is used all the same, `doubt` says so.
  Ten streets drawn at random where 360 pictures exist, judged by eye: 4 fit to show someone, 1 half, 2 not (garden walls,
  hedges), 3 have no building mapped along the road.
  The thresholds were set on those ten. Ten others drawn afterwards: 3 fit to show, 4 half, 2 not, 1 without buildings.
  A third ten with the same thresholds, five in France and five elsewhere (Norway, Belgium, Italy, two in the USA): 1 fit to
  show, 4 half, 3 not, 2 without a front; none of the five outside France fit. So over the 20 streets the thresholds were not
  set on, 4 fit: about 1 in 5. Most that fail are roads with hedges, gardens and houses set back. Rows of houses in towns do well.
  Dark overcast sky and a black zenith that ends in a slant are still taken for part of the house, so too much sky stays.
- `collect(what="streets")` / `street.streets(center, radius_m=250, limit=200)`: every 10 m of both sides of every street in a circle,
  pictures chosen before downloading, and `index.csv` with street, side, building, picture, and a label
  (front, partly, blocked, no building, none with the reason). "front" means within 45 degrees of
  square, within 30 m and in the middle half of the picture. Each picture is in `views` once. Sides without a building are
  left out unless `open_sides`; `shown` counts sides with buildings. Toulouse, 250 m, empty cache: 936 sides, 56 % shown, 108 s.
- `look` at a named building stands where the whole of it shows best and frames it (pitch and hfov by itself); `toward`
  frames it from the place given; an address is seen from its door. A coach in front makes it try elsewhere, up to three
  times, or say so. Of six looked at, five were as a person would choose; Strasbourg cathedral, mapped in parts, was not.
- Where nearly every picture looks along the street, `sides` gives the views ahead and back and says so
  (Rue Sainte-Catherine, Bordeaux: 49 views in 21 s instead of 1).
- `building`: the best eight views of each side (five if more than two sides show), plus one of the whole if a picture shows it (Saint-Germain l'Auxerrois 34 s from
  an empty cache). Sides broken up by
  buttresses are taken from the box around the outline (Basilique Saint-Sernin, Toulouse: all four sides). The view of the
  whole is the best of six by what hides the lowest eight metres; seen by eye on three churches. A name that stands for a
  quarter ("Saint-Sernin, Toulouse") gives the nearest house, and nothing warns of that yet. Where the only drive past a side
  met a lorry, the lorry stays.
- Memory: records stay in arrays until chosen. Above 25,000 in an area they are thinned evenly (whole drives, panoramas and
  finer pictures first), and `gaps` says how many were not compared. Tests for the peak are in `tests/core/test_memory.py`.
  Peaks measured with the server's memory setting: walk of 1,500 m on Rue de Rivoli 1.47 GB, fronts in Rue Esquermoise 1.32,
  building Saint-Germain l'Auxerrois 1.40. Used as a library without `picture.keep_no_spare_memory()` it can be twice that.
- `fronts` failed on a street drawn by lot (Rue Clos Poncet, Villeurbanne): the agent rebuilt all fronts by hand in ten minutes.
  Closed since: views "from the side" that show one balcony or pavement, hedges as fronts, the half-empty front 4, and most
  of the seams, by putting the cameras of a drive right together (`align.py`).
- `align.py`: the seams of long fronts are measured with the recorded cameras first. Where one misses by more than 15 cm, or a
  piece was refused, up to 30 panoramas of one drive, 4 m apart, are solved together against the outlines, in 30 s at most;
  after that the recorded values stay. `seams` gives the misfit of each; above 15 cm or with too little to compare a line in
  the picture marks it and `doubt` names it.
  An experiment before had an aim set in advance: median 10 cm at most, never above 15. It reached a median of 6 cm, but one
  of 10 measurable seams had 22, and 3 of 13 could not be measured. The aim was missed. Building it in with a limit for each
  seam was decided after seeing that.
  In the product: Villeurbanne 6 of 8 seams joined (one before), 38 s, 1.4 GB; Rue Mouffetard, Paris 1 of 7, 51 s: its two
  60 m "fronts" are several houses in a bend and not one wall. How many join depends a little on chance: with other random
  draws 7 or 8 of 9 (Villeurbanne, bench). Tuned on these two streets, so they prove nothing about others. Patches kept out
  of the fit miss each other by 5 to 8 cm. A drive may shrink or stretch by some 3 % in this, more in Rue Mouffetard (7 m).
  Rue Esquermoise, Lille needs none of it: its 11 missing fronts have no photograph.
  Later numbers: with the picture check below Villeurbanne joins 4 of 8 in 48 s; comparing cameras now takes 1.0 GB, not 1.6.
- `fronts` gives `wide` beside `preview`: the same picture with at least 60 cm of the houses next to it, and `wide_adds_m`; and
  `pavement_m`, how high above the lower edge the wall meets the pavement (`pavement.py`, from the forge). The edge is drawn
  a metre below the pavement for a camera assumed at 2.5 m. In Rue Esquermoise the pavement is found at 1.70 to 1.98 m, so
  that camera was near 1.7 m. The scale does not depend on it. Not checked against a survey.
- `fronts` on ten streets drawn by lot, five outside France, judged by eye by the maker of the tool, rules written before the
  draw. Useful: the front from the ground up over 80 % of its width, straight, nothing twice. Partly: the right wall, with
  less of it or a marked bad seam. Warned: not that, and `doubt` says so. Wrong: not that, without a word.

  | | fronts | shown | useful | partly | warned | wrong |
  |---|---|---|---|---|---|---|
  | first ten | 126 | 90 | 38 | 16 | 12 | **24** |
  | ten others, after the check | 80 | 27 | 12 | 5 | 7 | **3** |

  Wrong were hedges, sky, car roofs, walls of tiles and gaps between houses. A straightened picture now needs wall in the
  lowest rows (`facades.bare`, picture model), set on the first ten and on Lille, Lyon and Villeurbanne; the second ten were
  drawn after that. The three left: a hedge at a corner, a pole before the sky (fronts 4 m wide) and half a gable. One street
  of each ten has no building in the map. Looked at afterwards: the best refused picture of 45 fronts of
  the second ten. About 8 show a usable house, two of them refused for leaning ledges that look level; the others are hedges,
  sky, poles, or the gap between houses. Of the 38 useful fronts of the first ten about 5 are refused now. Two streets gave 29 of those 38, one gave 8 of
  the 12. Fifteen useful fronts of a hundred is little; the rest is honest silence, not coverage.
  Tried and dropped: the share of sky at wall height, as white walls look the same.
- Recorded directions of panoramas: a heading stored without its minus sign is put right from its value. Any other is checked
  against the track of its drive and only doubted (in `gaps`), never turned. Turning by the track was tried and dropped: where
  the pictures could be compared, the recorded headings were right and the car was backing up or standing. The doubt is for
  headings askew to the track by 27 to 63 degrees from the nearest usual mounting (forwards, backwards, sideways).
  In six French city centres it marks 18 of 14,697 panoramas; with the lost sign put back in on purpose, 5,834 of 7,429
  (79 %). A fault of 90 or 180 degrees goes unnoticed, and so does one where the camera hardly moves.
- `look` says `target_visible` only if neither buildings nor trees nor vehicles hide the lowest eight metres; the limits for
  that (30 and 80 %) are set by hand, not calibrated.
  Where a building hides its foot and its mapped height shows above, or no height is mapped, the answer is null and `gaps`
  says which. Where the picture faces elsewhere it is false. `look` asks KartaView if nothing else lies within 60 m
  (Lübeck, Marienkirche: "nearest 108 m" before, now a picture 82 m from it).
- `nearby` takes the pictures that differ most in place, direction and date.

- KartaView: at most 100 requests an hour for all processes of a user, pictures included (`budget.py`), and only where
  other sources list fewer than 20 pictures. When they are used up a gap says so with the time it goes on. Its views have
  faces and number plates covered where detected (`extra["privacy"]`), never all of them; `fetch` gives the source untouched.

### Where the cameras really stood (`drift.py`), 26 December
Receivers report late, so a whole ride can lie metres back along its way. The corners of houses are upright edges in a
panorama, and the map says in which direction they stand from any spot; one shift that changes slowly along the ride has to
fit them all. `fronts` moves the panoramas by it and says so in `gaps`. It counts only where odd and even pictures agree
within 1.1 m, it fits far better than the same edges turned at random, and no other shift (one house on, in a row of equal
houses) comes near. Otherwise nothing moves. Set on Rue Esquermoise, Lille, where 69 of 88 stretches count and none is off by more
than 1.5 m; made-up terraces of equal houses are never moved by a whole house.
- Rue du Taur, Toulouse, 300 m (recorded error 4 m, found 2 to 7 m): 57 of 66 fronts shown, 6 with a doubt; before 38, all with a doubt.
  Shop signs against OpenStreetMap: 22 right, 0 wrong, 35 cannot be told. Fronts 9, 10 and 24 are still 1 to 2 m off.
  Two independent measurements agree: Forge matched the paving stones of opposite passes and got 4.2 m ahead in riding direction,
  about a second; the house corners give about 6 m on most of the way north and 2.5 m on the way south, 4.2 m on average. That
  they differ by direction means it is not one constant lag: speed or a fixed offset of the receiver, not told apart yet.
- Rue Esquermoise, 300 m: 47 of 85 shown as before; signs 26 right, 0 wrong, 21 cannot be told. 34 of the 38 others have no
  panorama within 30 m.
- The twenty streets, judged by eye by the one who built it: 84 fronts shown, 55 with a warning; of the 29 without, 22 useful,
  5 partly, 2 wrong (roofs behind a hedge in Avenue Pierre Mendes France). It was tuned on these, so this is no fresh test.
- Weak: it needs 16 pictures of one ride (for fewer see below) and houses close by; wide streets, squares and gardens stay as recorded. The first call
  on a street loads for up to 20 s, a second gets further.

#### Rides with few pictures (`skyline.py`)

Volunteers often leave 10 to 20 m between two pictures, too few for the corners alone. Then each panorama is compared as a whole: how
high the roofs stand against the sky in every direction, side streets included, and where one house front gives way to the next.
The map says what both would look like up to 18 m along and 8 m beside the recorded spot. A ride of 10 or more pictures is moved
only if roofs alone and walls alone agree within 1.5 m, odd and even pictures agree, and every place more than 2.5 m away fits clearly
worse. The 3 m rule is unchanged.
- Set on Lille, Toulouse, Lyon and Leuven. Pieces of these rides laid 50 or 65 m from where they were taken: 0 of 330 accepted. Left
  in place: 129 of 165 accepted, none wrong where the right place is known. The pieces overlap, so these are not independent.
- Bondgenotenlaan, Leuven, 120 m: 20 of 20 fronts shown, 1 with a doubt; before all pictures had one. Signs against OpenStreetMap,
  read by the one who built it: 12 right, 0 wrong, 8 cannot be told. The record says 4 m; the two rides stand 9 to 12 m off, one also
  5 m sideways. A fit one house off looked right to the eye; the shops showed that it was not.
- Two streets abroad drawn by lot: this method moved nothing in either, so they show only that it holds back. The twenty streets,
  Lille and Toulouse are unchanged. The gain is so far shown in one street.
  - Kurpfalzstrasse, Mannheim: 10 of 10 fronts shown. The older corner method moves a ride of 50 pictures there by 3 m. Signs: 6
    right, 0 wrong, 4 cannot be told. 8 have a doubt, but 7 of these are only about seams. What stopped the new method on a ride of
    14 pictures: some stand under an arcade, trees cover the sky, and roofs and walls disagree by 6 m. Better heights would not help.
  - Rua 4A, Brasilia: 1 of 16 shown, with a doubt. What stopped it: the map's roofs miss the real ones by 7 to 9 degrees wherever
    the camera is put and however it is turned, although 82 percent of the walls have a height (middle value 9 m, while blocks of
    five and more floors stand there). The heights or outlines seem wrong, not missing; measured heights might open this street.
- The views of `fronts` state the corrected position and its error; `extra.recorded_position` keeps what the record said.
- Weak: heights are guessed (14 m) where the map has none, which was 86 percent of the walls in Leuven; it needs side streets or
  roofs of different heights. It adds up to about 10 s to a call. `look` and `sides` do not use it yet.

#### Can one ordinary photograph be laid on a front? Not by itself

One hour on 26 December, no tool built. Ten photographs from Wikimedia Commons, five each of Marienplatz (Munich) and Piazza San Carlo
(Turin), chosen by eye as the best of the first 72 near each square, before any calculation. Place, direction, tilt and, where not
recorded, focal length were searched within 75 m, roofs against the sky, as above. Rule set before the last run: typical error below
1 percent of the picture's width, and the next best place at least 20 percent worse.
- Accepted 0 of 10, so none right, none wrong, 10 refused. Nine have a second place that fits within 10 percent; the tenth misses by 2
  percent of its width. The best guess, not accepted, looks right for one of the ten (the two churches, Turin).
- Why: a photograph that shows a long front squarely sees a straight roof edge and neither end, so it fits anywhere along the front.
  This is a limit of the picture, not of the search. Views with two corners or a side street hold more, but show no front squarely.
- All five of Munich carry no camera data and the same coordinates, the middle of the square. Four of the five in Turin state the
  focal length. The map knows a height for 79 percent of the walls in Munich and 10 percent in Turin.
- The sky line was found badly under a white sky (Munich), so those five say less about the method than Turin does. Joints between
  houses were not used as a second clue.
- Most pictures are no help at all: the 72 of Marienplatz are nearly all of people at one event.
- Not tried: titles often name the building ("Palazzo Solaro del Borgo", "Santa Cristina e San Carlo"). A name gives the house without
  a position; the picture could then be offered as a view of that house, not laid on its front.

A front whose ledges lean by 2.5 to 12 degrees is made again with the camera turned by that much, and kept if it is then level
(five of six in Toulouse). Comparing neighbours no longer lowers the stated position error: it tells the distance to the wall,
not the place along the street.

Open, seen in Rue Esquermoise: front 12 is half hidden by a rental truck and `hidden` says 0.0, with as much wall counted (0.67) as on
clear fronts, so no other camera is tried. Front 53 is joined from a sunny and a shady picture. From 186 m on there are only flat
pictures; the two rides of 2024 and those of 2023 looked at face along the street, so they give no straight fronts.

### Where a direction comes from
`extra["heading_from"]` of every view: measured by the walls on the map, by pairs of photos, `only the line of travel`, or the
picture's own record, not checked. In Rue du Taur and in one ride in Lyon the recorded heading is only the way to the next
picture. The walls tell a direction to the nearest quarter turn only; a record that is 90 degrees off stays
wrong. One known cause is found and said (`heading_doubt`): somebody on foot who turned round while the record followed the way, as at
the wrong picture in a square in Turin (96 degrees; two others there, whose record is right, are not doubted). Walls that are not clear turn a heading by at most 20 degrees.

## Known limits
- `hidden` finds a lorry's side, not one half in the picture or scaffolding; on 99 tiles of a street it was not tuned on it
  found one van, missed three and was wrong once. Fronts are told apart by the map: two houses mapped as one stay one,
  and where the outline is wrong a front can run past the end of its house.
- Levelling needs opencv (`street` extra) and straight edges; without them the recorded pose is used, and most fronts are refused.
- Rue Sainte-Catherine in Bordeaux has no panorama within 30 m of its middle, only flat pictures looking along it: no
  straightened fronts there, 29 of 31 from the side.
- `below_street` comes from mapped tunnels and an assumed ramp of 70 m. In one underpass 9 of 10 cameras were right.
- The camera car is measured per drive from what stands still in 12 of its pictures (`car.py`); right in the 7 drives
  looked at. A thumb, a sun visor or a drive with fewer than 8 pictures here goes unnoticed.
- Headings measured from a drive (`extra["heading_from"]`, `heading_error_deg`) were checked by eye on one
  drive only, where 6 pairs agree on 9 degrees right of travel. They need opencv (`street` extra).
- Position error is what the source says (2 to 4 m typical), so the scale of rectified views carries that error.
- Facade views that disagree with the others are marked `clear: false` and come last (a tree or a bus, usually). It is
  a comparison, not recognition.
- With the `finds` extra a small image model says how much of a facade view is wall, vehicle or tree
  (`extra["shows"]`, in eighths of the picture) and the order follows it. Checked by eye on two sides of one church.
- `building` takes the longest wall per direction from the mapped outline; recesses and annexes are left out.
- Metres per pixel of a rectified view hold on the wall plane only: a gable set back behind it is larger than it reads.

## Sources
| source | licence | state |
|---|---|---|
| Panoramax | per picture: Etalab 2.0 or CC BY-SA 4.0 | listed by `atlas` once a region is loaded, live until then |
| KartaView | CC BY-SA 4.0 | live; asked when the faster sources list fewer than 200 pictures |
| Amsterdam | see `sources/amsterdam.py` | live; asked under the same condition, about 25 s |
| Mapillary | CC BY-SA 4.0 | written, never run live: no token |
| Outlines and street names: OpenFreeMap tiles of OpenStreetMap | ODbL; only steer selection | live |

What else is open worldwide, with endpoints and what was ruled out: `docs/board/street-sources.md`.

## Wanted
- ground: a light call for outlines with heights and road names (no laser data), to replace my OpenFreeMap reader.
