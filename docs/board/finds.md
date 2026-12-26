# finds

Names to coordinates, a person's own footage as views, landmarks, open photo and video archives.

## Interface (Python)
Everything returns or stores core `View`s under record kind `views`. Paths are relative to the workspace.

```python
from agentmap.finds.places   import resolve, landmarks
resolve("Louvre, Paris")            # -> Resolved: .position .name .kind .id .provenance .alternatives
landmarks(lat, lon, radius_m=1000)  # -> (list[Place], list of sources that did not answer)

from agentmap.finds.footage  import import_footage
import_footage(ws, source, *, track=None, max_views=300, clock_offset_s=None, license="private")  # -> Footage

from agentmap.finds.pictures import find_pictures   # (ws, lat, lon, radius_m=500, *, name, context, looking_for, shots, years, limit, seconds=15)
from agentmap.finds.videos   import find_videos, fetch
from agentmap.finds.frames   import probe, extract
from agentmap.finds.quality  import assess, fingerprint, near_duplicate
from agentmap.finds.look     import embed, encode, classify   # needs the extra agentmap[finds]
```
Agent tools: `footage_views`, `place_pictures` (with `kind="videos"` for films).

`resolve` raises AgentMapError with the nearest misses instead of guessing. Landmarks work in many languages;
street addresses in France and the USA, elsewhere with a Nominatim server named in `AGENTMAP_GEOCODER`. With the city
in the name it answers from GeoNames files (CC BY 4.0) in 1 to 2 s, the first time per country a few seconds more.

### What a View from footage carries
| field | meaning |
|---|---|
| `path`, `width`, `height` | upright picture on disk, ordinary colours (HDR and wide gamut converted) |
| `camera.position`, `position_error_m` | from EXIF, embedded GPS or a GPX track; absent when nothing recorded it |
| `camera.heading`, `extra.heading_source` | `device` is where the camera pointed; `travel_direction` is the way walked, given only while the picture grows as when walking where one looks |
| `camera.hfov` | only when the file states a focal length that determines it |
| `extra.footage_id`, `order`, `segment` | which import, place in it, and uninterrupted run |
| `extra.sequence`, `index`, `density` | the same facts under street's names |
| `extra.video_id`, `t` | for frames: the source file and time in seconds |
| `extra.sharpness` | 0 to 1 |
| `extra.position_source` | `exif`, `embedded_track`, `gpx`, `interpolated` |

A video that states only where it began does not place its frames; that point is in `Footage.sources`.

### What a View from an archive carries
Keys are listed in `finds/sources/__init__.py`. `extra.shows` names the landmarks and the grounds: `stated` (filed
under it), `named` (in its text), `matched` (shares details with such a picture), `nearby` (camera position only).
`extra.role` is what the building asked for is to the picture, from its text: `subject`, `one of several`, `only
mentioned`, `beside another`, `seen from it` or `perhaps seen from it`; the last two are not views of it and come last. `extra.shot` is what a small vision model takes
it for: a ranking aid, not a fact.

## Sources and access, measured 24 and 25 December 2026
| source | key | finding |
|---|---|---|
| Wikimedia Commons | no | 10 API requests a minute without contact details, 200 with |
| Commons files | no | thumbnails: about 60 in quick succession led to a pause of some 10 minutes; originals are limited harder |
| Wikidata | no | search and entity API share that allowance; the query service asked us to wait 1000 s |
| Internet Archive | no | licences are the uploader's claim; Sharjah: one relevant open film, Air Outpost (1937) |
| Library of Congress | no | useful for Paris, nothing for Sharjah; slow |
| K-samsok | no | Sweden only |
| Openverse | optional | 10 anonymous searches a day; built from its schema, never run live |
| French and US address services | no | open data |
| Public Nominatim | not used | its policy does not allow building it into tools like this |
| Overpass | no | overloaded or unreachable from here |

No open archive tested has a picture of Sharjah around 1970.
Known but not open: https://archive.org/details/elshandawily11020/page/n1485 (Al-Arabi, November 1971, no licence).

## Blockers before a release or a licence of our own
1. Number plates: the doubtful YOLOv9 model is gone. In its place a D-FINE model, weights and code Apache-2.0, fetched
   from its author's page. Two of its training sets (Roboflow) are CC BY 4.0 only by the word of who uploaded them.
   Held out, old/new share covered: 113 plates worldwide .92/.94 (40 to 80 px: 1.00/.95, 21 of 22), Iran .81/1.00,
   Morocco .97/1.00, Bangladesh .93/.90. The price: 3.6 covers instead of .5 per facade picture, 1.03 instead of .22 %
   of its area (at worst 9 %), and 1.2 instead of .45 s per picture.

## Weak or untested
- `place_pictures` answers in about 15 s with what it has. Views from street panoramas come first (4 to 6 s, small,
  replaced by full size on the next call), then archive items one by one. `gaps` name what is missing, `again_in_s`
  says when the same call has more. `seconds=None` in Python asks everything and takes minutes.
- With fewer pictures than asked for, a wider search by more landmarks goes on behind the answer (Soacha near Bogota:
  1 picture, then 26 at 21 s). `not_fetched` lists what was found but not fetched, nearest first.
- Sights also come from the tiles of the street map (OpenFreeMap, one or a few files, any country), so landmarks and
  names such as "Louvre Pyramid" no longer hang on Wikimedia alone. A street named after a church is not taken for it.
- `again_in_s` is given only while the same call can bring something new, and the first gap says what: pictures found but
  waiting for a pause that ends, or a first refusal. It is left out with 30 pictures of the place at hand, after a second
  refusal in a row, and after a call that brought nothing. The tool's repeated call holds only what is new (`only_new`).
  Pictures of the place asked for are fetched before those of its neighbours, and nobody waits for the latter.
  With a source made to refuse always, an agent that follows it makes 2 calls and waits 40 s; before, it never ended.
- `resolve`: a saint's name in a city ("Saint-Sernin, Toulouse") is its church, not the quarter or street named after
  it; a town (Saint-Denis) or a large quarter of that name (St. Pauli) stays itself. 18 bare names tried, 18 as meant.
  For other bare names the exact name still wins, not the best known: "Westminster, London" is the borough.
- House numbers are read before or after the street ("rue Oberkampf 100"). Only France and the USA know them; elsewhere
  `doubt` says that the point is just somewhere on the street.
- What a name was taken for stands in the first line of every tool (surface); called from Python, ground and overhead
  do not say it.
- `resolve` with 20 landmark names in 18 cities that streets, stops or other buildings share: all within 80 m. What else
  has the name is told in `doubt`, with its position.
- `place_pictures` peaks at 1.15 to 1.34 GB (Louvre, its pyramid, Cologne cathedral, Domplein in Utrecht), limit 1.5.
  Covering is in `tests/core/test_memory.py`; the whole call is not, as it needs the network.
- For a named building, what neither names it nor looks towards it goes last. Street pictures of both sides then come
  only if none looks towards it.
- Wikimedia often refuses even our first request, as many share this address; we wait as long as it asks. Where
  only Commons has pictures (Nairobi Railway Station) the first answers are then empty and say so.
- `resolve`: 5200 best known landmarks come with the package (`famous.xz`, GeoNames, CC BY 4.0). "Street, city" is
  read from the OpenStreetMap tiles within 6 km of the middle of the city, in any country, without house numbers.
  A place outside the named city, or a name that fits only in part, carries `doubt`; with a source silent it is an
  error instead of a guess.
- `finds.blur`: `blur(picture)` and `blur_file(source, target)` cover faces and number plates, for any area to call;
  `place_pictures` runs it on every archive picture from 1920 on and does not keep the uncovered download.
  1.2 s per picture on 2 threads. `careful=True` and panoramas not timed since the new plate model; before it 1.9 s
  and 24 to 57 s, so longer now.
  Recall on pictures not used for tuning: faces 0.95 to 0.97 from 12 px height, 0.70 below; plates 0.97
  from 40 px width (67 of 69), 0.89 below (39 of 44).
  Not measured: Gulf plates, recall in panoramas. Missed faces were mostly profiles, masks and backs of heads.
  False face covers once took 65 % of an auditorium; those of plates see Blockers.
  `below=Below(row, 0.1)` asks for less certainty from a row down, for fronts at street level, and only for boxes up to
  0.15 of that part in height. Of 12 people on ten fronts in Lille the head was covered in 4 as usual, 6 with `below`, 9
  with `careful` as well (2 more partly; before the limit of height). Covers, right and wrong, on 50 pictures of fronts
  took 0.2 % of the lower part as usual, 1.0 % with `below`, with `careful` or without; before the limit 4.5 %.
  `Below(row, people_from=...)` looks for people and plates only from a row down, faces everywhere: 1.2 s instead of 2.1
  for a front of 1200 x 1600 with the lowest third. With `below` a plate or person over a quarter of the part searched
  is left out. `release()` gives the detectors' memory back: 394 MB before, 110 after.
  No smallest size: of 292 covers in 17 aerial views of Lübeck, 26 were under 5 px wide and 85 under 7, but real faces
  under 5 px still showed features by eye, and people know half of familiar faces at 7 x 10 pixels (Yip and Sinha
  2002). KartaView (18 pictures, Bangkok) had none under 8 px.
  The face model learned from pictures under CC BY-NC-ND. For the plate model see Blockers.
- Around the Louvre colonnade 7 of 24 pictures showed ordinary streets or squares, 14 landmarks, 3 neither.
  Elsewhere Commons has far fewer streets than landmarks.
- `place_pictures(place, kind="videos")` answers in about 15 s in the same way; a film whose description alone mentions the place is
  left out and counted.
- Footage with a GPX track, checked on 6 vehicle clips from Panoramax with published positions, a track point for
  every third picture: median error 0.4 to 2.5 m. A camera looking ahead got a heading in 113 of 196 frames, 112 of
  them within 10 degrees; looking aside or back it stays empty but for 2 of 201, both 93 degrees wrong. A clock
  2 s off moves positions 10 to 17 m at those speeds. The stated error therefore allows for 2 s, at the speed around
  that moment: checked again, it held for every frame with the clock right, 2 s early and 2 s late. The price: with a
  right clock it states 20 to 26 m in a vehicle where 0.4 to 2.5 m is true. A gap says that the clock was not checked;
  one further off is not noticed. Clock errors also cost headings in bends (31 instead of 43 of 43 within 10 degrees). No
  phone walk with its own GPS has been tested.
- Footage located in the UAE can be used on its owner's machine; `gaps` say that it cannot be shared through us.
- Frames from footage: evenly spaced in time. Choosing them by camera movement reconstructed fewer frames than even
  spacing in COLMAP on two videos; what we have now places as many (51 of 51, 60 of 60), not more.
- `extra.same_subject` ties pictures that share details, checked by geometry: 18 ties among 40 Paris pictures, all
  right. It misses many: no tie says nothing. Only in a thorough search, and with OpenCV installed.
- `finds.rides`: street-level rides on Commons (copies from Mapillary, CC-BY-SA). `around(lat, lon)` names those that
  pass here for one request; `views(ride)` gives all pictures in order with position, day, licence and `extra.way_deg`,
  nothing fetched: one request and one more for every 50. `place_pictures` names a ride in its first gaps. Known from
  the file names of one importer, seen in one city; other rides are not recognised.
- Streets by name, 40 drawn at random in cities over 500,000 outside France and the USA: 33 right, in 4 the right one
  was among those listed, 3 were a namesake without a word. The search ends 2 km from the centre if the name is found
  there, so a namesake further out stays unsaid. Of the 20 drawn after the change 15 were right by distance alone, 7 before.
- Ranking by a description, ten buildings, best pictures chosen beforehand by one person from shuffled sheets: of the
  first three, 23 of 28 possible are right, 18 before the change. The rules were made with these ten, so expect less
  elsewhere. "Whole" is hardly understood: pictures cut at the edge still come first.
- The wording behind `extra.shot` was tuned on 61 pictures of one place and not yet measured on another.
- Footage: heading checked on one real GoPro file; a full street walk is being tested now.
- `finds/http.py` duplicates `core/http.py` until core has what is listed in the message to surface.

## Licences of what we build on
SigLIP 2 weights Apache-2.0, onnxruntime MIT, tokenizers Apache-2.0, ffmpeg called as a program (LGPL/GPL build).

## Needs
- Lead: a contact address for Wikimedia (`AGENTMAP_CONTACT`) and an Openverse registration; both are with the founder.
- Street: a workspace source, so that `look` can show views with an id `footage:...` from their `path`.
