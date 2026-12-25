# atlas: every street-level picture we may use, found by place

**State:** all 126,727,789 Panoramax pictures are indexed on the owner's machine: 2.81 GB, 22.2 bytes a picture, built from
the weekly public export in about 20 minutes. Every other machine gets the same answers on demand, with no server of
ours. We index metadata; pictures stay at their home and are fetched when used.

Measured on 200 places drawn by number of pictures (so mostly crowded ones), 4 cores, machine busy with other work:
| question | pictures found, median / most | first time: median, 99th percentile | again: median |
|---|---|---|---|
| near, 300 m | 678 / 21,978 | 2.0 ms, 17 ms | 0.4 ms |
| near, 2 km | 10,901 / 552,172 | 8 ms, 399 ms (95th: 151 ms) | 3 ms |
| seeing, 80 m | 62 / 2,299 | 1.4 ms, 3.3 ms | 0.3 ms |

## Python (extra `atlas`: pyarrow)
```python
from agentmap import atlas
a = atlas.open()                       # AGENTMAP_ATLAS (folder or web address) if set, else on demand
f = a.near(48.8606, 2.3376, 100)       # Pictures, nearest first
f = a.seeing(48.8606, 2.3376, reach_m=80)   # field of view holds the point; finest first (px_per_m)
f = a.box(west, south, east, north)    # everything in a box
# all three: since=, until= (exclusive), pano=True|False, copies=False
f.lat, f.lon, f.t, f.heading, f.hfov, f.pano, f.width, f.px_per_degree, f.accuracy_m, f.distance_m, f.score  # arrays
f.sources                              # who was asked: date of its export, complete here or not. Empty is not unknown
f[f.pano & (f.px_per_degree > 20)]     # select
f.views(20)                            # core View: position, heading, time, size, licence, producer, renditions
```
- On demand: the first question about a city reads the pieces it needs from Panoramax's weekly export (6.7 s for the
  Louvre, about 8 MB a piece) and keeps them; then under 10 ms. This is what Panoramax asks for instead of API calls.
- Not in the export, so not here: pitch, roll, blur. One API call for the picture that is really opened.
- Unknown stays unknown (NaN / None). `seeing` assumes 70 degrees where a source gives no field of view, and says so.
- Walls are not known here: "seeing" means direction and distance fit.
- `score` (0 to 1) is one formula for all sources from metadata alone; nobody has looked at the picture.

## Storage
One layer per source; plain Parquet, one row a picture, quadtree leaves of at most 16,384 rows, one index of leaves.
Details in `src/agentmap/atlas/layout.py`. Build: `python -m agentmap.atlas.build panoramax <folder>`.
Files are named after their content, so a weekly update changes only cells where something happened.

## The coverage number
Method, written before any result: `atlas/method.md`. The census of all mapped streets is being read; no number yet.
Known so far: 67 % of Panoramax is in France (85.0 M pictures). 1.23 % of the world's people live in a 1 km square with at
least one Panoramax panorama. That is an upper limit, not coverage: with one panorama nobody can walk a street.

## Sources
| source | pictures | licence | state |
|---|---|---|---|
| Panoramax | 126,727,789, of them 56,784,754 in 360 | per picture: Licence Ouverte 2.0 or CC BY-SA 4.0 | complete |
| OpenStreetView-5M | 5,104,806, ordinary, no heading | CC BY-SA 4.0 | complete |
| Norway Vegbilder, Chania | about 21.8 M in 360 | NLOD, CC BY 4.0 | being built |
| Mapillary | about 3 billion by its own account | CC BY-SA | reader of single tiles ready; no token, no planet run without a written yes |
| KartaView | being established | CC BY-SA 4.0 | |

- An index that holds the CC BY-SA half of Panoramax has to be published under Licence Ouverte 2.0, CC BY 4.0 or ODbL if
  it is ever published (https://api.panoramax.xyz/llms.txt). Every row keeps its licence. Nothing is published now.
- 2,963,171 Panoramax rows are marked as a second upload of the same exposure (`copies=True` shows them).
- Some pictures of one small instance (hillview) have addresses that no pattern gives; for them `extra["look_up"]` names the call.

Data used for the number: GHS-POP and GHS-UCDB (European Commission, CC BY 4.0 / reuse with credit), geoBoundaries (CC BY
4.0), Natural Earth (public domain), Overture Maps (ODbL). Library: pyarrow (Apache 2.0).
