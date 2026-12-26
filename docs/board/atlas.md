# atlas: every street-level picture we may use, found by place

**State:** four sources, 159.0 million pictures, are indexed on the owner's machine. Panoramax: 2.81 GB, 22.2 bytes a picture, built from
the weekly public export in about 20 minutes. Every other machine gets the same answers on demand, with no server of
ours. We index metadata; pictures stay at their home and are fetched when used.

Measured on 200 places drawn by number of pictures (so mostly crowded ones), 4 cores, machine busy with other work:
| question | pictures found, median / most | first time: median, 99th percentile | again: median |
|---|---|---|---|
| near, 300 m | 678 / 21,978 | 2.0 ms, 17 ms | 0.4 ms |
| near, 2 km | 10,901 / 552,172 | 8 ms, 399 ms (95th: 151 ms) | 3 ms |
| seeing, 80 m | 62 / 2,299 | 1.4 ms, 3.3 ms | 0.3 ms |

## Python (extra `atlas`: pyarrow; making the coverage number also needs `ground`)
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

### At 5 billion pictures (projection from the measured columns, not a test)
| | measured, 126.7 M | 5 billion, 16-byte ids | 5 billion, 8-byte ids |
|---|---|---|---|
| bytes a picture | 22.2 (the id is 16.0 of them) | 22.2 | 14.2 |
| all files | 2.81 GB | 111 GB | 71 GB |
| index of leaves, read on opening | 0.39 MB, 12,960 leaves | 15 MB, about 511,000 leaves | the same |
| build on 4 cores | about 20 minutes | about 13 hours if it grows in step | |
| storage a month (Cloudflare R2, $0.0185 a GB) | $0.05, inside its free 10 GB | **$2.05** | **$1.31** |

- Without a server: opening takes 3 requests and 0.7 MB. A first question about a place took 1 to 4 requests and about
  0.6 MB at 100 m, up to 12 requests and 18 MB at 2 km in a city centre (10 cities, Panoramax files behind a plain web server).
- Traffic from R2 is free and requests cost $0.36 a million after the first 10 million a month: 100 million questions a
  month at 4 requests would be about $140. Nothing has been booked; the founder decides.
- Weak point: 15 MB on opening is too much for a single question. Beyond about a billion rows the index of leaves has to
  be cut per file, so that one opens only the part needed. Crowding also grows: 40 times the pictures are not 40 times
  the area, so questions in city centres get slower. That is not measured.
- First complete round of the harvester on real data, 25 December 2026, 22:10 UTC, 21 minutes: all four sources asked, none
  had anything new, so 0 added. Removed because their country is left out: 1,035,726 Panoramax, 409,534 OpenStreetView-5M,
  10,258 Norway (a strip along the Russian border), 0 Chania. Nothing refused. Not shown yet: a real update with new
  pictures; the next export has to appear first.

## The coverage number (Panoramax, OpenStreetView-5M, Norway, Chania; 25 December 2026)
**An agent can walk 0.33 % of the streets around the average person's home; 0.59 % if only the countries we show are counted.**
In a further 0.48 % (0.77 %) there are only ordinary photos. Method, written before the result: `atlas/method.md`. Maps:
`atlas/coverage.png` (blue is drawn wider and stronger than true, or it would hardly be seen), `atlas/missing.png`.

| | whole world | without the eleven countries left out |
|---|---|---|
| people | 8.19 billion | 4.55 billion |
| streets on the map | 52.6 M km | 39.7 M km |
| around the average home: walkable / walkable and sharp | **0.33 %** / 0.04 % | **0.59 %** / 0.07 % |
| around the average home: ordinary photos only | 0.48 % | 0.77 % |
| walkable, taken in the last five years | 0.31 % | 0.56 % |
| street with any picture | 573,000 km, 1.09 % of all | 560,000 km, 1.41 % |
| of it walkable (360) | 277,000 km, 0.53 % | 277,000 km, 0.70 % |
| people without a single picture in their square kilometre | 6.9 billion, 84 % | 3.4 billion, 76 % |

The whole-world column still counts the pictures that stood in the left-out countries before they were removed.

| walkable, by source | whole world | countries shown | street |
|---|---|---|---|
| Panoramax alone (OpenStreetView-5M has no panoramas and adds nothing) | 0.312 % | 0.563 % | 225,000 km |
| with Norway and Chania | 0.327 % | 0.590 % | 277,000 km |

Norway and Chania state no picture size; the width found in opened samples (59 and 40) stands in for it. Norway adds many
kilometres but few people, for its camera cars drive the main roads.

What each number does not mean:
- *Walkable* does not mean the agent sees the whole street: panoramas stand on the roadway, some are old, some blurred.
- *0.33 %* is an average over people, most of whom have nothing. In Lyon it is 81 %, in Lagos and Mexico City 0.00 %.
- *Any picture* does not mean one can see the street: often it is one photo in one direction every few hundred metres.
- *A person with a picture in their square* cannot yet walk their street. One picture there is enough to be counted.
- *0.59 %* is not better coverage than 0.33 %. The same streets are divided by fewer people.
- *What leaving eleven countries out costs us today* is small: under 20 km of walkable street, 13,000 km with any picture. What it
  costs us later is large: 44 % of all people live there.

Countries over 1 M people, walkable: Norway 23.1 %, France 21.8 %, Belgium 13.6 %, Cyprus 9.6 %, Taiwan 9.5 %, Serbia 6.9 %, Czechia 3.3 %,
Netherlands 3.1 %, Ireland 2.4 %, Croatia 1.9 %, Germany 1.5 %, United States 0.22 %. Cities over 0.5 M: Lyon 81 %, Bordeaux 74 %,
Toulouse 66 %, Lille 60 %, Amsterdam 35 %, Brussels 30 %, Paris 28 %, Marseille 21 %, Taipei 19 %, Oslo 16 %.

The twenty largest cities with less than 1 % walkable, among countries shown: Jakarta, Dhaka, Tokyo, Manila, São Paulo, Bangkok,
Mexico City, Ho Chi Minh City, New York, Buenos Aires, Los Angeles, Kinshasa, Lagos, Osaka, Luanda, Lima, Bogota, Rio de
Janeiro, Dar es Salaam, Bandung.

**Where the next kilometre helps most** (people gained per kilometre filmed, cities over 5 M): Kinshasa 1,730, Chattogram 1,600,
Singapore 1,600, Dhaka 1,490, Yaoundé 1,400, Kabul 1,360, Bogota 1,330, Taipei 1,250, Nairobi 1,100. For comparison: Paris 540,
Los Angeles 300. For small towns the ranking cannot be trusted: it rests on
population models and thin street maps (at its top now: Buram in Sudan, half a million people on 119 km of street).
Most people without any picture: Jakarta 25.0 M, Dhaka 21.3 M, Manila 12.6 M, Mexico City 12.0 M, Ho Chi Minh City 11.0 M.

How it is counted: repeat drives count once (each 10 m of street is covered or not). A picture without a known field of view
counts as an ordinary photo, never as a panorama; that concerns 46.9 M Panoramax pictures.
Checks: 20 random squares computed a second time by separate code with other libraries: sums agree within 0.13 %. The
looser rule "any picture within 15 m, whichever street" would say 0.37 % instead of 0.33 %.
With 10, 20 or 25 m instead of 15 the walkable share changes by -0.9 %, +0.4 % and +0.8 % of itself (measured on 6 % of the
blocks, before Norway and Chania), so the number does not hang on this choice.
A city's share says nothing about one street: Bordeaux has 74 %, but Rue Sainte-Catherine is walkable only in its southern
450 m; the northern 700 m have ordinary photos.

## What the average home gets today (26 December 2026)
**85 % of all people live where an agent gets nothing for sure but a 10 m satellite picture and a map; 80 % if everything holds that is only
claimed.** Among the countries we show it is 74 % and 67 %. Method, written before the result: `atlas/today.md`. Map: `atlas/today.png`.
Per cent of the people; "+" is what a source only claims and is never counted as covered.

| | World | Africa | Asia | Europe | Latin America | US, Canada | Oceania |
|---|---|---|---|---|---|---|---|
| people, million | 8,192 | 1,530 | 4,816 | 741 | 675 | 383 | 47 |
| (a) from above, 30 cm or better | 7.2 +1.9 | 0.5 +5.7 | 1.0 +0.6 | 37.0 +0.7 | 0.7 +2.0 | 64.0 +1.0 | 12.4 +30.2 |
| (a) from above, 1 m or better | 13.2 +3.7 | 3.9 +8.7 | 5.4 +2.2 | 44.5 +0.7 | 9.5 +7.8 | 90.9 +0.1 | 46.9 +2.8 |
| single pictures at 1 m, part of the claims above | +4.7 | +10.2 | +2.5 | +1.3 | +10.0 | +8.5 | +3.8 |
| of them for commercial use | +0.7 | +0.8 | +0.4 | +0.6 | +2.1 | +1.2 | +0.2 |
| (a) only 10 m from above | 83.1 +3.7 | 87.4 +8.7 | 92.4 +2.2 | 54.8 +0.7 | 82.7 +7.8 | 9.0 +0.1 | 50.3 +2.8 |
| (b) building outlines | +100 | +100 | +100 | +100 | +100 | +100 | +100 |
| (b) measured heights | 1.3 +7.0 | 0 | 0 +2.5 | 14.2 +8.9 | 0 +0.1 | 0 +99.8 | 0 +11.0 |
| (c) a city's own textured 3D model | 0.04 +1.6 | 0 | 0 +2.6 | 0.5 +0.7 | 0 | 0 | 0 +1.5 |
| (d) a street picture within 100 m | 3.9 | 2.2 | 1.6 | 15.4 | 8.0 | 9.0 | 9.0 |
| (d) of them 360 degrees | 0.6 | 0.1 | 0.2 | 4.6 | 0.4 | 0.7 | 0.5 |
| **(e) nothing but 10 m** | 80.2 +4.5 | 86.2 +8.1 | 91.4 +2.0 | 41.7 +8.7 | 77.0 +7.0 | 0.1 +8.4 | 46.2 +3.2 |

In the two "only 10 m" rows the "+" are people who have something only if a claim holds; the 85 % counts them as having nothing.
Single pictures often lie where a wider picture is, so their row is larger than what they add.

What each number rests on:
- *Counted picture by picture:* street pictures (3.9 %), and the 3.1 of the 13.2 % at 1 m that only Satellogic's tiles reach.
- *Measured on areas:* the other 10.1 of the 13.2 %, the 7.2 % at 30 cm, heights 1.3 %, textured models 0.04 %. The home lies in a country,
  a state or a drawn outline that the publisher says it covers. Whether a picture comes back there was not asked.
- *Only claimed* (every "+"): a bounding box, a source whose own note speaks of holes, or a survey whose places we have no list of. Nearly
  all textured models (1.6 %) and most heights (7.0 %) are of this kind, and all building outlines.
- *Claimed by single pictures:* 55,381 outlines of OpenAerialMap, Maxar, Vantor and Planet, as their makers drew them. They add 3.6 % at 1 m.
  Most are releases after a disaster without commercial use; for commercial use they add 0.5 %. A cloud, smoke or an old date is not seen here.

What it does not mean:
- Nothing was asked for at any place; `overhead/reach.py` is the test of that.
- The index holds no street pictures of the eleven countries left out, so (d) is a little too low for Asia, Europe and the world.
- (b) *outlines* are a claim everywhere: Overture is worldwide, but how complete it is was never counted by people.
- (b) in the United States, Canada, England, New Zealand and Japan heights are measured for many places, but which ones is on no list
  here. Such a list would turn up to 7 % of the world from claimed to covered.
- One picture within 100 m is far less than a walkable street: 3.9 % here, 0.33 % there.

**Shopping list for overhead:** the twenty cities with most people in (e), in millions, among countries shown.
- *No claim that changes much:* Jakarta 37.3, Manila 22.3, São Paulo 15.8, Ho Chi Minh City 14.1, Istanbul 11.0, Kuala Lumpur 7.9, Buenos Aires
  7.8, Bogota 7.8, Bandung 7.8, Khartoum 7.1, Surabaya 6.7, Bangkok 6.4, Johannesburg 6.3.
- *Single pictures claim part or all:* Dhaka 31.2 (17.6 left if they hold), Mexico City 6.3 (2.1 left), and all of Lagos 11.2, Dar es Salaam 7.8,
  Luanda 7.1, Addis Ababa 6.3. For commercial use: a quarter of Dhaka and Dar es Salaam, nothing in the other four.
- *Measured heights claim all:* London 8.5.

Bangkok (64 %), Mexico City (63 %), Luanda (38 %) and Buenos Aires (34 %, partly its own pictures of 2017) already have 1 m for sure for part of
their people. What Overhead has looked for: `overhead.md`, "Large cities without a sharp picture". In Europe the most people in (e) live in
Britain (61 M), Poland (34 M), Romania (17 M) and Germany (14 M: the catalogue has no entry for Schleswig-Holstein, Hamburg, Bremen,
Saxony-Anhalt, and North Rhine-Westphalia outside the Ruhr and Cologne).

Catalogue as of 26 December 2026, 05:23 UTC: 267 sources, with Toronto at 8 cm and Buenos Aires 2017.

Checks: for 4,000 random people Overhead's own code names the same sources; (d) computed a second time by another way for 40 squares, 33.8 km
both times; the single pictures at 400,000 random people, 4.77 % against 4.74 % in the table.

**Headings put right.** 191,154 Panoramax pictures (0.15 %) carry a negative heading that lost its sign; the index had them 127 degrees off.
Found by Proof and Street. Corrected in the index, in new builds and on demand; along the road the cameras now look where their neighbours look.

## Countries left out
United Arab Emirates, mainland China, Russia, India, Saudi Arabia, Pakistan, Egypt, South Korea until a legal question is answered;
Ukraine out of care for the people there; North Korea and Iran because nobody has read their rules. One list, with sources: `src/agentmap/atlas/left_out.py`. The harvester keeps nothing from there and takes a newly
listed country out of every layer; maps show it hatched, not empty. Hong Kong stays in. **A country not listed has not been
read about; it is not cleared.** Along the borders up to about 1 km of the neighbour is lost too.
Not covered by the list, the founder decides: `atlas.open()` on demand reads Panoramax's own export for the place a user asks about, on their machine.

## Sources
| source | pictures | licence | state |
|---|---|---|---|
| Panoramax | 125,692,063 (126,727,789 before countries were left out, of them 56,784,754 in 360) | per picture: Licence Ouverte 2.0 or CC BY-SA 4.0 | complete |
| OpenStreetView-5M | 4,695,272 (5,104,806 before countries were left out), ordinary, no heading | CC BY-SA 4.0 | complete |
| Norway, Vegbilder | 28,398,550 in 360, 2021 to 2026 | NLOD 2.0 | complete. No sizes stated; an address is one call (`extra["look_up"]`), valid ten hours |
| Chania, Crete | 205,562 in 360 | CC BY 4.0 | complete; no sizes stated |
| Amsterdam | 8.1 million in 360 | CC BY 4.0 | read live by Street, **not in the coverage number**; its map server answered 403 to one test filter, nothing sent since. We ask the city for an export first |
| Mapillary | about 3 billion by its own account | CC BY-SA | reader of single tiles ready; no token, no planet run without a written yes |
| KartaView | about 450 million (300 to 600), of them about 2 % in 360; estimated from 65 random ids | CC BY-SA 4.0 | on demand only: no export, 100 questions an hour. Its terms forbid storing content in an "information retrieval system" without consent; whether an index is meant is open |

- An index that holds the CC BY-SA half of Panoramax has to be published under Licence Ouverte 2.0, CC BY 4.0 or ODbL if
  it is ever published (https://api.panoramax.xyz/llms.txt). Every row keeps its licence. Nothing is published now.
- 2,963,171 Panoramax rows are marked as a second upload of the same exposure (`copies=True` shows them).
- Some pictures of one small instance (hillview) have addresses that no pattern gives; for them `extra["look_up"]` names the call.

Where to look next: [twenty places](atlas/places.md).

**Before a first bulk reading:** look for an export or a bulk page in the documentation; then use only documented queries of a small
size. No trying out of filters on somebody's production server.

**Wikimedia Commons: nothing downloaded, waits for a person.** The dumps would do: positions (`geo_tags`, 0.8 GB) and names with page
numbers (`pages-articles-multistream-index`, 2.1 GB), monthly, no direction and no licence in them. But dumps.wikimedia.org enforces
its User-Agent policy for downloads, which asks for a way to contact the operator, and we send none. The mirror in Umeå closes `*.gz`
and `*.bz2` in its robots.txt to every robot and shuts out AI agents by name. No other mirror was tried. A contact that the founder
agrees to would open the original server.

## The harvester: ready, not running
A person has to approve running it unattended. Until then no source is asked again by itself, and the index stays as of 25 December 2026.

`python -m agentmap.atlas.harvest <atlas folder>`: one round over every source that permits it, one line as result, such as
"Since yesterday: +1,200 pictures, +120 km of street. In all: ...". `--forever` does a round a day, `--status` shows licence,
last question and state of each source. It stores positions and links, never a picture; obeys robots.txt (with wildcards, and also where AI agents are shut out by name); a refusal stops a
source until a person lifts it with `--allow`; what a source deletes disappears here; an interrupted reading goes on.
Once it runs, Panoramax would be asked daily, Norway weekly, Chania and OpenStreetView-5M monthly. Mapillary, KartaView and Kentucky wait.
Runs on our own machine only.

**Norway's "Request Rejected".** Asked: one lookup naming 60 picture ids in a single address. Refused by a firewall with status 400;
not repeated. Worked: about 750 questions a full reading, "how many, and which, between these two times", each for at most 100,000 pictures.
Published terms: the service states "Fees: NONE, AccessConstraints: NONE" and answers up to 1,000,000 rows by default
(its GetCapabilities); the catalogue says access "public", licence NLOD. No rate limit is published. We read it as normal use: one
request at a time, at most once a week a count, a full reading only when the counts changed. That answer now stops the source.

Data used for the number: GHS-POP and GHS-UCDB (European Commission, CC BY 4.0 / reuse with credit), geoBoundaries (CC BY
4.0), Natural Earth (public domain), Overture Maps (ODbL). Library: pyarrow (Apache 2.0).
