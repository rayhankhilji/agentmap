# Street capture: equipment, cost and distance

> **The law comes first.** Costs say nothing about what is allowed. Several countries require approval or registration before
> anyone collects street pictures for publication, private people included. In the United Arab Emirates, Federal Decree-Law
> 5 of 2019, article 14, punishes collecting geographic information by photography in order to publish it without prior
> approval, with prison, a fine or both ([Arabic text](https://fgic.gov.ae/media/About/FederalDecree_LawNo_5_Ar.pdf)).
> **India permits street-view surveys only to Indian entities**, as reported by a
> [legal news site](https://www.scconline.com/blog/post/2021/03/04/india-geospatial-data-guidelines-2021/), so it is not costed here.
> China, Pakistan, Saudi Arabia and Egypt also restrict it. This is not legal advice: ask a local lawyer or authority first.

25 December 2026. US dollars. Marks: TESTED (we made the call or the computation), STATED (owner's page read), REPORTED
(third party; "search" = seen only in a search summary, page not opened), GUESS (our estimate).
Exchange rates: https://open.er-api.com/v6/latest/USD, 25 Dec 2026 (KES 129.96, BRL 5.648, EUR 0.934).

## Short answer

- **Real awards are far higher, and this estimate is under review.** Two Brazilian cities awarded surveys at about **$40 and $159
  per km** in 2025 and 2026 ([what those prices hold](#whole-price-and-two-real-awards)).
- **Do not plan with $3-7 per street km.** That is only the running cost, in Kenya or Brazil, of a camera at $415-600 on a
  motorbike or car, once a team is at work ($8-16 in France; walking $4-13, and $21-37 in France). It leaves out setting up in a
  city, tax and a contractor's margin, and its field hours are probably too low.
- **A whole price, still untested:** in Brazil, for a city of 3,000 km about **$17-37 per km with an own team and $26-60 from a contractor**; for
  1,300 km $31-77 and $47-123.
- These are modelled figures, not quotes. Half of the inputs are guesses and are named below. Software staff are not included.

## 1. Cameras

Pixels per degree = picture width / 360. It is the ceiling; the lens and compression give less, and we measured no camera.

| camera | price now | full 360 picture | px/degree | battery, position |
|---|---|---|---|---|
| Insta360 X5 | $549.99 launch, REPORTED [1] | 11904x5952 photo, STATED [2]; 8K video 7680 wide | 33.1 photo, 21.3 video | up to 208 min in the maker's test, STATED [2]; that is a 5.7K mode, REPORTED |
| Insta360 X4 | $415 on sale, special edition, STATED [3] | 72 MP, REPORTED | about 33 | 135 min at 5.7K, REPORTED |
| DJI Osmo 360 | $466.99, STATED [4] | 120 MP photo, REPORTED | 43 if truly 2:1; not verified | not verified |
| GoPro Max 2 | $499.99 launch, REPORTED (search) [5] | 29 MP photo; 8K video | about 21 | about 1 h at 8K; built-in GPS, REPORTED |
| Ricoh Theta X | $599.95, STATED [6] | 11008x5504, STATED [6] | 30.6 | not verified |
| Bee dashcam | $19/month, 24 months, US and Puerto Rico only, STATED [7] | forward view only | not verified | powered by the car |
| Grab KartaCam | not sold; 12 MP, over 150 degrees each; four make a 360, STATED [8] | | | built-in 4G, STATED |
| Mosaic Viking | quote only | six 31 MP global-shutter sensors, "22K", STATED [9] | about 61 | car power |
| Trimble MX60 | quote only | up to 72 MP + laser scanner, STATED [10] | about 33 | car power, survey-grade position |
| NavVis VLX 3 (backpack-style) | quote only | four 20 MP + two laser scanners, STATED [11] | not verified | four hot-swap 95 Wh batteries |
| Phone | already owned | about 4000 px over about 65 degrees (GUESS) | about 60, one direction only | phone GPS |

No price was found for Mosaic, Labpano, Ladybug, Trimble or NavVis; sellers ask for a quote. Grab states its four-camera
set gives shop data "comparable to that of professional cameras, which cost about 20x more" [8].

**Where to put it.** On foot: every alley, eye height, slowest. Motorbike or bicycle: narrow lanes, near eye height, the rider
fills the lower view. Car roof: fast and steady, but looks over fences and misses alleys. Windscreen phone or dashcam: one
direction, glass reflections; useful for signs, not for looking around.

**Motion blur** (speed x exposure / distance, at 33 px/degree; computed):

| | 1/125 s | 1/500 s | 1/2000 s |
|---|---|---|---|
| walking 4.5 km/h, wall at 3 m | 6 px | 1.6 px | 0.4 px |
| 20 km/h, wall at 5 m | 17 px | 4 px | 1.1 px |
| 40 km/h, wall at 5 m | 34 px | 8 px | 2 px |

Extra pixels are wasted unless the shutter is fast: lock it at 1/1000-1/2000 s from a vehicle and film in good daylight.

**Spacing.** One picture every 3 m needs 0.4 per second on foot, 1.9 at 20 km/h, 3.7 at 40 km/h. Check that the photo timer
can do this; otherwise keep frames from 8K video and accept 21 px/degree.

**Data.** About 333 pictures per km at 3 m. Real open 8192x4096 panoramas weigh 2.9-6.0 MB (TESTED, Norway and Chania). At 4-10 MB
that is 1.3-2.4 GB per km. OpenStreetMap France stores 2.2 TB per million originals (all types) plus 1 TB of reduced copies, REPORTED [12].

**Position.** Consumer GPS drifts by several metres between tall buildings (GUESS). Correct it by matching pictures to each other and to map data.

## 2. Cost per street km

P10 / P50 / P90 of 40,000 random draws. "Street km" is one km of street finished, not one km travelled.

| | walking | motorbike | car | ride-along |
|---|---|---|---|---|
| Kenya | 4.5 / 5.9 / 7.7 | 2.8 / 3.7 / 4.9 | 3.5 / 4.5 / 5.9 | 3.9 / 5.4 / 7.6 |
| Brazil | 7.5 / 9.7 / 12.8 | 3.7 / 4.8 / 6.2 | 4.4 / 5.6 / 7.2 | 4.1 / 5.6 / 7.9 |
| France | 21 / 28 / 37 | 8.0 / 10.3 / 13.4 | 9.4 / 12.1 / 15.8 | 5.5 / 7.2 / 9.6 |

Bicycles and e-scooters were not modelled separately; expect a figure between walking and motorbike.
The ranges treat errors as independent, so the true uncertainty is wider.

**Ride-along is not cheapest.** The driver's time is nearly free, but each camera finds few new streets. Hivemapper reports 22.6
million unique km from 166,874 all-time contributors: **135 km each**. It reports 790 million km driven for them, **35 driven km per
unique km** (REPORTED [13]). Spreading a camera over so few km is the main cost.

| input | low / likely / high | source |
|---|---|---|
| Kenya motorbike-taxi income per day | KES 1,100 / 1,100 / 2,250, over 8-10 h | REPORTED [15]; high from The Standard (search). Hours GUESS |
| Brazil per hour | BRL 14.40 / 16.20 / 27 | national statistics, REPORTED [16]; low and high from search, high is weak |
| France per hour | EUR 12.51 / 14 / 18 | legal minimum 12.51, STATED [17]; rest GUESS |
| employer costs on top | x1.0 to x1.8 by country | GUESS |
| petrol per litre | Kenya 1.71, Brazil 1.14, France 2.00 | REPORTED [18], 21 Dec 2026 |
| speed while filming, km/h | walk 3.5/4.3/5; motorbike 14/20/26; car 13/20/28 | GUESS |
| paid hours per filming hour | 1.4 / 2.0 / 3.2 | GUESS, set against the checks below |
| **driven km per street km** | walk 1.15/1.35/1.8; motorbike 1.3/1.6/2.3; car 1.4/1.8/2.6 | GUESS |
| repeats for parked cars, wide roads, bad light | 1.0 / 1.15 / 1.5 | GUESS |
| camera set | 600 / 900 / 1,400 with mount, batteries, cards | cameras above; rest GUESS |
| storage per TB per month | 6.80 / 15 / 23 | Hetzner EUR 0.0087 per TB-hour, STATED [19]; Cloudflare R2 $0.015 per GB, STATED [20]; S3 from memory, not verified |
| egress per TB | 1.07 / 10 / 90 | Hetzner EUR 1 [19]; Backblaze $10 [21]; AWS from memory, not verified |
| graphics processor per hour | 0.27 / 0.50 / 0.89 | Runpod, STATED [22] |
| processor seconds per panorama | 1.5 / 5 / 20 | GUESS |
| checking, minutes per km | 0.5 / 1.5 / 4 | GUESS |
| management, training, permits, insurance | 15 / 30 / 50 % of field cost | GUESS |

**Cheaper storage exists.** OpenStreetMap France holds about 100 TB on second-hand hardware bought for about EUR 3,500, with
donated hosting and disks at about EUR 10 per TB (REPORTED [12]). IGN's own cost for Panoramax was not found.

**Checks against real programmes**

| programme | what it shows |
|---|---|
| Val Parisis, France, bike or car, own staff [23], STATED | EUR 800 camera, 18% of one post, 500-600 km a year. At 1,607 h that is **0.48-0.58 h per km**, about $9 of minimum-wage labour. The model's car takes 0.18-0.36 h, so **French costs may be low** |
| Pemba, Zanzibar [24], STATED | two people, "over 500 kilometers" in "just 6 days": 0.19 person-hours per km if days were 8 h |
| Bloomington, USA, 2017-18 [25], STATED | $124,229 for 234 miles: **$330 per km**, but with laser scan and full road-condition survey |
| US road agencies, REPORTED (search) | about $34 per km in Louisiana, $80-85 per mile in Rhode Island and Washington DC, older figures |

No French public tender we opened shows a price per km for 360 street pictures.

### Whole price, and two real awards

Corrected 25 December 2026. The table at the top of this section leaves out three things. Brazil, by car, P10 / P50 / P90:

| street km in the city | own team | contractor |
|---|---|---|
| 463 | 74 / 126 / 203 | 115 / 198 / 323 |
| 1,300 | 31 / 49 / 77 | 47 / 77 / 123 |
| 3,000 | 17 / 25 / 37 | 26 / 40 / 60 |
| 10,000 | 9 / 12 / 16 | 14 / 20 / 26 |

Added: set-up per city $15,000 / 40,000 / 120,000; field time x1.0 / 1.6 / 2.4, because Val Parisis needs about twice the model's
hours; for a contractor x1.25 / 1.5 / 2.0 for overhead, profit and tax. **All three are GUESS**, and set-up decides the result in
small cities. Two awards are a check, not a proof.

| award, read in the tender papers | per km | what the price holds |
|---|---|---|
| [Criciúma](https://pncp.gov.br/pncp-api/v1/orgaos/82916818000113/compras/2025/68/arquivos/3), about 1,300 km, BRL 294,669, August 2025 | BRL 227, about $40 | 360° pictures of all streets, a photo of each building and a grading of its condition (about 120,000 property units), viewing software, taxes and mobilisation. No laser scan asked. The next bid was BRL 294,900, the third 416,000, the ceiling 575,000 |
| [Bento Gonçalves](https://pncp.gov.br/pncp-api/v1/orgaos/87849923000109/compras/2026/335/arquivos/22), 463 km, BRL 416,700, December 2026 | BRL 900, about $159 | 8000x4000 pictures at most 5 m apart, 1 m accuracy with a wheel sensor and base station, plus automatic detection of potholes, signs and poles. Software, laser scan from the air and property updates are priced apart |

A ceiling price, not an award: [Santo Amaro da Imperatriz](https://www.santoamaro.sc.gov.br/midias/imagens/1659713727.pdf), 2022, 360 km at BRL 583.34, about
$103 per km, for street pictures as a separate item.

Neither set of papers we read asks for faces or plates to be blurred. Both are awards; delivery is not confirmed.

## 3. How many km

Computed from OpenStreetMap extracts (openstreetmap.fr, bbbike.org; December 2026; (c) OpenStreetMap contributors, ODbL). TESTED.
Counted: all public classes from trunk to residential, unclassified, living street, pedestrian and alley. Not counted: motorway,
slip roads, parking aisles, other service roads, footpaths, tracks. One-way main roads count half, since OSM draws both carriageways.

| area | street km | note |
|---|---|---|
| Nairobi County (696 km2) | 4,783 | |
| Delhi extract | 23,233 | extracts are boxes and can cut the edge of a city |
| Istanbul extract | 13,513 | |
| Rio de Janeiro extract | 17,409 | |
| Johannesburg-Pretoria extract | 22,509 | |
| Chicago extract | 19,192 | |

**All urban areas in the world, GUESS.** Boeing [27] finds 178.6 m of street per intersection and 37 million nodes: 6.6 million km.
His mean of 2.13 m per person times about 3.5 billion people gives 7.5 million km. So roughly **7 million km**.
The authors' own totals are in Harvard Dataverse, which was closed for maintenance; check there.

## 4. Quality to ask for

| | for walking through | for 3D as well |
|---|---|---|
| spacing | 3 m, at most 5 (GUESS from practice: Chania about 3 m, Norway 5-10 m, TESTED) | 1-3 m; keep the original video |
| pictures of each object | 1 good one | at least 3, "the more images the better" [28] |
| resolution | at least 8192x4096 | 11000 wide or more, sharp |
| viewpoint | 1.6-2.2 m high | the same, plus the other side of the street |
| movement | any | move sideways past the object; turning on the spot adds no depth [28] |
| light | daylight | similar light across the run; avoid shooting into the sun [28] |

A 360 camera sees both sides at once. On streets wider than about 15 m, or lined with parked cars, film each side (GUESS).
Cross every junction in both directions, so that runs join. Record camera model, height, time zone and original GPS track.
Never deliver only a stabilised or cropped video.

## 5. Incentives: what happened

- **Mapillary**: sold paid driving through a marketplace from 2019, and ended paid services after Meta bought it in 2020
  (REPORTED, search). Its drivers covered 7,500 km in 30 days for Kaart (STATED [29]). No rate per km was published. Its 2025 US
  challenge pays up to $300 in gift cards to people with over 300 unique miles (STATED [30]): **at most about $0.62 per km**.
- **Hivemapper**: early 2024 rewards were 14.3 million tokens in 30 days to about 5,020 people, about $285 each at $0.10 (REPORTED [31]).
  The token fell 83.5% in the year to 20 Nov 2026. Bee Maps left the token and pays dollars from August 2026, publishes no rate per
  km, and sets weekly distance goals plus bonuses for named places; those bonuses were paid late (REPORTED [13]). Coverage was
  won, but most driving repeated known roads.
- **Google camera loans**: volunteers were unpaid; one spent about $5,000 of his own on Zimbabwe (REPORTED [32]). No open loan
  application was found in 2026, and no Google notice of closure either (REPORTED [33]).
- **Grab**: pays drivers and equips them; tens of thousands take part. It "wouldn't disclose the amount", but place and
  uniqueness set the fee (REPORTED [34]).
- **Zanzibar**: twelve student volunteers and visiting photographers filmed 1,700 km; a former student went on to Pemba (STATED [24]).
  The case study names no World Bank role. In Dar es Salaam a World Bank-backed project had 200 km and 50,000 pictures at its first report (STATED [35]).
- **Panoramax**: towns film their own streets with one small camera and part of one post (Val Parisis, STATED [23]).

Lesson: pay for new, accepted streets, in ordinary money, on time. Pay per km driven buys the same main roads many times.

## 6. Safety of contributors

- A Google driver was held by villagers in Thailand in 2013 (REPORTED [36]); another was attacked in Hungary in 2022 (REPORTED [37]).
- In Kisumu, Kenya, a hospital study of motorcycle injuries reports "lack of helmet use by more than 80% of motorcycle riders and passengers" (REPORTED [38]). No crash rate per km was found.

Minimum rules: written permission or legal advice per city; an identity card and a letter in the local language; a number that is
answered; no filming of military, police, border, prison or port sites; pairs in unknown areas; nobody touches the camera while
moving; helmet and insurance paid by the programme; no pay for speed; no night work; stop in extreme heat; the right to refuse a
street without losing pay; faces and plates blurred before publication; start and end points near homes removed.

## Not verified

Prices of professional rigs; real sharpness of any camera; Osmo 360 picture size; dashcam resolution; AWS list prices;
Panoramax costs at IGN; pay per km at Grab, Mapillary and Bee Maps; Kaart's rates; any public price per km for 360 filming in the five countries.

## Sources

1 https://www.techradar.com/cameras/360-cameras/insta360-x5-vs-insta360-x4-which-8k-360-degree-action-camera-is-best-for-you (search) ·
2 https://www.insta360.com/product/insta360-x5 · 3 https://store.insta360.com/product/x4 · 4 https://store.dji.com/product/osmo-360 ·
5 https://hypebeast.com/2025/9/gopro-announces-new-product-trio-max2-360-camera-hero-black-14-release-info (search) ·
6 https://us.ricoh-imaging.com/product/theta-x/ · 7 https://beemaps.com/bee · 8 https://engineering.grab.com/kartacam-powers-grabmaps ·
9 https://www.mosaic51.com/product/mosaic-viking/ · 10 https://geospatial.trimble.com/en/products/hardware/trimble-mx60 ·
11 https://www.navvis.com/vlx-3 · 12 https://wiki.wikimedia.it/wiki/OpenStreetMap/Panoramax/Requisiti_e_aspetti_finanziari ·
13 https://coinpaprika.com/education/hivemapper-bee-maps · 14 https://calcguru.in/minimum-wages-delhi/ ·
15 https://citizen.digital/article/boda-boda-riders-with-asset-financed-bikes-earn-more-than-those-using-rented-motorcycles-survey-n361268 ·
16 https://www.moneytimes.com.br/ibge-trabalhadores-motoristas-aplicativo-rsgp/ · 17 https://www.service-public.gouv.fr/particuliers/vosdroits/F2300 ·
18 https://www.globalpetrolprices.com/gasoline_prices/ · 19 https://www.hetzner.com/storage/object-storage/ ·
20 https://www.cloudflare.com/developer-platform/products/r2/ · 21 https://www.backblaze.com/cloud-storage/pricing · 22 https://www.runpod.io/pricing ·
23 https://www.banquedesterritoires.fr/experience/avec-ses-vues-3d-val-parisis-agglo-ajuste-sa-carte-au-territoire-95 ·
24 https://www.google.com/streetview/case-studies/empowering-local-communities-zanzibar-with-street-view · 25 https://bloomington.in.gov/node/4340 ·
26 https://en.wikipedia.org/wiki/List_of_largest_cities · 27 https://arxiv.org/pdf/2009.09106 · 28 https://colmap.github.io/tutorial.html ·
29 https://www.casestudies.com/company/mapillary/case-study/rapid-imagery-collection-through-the-mapillary-marketplace ·
30 https://blog.mapillary.com/update/2025/09/02/completethemap-us-2025 · 31 https://paragraph.xyz/@pyor/hivemapper-saga-a-closer-look-to-google-maps-killer ·
32 https://slashdot.org/story/19/09/23/0211249/google-loans-cameras-to-volunteers-to-fill-gaps-in-street-view ·
33 https://www.positioniseverything.net/how-to-become-a-google-street-view-trekker-in-2026/ · 34 https://www.theregister.com/2022/06/09/grab_maps_as_a_service/ ·
35 https://blog.mapillary.com/update/2015/12/17/worldbank.html · 36 https://gizmodo.com/a-gang-of-thai-villagers-tried-to-arrest-a-google-stree-1149746482 ·
37 https://dailynewshungary.com/the-google-street-view-car-ended-up-in-the-police-station-in-hungary/ · 38 https://pmc.ncbi.nlm.nih.gov/articles/PMC9972383/
