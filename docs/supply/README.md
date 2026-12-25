# Where more pictures come from

Checked 24 and 25 December 2026. "Tested" = we made the call; "stated" = the owner says so; "estimate" = ours.
Sources first described by Street are in [street-sources.md](../board/street-sources.md) and are not repeated in full.
Machine-readable records with licence quotes: [catalogue.json](catalogue.json). Filming costs: [capture.md](capture.md).

## Usable now, largest first
| source | area | size | pictures | licence |
|---|---|---|---|---|
| Panoramax | 152 countries and territories, mostly France | 126.7 M, of which 56.8 M marked 360 (tested) | varies | per picture: Etalab 2.0, CC BY-SA 4.0 |
| Vegbilder | Norway, state and county roads | 21.6 M in 360, 2021-2025, more in flat (tested) | up to 8192x4096 | NLOD |
| OpenStreetView-5M | world, sparse | 5.1 M | about 910x512 | CC BY-SA 4.0 |
| KartaView | world | not established | varies | CC BY-SA 4.0 |
| Amsterdam | city | see `sources/amsterdam.py` | 360, 8000x4000 | CC BY 4.0 |
| Chania | Crete | 205,567 (tested) | 360, 8000x4000 and 8192x4096, full pose | CC BY 4.0 |
| Ruma | Serbia, one day in 2018 | 26,759 | 1024x576, mostly farmland | CC BY 4.0 |
| Vienna, test drives | two drives | about 470 panoramas | cube faces up to 7130 px, laser scan | CC BY 4.0 |
| Potsdam, one street | 3.2 km, 2015 | 637 panoramas | 8192x4096, laser scan | dl-de/zero 2.0 |

## Licence to confirm
**Kentucky photolog** (state-maintained roads): 97.2 M frames dated 2009 to 2026, most with front, left and right pictures, 2160
to 4096 px wide, about 8 m apart (tested). CC0 is stated for "this data"; whether it covers the pictures is not
confirmed, so no picture may be stored or passed on yet. The pictures are not blurred and number plates are readable. The
service behind the viewer is undocumented: a few small requests only, one at a time.

## Usable after a step by a person
| source | size | step |
|---|---|---|
| Mapillary | "More than 3,000,000,000" pictures (stated) | free token; terms ask that an app not "substantially replicate" Mapillary, and forbid extraction methods it has not approved |
| Hong Kong Streetscape 360 | 3,370,477 positions (tested) | free key; terms carry an indemnity clause |
| Vienna, whole city, 2020 | every 3 m (stated) | order by area with e-mail confirmation; CC BY 4.0 |
| Geograph, Britain and Ireland | 8.4 M photos | free key; CC BY-SA |

## Panoramax by country
From the public export of 20 December 2026, millions of pictures (tested). 46.9 M pictures record no field of view, so
the 360 column is a lower bound.

| country | pictures | marked 360 |
|---|---|---|
| FRA | 89.39 | 41.08 |
| USA | 9.25 | 6.73 |
| DEU | 6.83 | 1.85 |
| BEL | 2.71 | 1.68 |
| SRB | 2.61 | 1.05 |
| HRV | 1.38 | 0.18 |
| ITA | 1.29 | 0.23 |
| BRA | 1.12 | 0.44 |
| JPN | 1.09 | 0.03 |
| RUS | 1.00 | 0.00 |
| ESP | 0.90 | 0.06 |
| NLD | 0.85 | 0.50 |
| TWN | 0.82 | 0.22 |
| ARG | 0.71 | 0.53 |
| CZE | 0.52 | 0.31 |
| IRL | 0.47 | 0.31 |
| NOR | 0.45 | 0.11 |
| CHE | 0.39 | 0.06 |
| GBR | 0.38 | 0.08 |
| CAN | 0.35 | 0.11 |

## The yardstick
- Roads: 100.6 M km in OpenStreetMap in 2024, of which Mapillary covers 8.38 M km, or 8%; residential streets 2 to 5%
  (https://arxiv.org/html/2410.19874v2).
- Google Street View: "more than 10 million miles" in 2022, at most 16.1 M km; repeats may be included
  (https://www.google.com/streetview/anniversary/). It publishes no share of the world's roads or people.
- "98% of people" refers to Google Earth's satellite pictures, not to Street View.
- Bing Streetside: users report it missing from bing.com/maps since October 2025, not continuously; we found no
  announcement by Microsoft (https://community.openstreetmap.org/t/bing-streetside-discontinued/137189).

## Labels not to trust
- Texture2LoD3 (Munich) is labelled CC BY but contains Google Street View panoramas.
- RissWächter (Aachen): the portal says CC BY 4.0, the package itself says no licence is set.
- "MIT" copies of Google Street View on Hugging Face and Zenodo: the uploader cannot license them.

## Not searched, or barely
Western Europe, Africa, the Gulf, Asia and research datasets are in progress. Light or failed searches: Canada,
Australia, New Zealand, Brazil, Poland, Czechia, Hungary, most of the Balkans, the Caucasus, Central Asia. No entry here
means "not found yet", never "does not exist".
