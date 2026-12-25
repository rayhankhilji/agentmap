# Where more pictures come from

Checked 24 and 25 December 2026. "Tested" = we made the call; "stated" = the owner says so; "estimate" = ours.
Sources first described by Street are in [street-sources.md](../board/street-sources.md) and are not repeated in full.
Machine-readable records with licence quotes: [catalogue.json](catalogue.json). Filming costs: [capture.md](capture.md).

## Usable now, largest first
| source | area | size | pictures | licence |
|---|---|---|---|---|
| Panoramax | 151 countries and territories, 70% France | 126.9 M, of which 56.8 M in 360 (tested) | varies | per picture: Licence Ouverte (Etalab) 2.0 or CC BY-SA 4.0 with a rule on derived data, see below |
| Vegbilder | Norway, state and county roads | 21.6 M in 360, 2021-2025, more in flat (tested) | up to 8192x4096 | NLOD |
| OpenStreetView-5M | world, sparse | 5.1 M | about 910x512 | CC BY-SA 4.0 |
| L2D driving set | Germany, 735 h, much of it repeated | 26.5 M frames per camera, six cameras (tested) | 1920x1080, position and heading | Apache-2.0 (stated); blur not stated |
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
| Hong Kong Streetscape 360 | 3,370,477 positions (tested) | free key; terms allow copying and distributing, also commercially, but do not mention derived works, and carry an uncapped indemnity |
| Vienna, whole city, 2020 | every 3 m (stated) | order by area with e-mail confirmation; CC BY 4.0 |
| Geograph, Britain and Ireland | 8.4 M photos | free key; CC BY-SA 2.0; mostly 640 px single views |

## Panoramax by country
From the public export of 20 December 2026, millions of pictures (tested). 46.9 M pictures record no field of view;
almost none of them has the 2:1 shape of a panorama, so they count as flat.

**Two licences, two sets of duties.** 61.4 M pictures (48%), nearly all from the French mapping agency, carry Licence Ouverte 2.0:
attribution only. 65.2 M (51%) carry CC BY-SA 4.0, and the federation adds: "CC-BY-SA derivatives (including derived databases,
datasets and AI models) must be published back under LO 2.0, CC-BY 4.0 or ODbL 1.0"
(https://api.panoramax.xyz/llms.txt). It asks bulk users to take the export and not to crawl the API.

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
- GLIC-SLI (Zenodo 17828522) is labelled CC0, but six of six pictures opened carry a Google tag and the name
  "Street View Download 360" in their metadata.
- "Street View Dataset for Mapping Road Surface Types in Africa" (Figshare 27719577) is labelled CC BY 4.0; the
  pictures are Mapillary's, whose licence is CC BY-SA.
- "Urban visual perception varies by weather conditions" (Zenodo 17655373, ten cities) is labelled CC BY 4.0; its own
  description says the pictures are Google Street View.

## Western and Northern Europe outside Panoramax
One pass found no new archive that is both large and clearly licensed. Three with open questions:
- **Catalonia**, [3DCarrers](https://www.icgc.cat/en/Geoinformation-and-Maps/Data-and-products/Digital-twins/Urban-Digital-Twin-Catalonia):
  360° pictures of urban streets that "any user can freely consult". The product page says CC BY 4.0; the viewer was
  read as saying CC BY-NC-ND 4.0. No download is offered.
- **Vigo**: the city has 360° pictures of its streets from 2019; we found no licence for them.
- **Sweden**, [PMSv4](https://pmsv4.trafikverket.se/): road photos since 2010. Its CC0 sentence covers "data", excludes map images and
  does not mention photos.

## Road agencies in the United States
Of 52 agencies (50 states, Washington DC, Puerto Rico), 29 have a roadway picture archive by a first pass; for many
smaller states this rests on search extracts. None offers a bulk file that we found, and only Kentucky states an open licence
on its own site. "Can be viewed" does not mean "may be reused".

| state | what exists | terms found for the pictures |
|---|---|---|
| Kentucky | 97.2 M frames | CC0 "for this data"; pictures not confirmed |
| New York | since 1975, every 26.4 or 52.8 feet, about every two years since 2003; [on request](https://dot.ny.gov/divisions/engineering/technical-services/data/photolog) | none stated |
| Oregon | every 26 feet, both directions; [no new pictures from 2026](https://www.oregon.gov/odot/Data/Pages/Road-Assets-Mileage.aspx); the viewer's robots.txt excludes all robots | none found |
| Washington | two-year cycle, [viewer](https://wsdot.wa.gov/about/transportation-data/roadway-data/state-route-imagery-collection) with some 360° pictures | "Unauthorized attempts to alter or modify these views are prohibited" |
| Vermont | 5 M pictures, [on Mapillary](https://blog.mapillary.com/update/2018/03/28/vermont-opens-up-5-years-of-road-imagery.html) (stated by Mapillary) | CC BY-SA for those copies |

## Road agencies outside the United States
A first pass found none that offers its road survey pictures in bulk under an open licence, apart from Norway. Pictures
are reported to exist in Flanders, Brazil, Finland, India, France, England, British Columbia, New South Wales, Poland
and Sweden; we found no licence for them. Usually one search per country, and no picture was opened.

## City-wide 360° surveys
Many cities order a drive of all their streets for asset registers, trees or property tax. A first pass found about 60
surveys and firms. **We found no big city that offers its survey as an open download, and no big city's papers we read settle that
it may license the pictures to others.** Some small Brazilian towns do write it in: a
[2026 tender of São Lourenço](https://saolourenco.mg.gov.br/arquivos/licitacao/08102026163633Edital126.pdf) makes all data, pictures included, the town's
"exclusive property" and has the contractor assign the copyright. Detroit films its own streets and shares them
[through Mapillary](https://detroitdata.org/dataset/detroit-street-view-panoramic-imagery). Lengths are as stated in the source; a tender's length is what was ordered, not proof of delivery. No picture was opened.

| place | what is stated | rights to the pictures |
|---|---|---|
| Munich | about 3,500 km (2019/20) and 3,900 km (2023/24) of streets and paths, held by the city ([tender 833883-2026](https://ted.europa.eu/en/notice/-/detail/833883-2026)); faces and plates blurred, offered to the city archive ([privacy notice](https://lhm.muenchen.swm.de/dam/jcr:5a9fd030-86f7-47bb-b70f-db2fa1502129/2023-12-15_Datenschutzhinweis-InformationStrassenbefahrung_GSM.pdf)) | copyright owner not stated |
| Los Angeles County | about 10,000 miles, [contract adopted October 2025](https://file.lacounty.gov/SDSInter/bos/supdocs/207799.pdf); one part says unincorporated areas, another the whole county | clauses conflict: the county owns its "copy of all raw images", yet "raw images" are also listed as licensed data |
| Mumbai | 4,800 km by car and 480 km on foot, [tender 2023](https://www.mcgm.gov.in/irj/go/km/docs/documents/Tenders/ETH/ETH_8000054009_231023.pdf) | "All the data created within the scope of this contract shall be owned by BMC", the city; signed contract not seen |
| Istanbul | 6,000 km of measurable panoramas being published, [report for 2018](https://uploads.ibb.istanbul/uploads/faaliyet_raporu_2018_a52e9343d1.pdf) | none found |
| Manaus | "more than 4,100 km" of streets, "all in 360° pictures", filmed by 2021 ([city](https://www.manaus.am.gov.br/noticia/levantamento/prefeitura-retoma-projeto-de-mapeamento-da-cidade/)) | none found |
| Piracicaba | 2,100 km, finished 2025 ([city](https://piracicaba.sp.gov.br/noticias/prefeitura-avanca-em-projeto-de-georreferenciamento-e-modernizacao-administrativa/)) | none found |
| London | [Gaist](https://www.gaist.co.uk/news/smll-smart-mobility-living-labs), a firm: 360° pictures along 14,000 km, "every road" | none found |
| Abuja, Zomba, Abidjan, Accra | 100 to 1,000 km each, by [PLACE](https://thisisplace.org/legal/) with governments; read by one helper only | PLACE says rights pass to the government; its current user licences are research and non-commercial |

India and Turkey have their own rules for street surveys or geographic data. Most tender portals were not searched, Brazil's national one included.

## Not searched, or barely
In Europe, many national portals refused or did not answer, and most city portals were not read one by one. Asia had one pass: Hong Kong is the only large
archive found; small Korean sets exist (Jeju, 4,748 panoramas at 107 visitor sites). Africa and the Gulf had one pass, which
found no new open archive for the Gulf. Light or failed searches: Canada,
Australia, New Zealand, Brazil, Poland, Czechia, Hungary, most of the Balkans, the Caucasus, Central Asia. No entry here
means "not found yet", never "does not exist".
