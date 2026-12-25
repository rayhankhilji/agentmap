# Open street-level imagery beyond Panoramax, KartaView, Mapillary, Amsterdam

Checked by live calls on 24/25 December 2026 (UTC) from this machine. No login or key used. "Tested" = I made the call. "Stated" = the owner says so and I
did not test it.

| # | source | where | live location query | picture | licence |
|---|---|---|---|---|---|
| 1 | Vegbilder | Norway, state and county roads | yes, WFS bbox | 360 up to 8192x4096; planar ~4000 wide | NLOD |
| 2 | OpenStreetView-5M | world, sparse; **15,049 in the UAE** | no: CSV index, then ranged reads | ~910x512 perspective | CC BY-SA 4.0 |
| 3 | Chania municipality | Chania, Crete | yes, WFS bbox | 360, 8000x4000 | CC BY 4.0 |
| 4 | Kappazunder | Vienna: positions citywide; pictures by program for two test drives | positions yes, pictures no | cube faces 7130² (2020), 4016² (2023) + laser scan | CC BY 4.0 |
| 5 | Boreas | one repeated route, Toronto | no: files on S3 | 2448x2048 perspective + lidar | CC BY 4.0 |
| 6 | Fixed road cameras | Finland, Singapore | station list | 1280x720 / 1920x1080 | CC BY 4.0 / SG Open Data Licence |

## The four that Agent Map already reads

| source | size and access | licence | measured 24/25 December 2026 |
|---|---|---|---|
| Panoramax | about 127 M pictures; `api.panoramax.xyz`, STAC search, z15 vector tiles, weekly GeoParquet export | per picture: etalab-2.0, CC BY-SA 4.0 | Paris 48.860,2.341: 7,222 within 300 m. Sharjah 25.3575,55.3880: none within 2 km |
| KartaView | `api.kartaview.org/2.0/photo/`, no key, about 100 requests an hour | CC BY-SA 4.0 | within 340 m: Sharjah 33, Paris 488, Berlin 52.52,13.40 at least 2,077 of 298 drives |
| Mapillary | free token needed; z14 vector tiles and `graph.mapillary.com` | CC BY-SA 4.0 | not run: no token |
| Amsterdam | `api.data.amsterdam.nl/panorama`, no key, 20 s and more per area | see `sources/amsterdam.py` | read live |

**Trap in KartaView:** its area query names one photo of each drive, not every photo. The drive itself
(`?sequenceId=<id>&itemsPerPage=150&page=n`, in order of `sequenceIndex`) has the rest: 1 against 48 within 500 m in Sharjah.

---

## 1. Norway: Vegbilder (Statens vegvesen)

**Endpoint** `https://ogckart-sn1.atlas.vegvesen.no/vegbilder_1_0/ows` (GeoServer WFS 2.0.0, also WMS; no key).
Layers `vegbilder_1_0:Vegbilder_<year>` (planar: 2014, 2016-2026) and `vegbilder_1_0:Vegbilder_360_<year>` (2021-2026).

**Tested query** (bbox is lat,lon,lat,lon; 7,620 matches in this Oslo box for 360_2023, 14,730 for planar 2025)
```
https://ogckart-sn1.atlas.vegvesen.no/vegbilder_1_0/ows?service=WFS&version=2.0.0&request=GetFeature&outputFormat=application/json&typeNames=vegbilder_1_0:Vegbilder_360_2025&count=2&srsName=urn:ogc:def:crs:EPSG::4326&bbox=59.90,10.70,59.95,10.80,urn:ogc:def:crs:EPSG::4326
```
`count`, `startIndex` and `resultType=hits` work. My `DWITHIN` attempts returned 0, so use bbox. `sortBy` on a whole layer timed out (504).

```json
{"id":"Vegbilder_360_2025.2025-06-01T04.48.00_EV00006_S16D10_m00679_360_3",
 "geometry":{"type":"Point","coordinates":[10.7997959,59.900183]},
 "properties":{"BILDETYPE":"360","AAR":2025,"TIDSPUNKT":"2025-06-01T04:48:00+02:00","VEGKATEGORI":"E","VEGNUMMER":6,
  "METER":678.595,"FELTKODE":"3","RETNING":284.11118,"URL":"https://s3-oslo.osys.vegvesen.no/...jpg?X-Amz-Expires=36000...",
  "URLPREVIEW":"https://.../preview/...jpg?...","DETEKTERTEOBJEKTER":"{}"}}
```
**Full resolution**: GET `properties.URL`. It is signed and expires after 10 hours: store the feature `id`, never the URL.

| layer | downloaded size |
|---|---|
| 360_2025, 360_2024 | 8192x4096 (3.7 / 2.9 MB) |
| 360_2022 | 8000x4000 |
| planar 2025 | 4045x1800 |
| planar 2020 | 3666x2023 |

**All three 2026 pictures I tried (two 360, one planar) gave 404** although the index lists them. Fall back to an older year.

**Projection**: `BILDETYPE` `360` = equirectangular, black at the nadir, car roof visible. `Planar` = perspective.
**Pose**: `RETNING` = heading in degrees clockwise from north. For 360 the image centre is that heading: in one Bergen
picture the sun's position agrees to about 10 degrees. Time has a UTC offset, and the same sun check fits it.
No pitch, roll or altitude; no camera calibration for 360. Planar has `BASELINEINFO` (meaning not established).
**Coverage** (tested totals), all Norway:

| 360 layer | pictures | | planar layer | pictures |
|---|---|---|---|---|
| 2021 | 1,806,785 | | 2014 | 768,019 |
| 2022 | 4,660,352 | | 2016 | 2,153,708 |
| 2023 | 4,231,453 | | 2020 | 5,963,561 |
| 2024 | 5,013,677 | | 2024 | 3,781,741 |
| 2025 | 5,875,820 | | 2025 | 3,920,742 |

Road categories seen: E, R, F (state and county roads). Expect little on municipal streets. Spacing seen: about 5-10 m.
**Licence**: NLOD (Norwegian Licence for Open Government Data), stated at https://dataut.vegvesen.no/en/dataset/vegbilder
(text https://data.norge.no/nlod/no). Reuse, derivatives and commercial use allowed with attribution. WFS says Fees NONE, AccessConstraints NONE.
**Limits**: none stated. A few of my requests were reset; a retry worked. Go one at a time with backoff.
**Looked at**: Bergen 360 (sharp, blurred people and vehicles, blown-out sky) and Bergen planar (very good facade detail).

## 2. OpenStreetView-5M (Hugging Face): includes the Sharjah proof area

A research selection of Mapillary pictures, republished as files. **It needs no Mapillary token.**

**Endpoint** `https://huggingface.co/datasets/osv5m/osv5m/resolve/main/` with `train.csv` (2.9 GB), `test.csv` (116 MB),
`images/train/00..97.zip` (range read from my loop, not a listing), `images/test/00..04.zip` (about 2.2 GB each, last one smaller).

**No live location query.** Tested method: stream `train.csv` once and keep the wanted country or box; then open the zips
with HTTP Range requests and read single pictures. The CSV does not say which
zip holds an id, so read each zip directory once and cache an id-to-zip index.

**Tested result around the proof point 25.3575, 55.3880 (train.csv):**

| radius | 500 m | 1 km | 2 km | 5 km | 10 km |
|---|---|---|---|---|---|
| pictures | 15 | 61 | 146 | 413 | 1,302 |

UAE total 14,954 in train + 95 in test. Train by city: Abu Dhabi 4,927, Dubai 3,245, **Sharjah 3,125**, Al Ain 1,818, Ajman 807.
UAE years: 2013-2022, mostly 2017 (10,306). Also Kuwait 10,845, Oman 10,537, Bahrain 8,567, Qatar 5,059, Saudi Arabia 3,280.

```json
{"id":"312406090410537","latitude":25.360222060221,"longitude":55.388709643288,"country":"AE","city":"Sharjah",
 "captured_at":"1496557061000","sequence":"tziq8zHq4JSUWe5RBjqh_A"}
```
**Picture**: `images/train/04.zip` -> `<id>.jpg`, tested 910x512 (others 682x512). This is the largest size here. The id is
the Mapillary id, so with a free token the same picture should be available larger (not tested).
**Projection**: perspective, mostly dashcam (windscreen and dashboard visible, wide-angle distortion).
**Pose**: position and time (ms) only. **No heading, pitch, roll, altitude or camera model**; heading must be estimated.
**Coverage**: 4,894,684 train + about 210,000 test, worldwide, deliberately thinned out, so rarely a dense sequence.
**Licence**: CC BY-SA 4.0, stated on https://huggingface.co/datasets/osv5m/osv5m. Commercial use and derivatives allowed with
attribution (use `creator_username`) and share-alike.
**Limits**: Hugging Face answered 429 when I opened zips about twice a second. Go slower and cache.
**Looked at**: six pictures within 2 km of the proof point. Real Sharjah blocks: facades, balconies, AC units,
Arabic and English shop signs, cars and palms, all legible. Resolution is modest but useful for storeys, colours and materials.

## 3. Chania municipality, Crete (Greece)

**Endpoint** `https://gisservices.chania.gr/geoserver/wfs` (WFS 2.0.0, no key)

| layer | count | extent (lon, lat) |
|---|---|---|
| `chaniavec:mbm_poi_panoramic360_maverick` | 168,910 | 23.909-24.154, 35.461-35.593 |
| `chaniavec:mbm_poi_panoramic_360_mx7` (car, outskirts) | 34,864 | 23.916-24.148, 35.457-35.583 |
| `chaniavec:mbm_poi_panoramic360_heron` (on foot, old town) | 1,793 | 24.008-24.041, 35.513-35.522 |

**Tested query** (lon,lat order; 4,543 matches)
```
https://gisservices.chania.gr/geoserver/wfs?service=WFS&version=2.0.0&request=GetFeature&outputFormat=application%2Fjson&srsName=EPSG:4326&typeNames=chaniavec:mbm_poi_panoramic360_maverick&count=2&bbox=24.010,35.510,24.022,35.520,EPSG:4326
```
```json
{"id":"mbm_poi_panoramic_360_mx7...","properties":{"id":20001,"gps_seconds_s":1391339358,"latitude_deg":35.49866047,
 "longitude_deg":23.94049318,"altitude_ellipsoidal_m":101.1922687,"roll_deg":2.7997,"pitch_deg":1.4773,"heading_deg":70.5332,
 "file_name":"https://dtwin.chania.gr/panorama-data/2024/mx7/pano_20240207_06_0009_000717.jpg"}}
```
**Trap**: GeoJSON geometry is rounded to 3 decimals (about 100 m). Use the attributes: `latitude_deg`/`longitude_deg` (mx7),
`x`,`y`,`z` (heron) or `East`,`North`,`Height` (maverick) in the Greek grid EPSG:2100.

**Full resolution**: GET `file_name`. Tested: mx7 8000x4000 (2.8 MB), maverick 8000x4000 (6.0 MB), heron 8192x4096 (5.3 MB).
**Projection**: equirectangular. **Pose: position, height and three angles for all three, but conventions differ:**

| layer | heading | checked how |
|---|---|---|
| mx7 | `heading_deg`, clockwise from north, image centre | sun position, within 4 degrees, one picture |
| heron | `kappa`, clockwise from north, image centre | sun position, within 1 degree, one picture |
| maverick | `(90 - Kappa) mod 360`; Kappa runs counter-clockwise from east | track direction, most of a 15-point sample |

**Time**: mx7 `gps_seconds_s` = seconds since 6 Jan 1980 (GPS time); heron `timestamp` = Unix. Maverick `GPS_Time` looks like
seconds of the GPS week, with no date found. Spacing about 3 m (maverick). Year 2024 (from folder and file names).
**Licence**: CC BY 4.0 in the data.europa.eu record, id `gis-chania-wms-chaniavec-mbm_poi_panoramic360_maverick`
(from data.gov.gr). Reuse, derivatives and commercial use allowed with attribution. **Limits**: none stated.
**Looked at**: one per layer. Very sharp; bottom black or operator/car visible. The best-posed ready-to-use set found.

## 4. Vienna: Kappazunder (Stadt Wien, MA 41): laser scan and pictures from the same drive

**4a. Test drives: pictures by program, tested.** Plain zips that accept Range requests:
```
https://www.wien.gv.at/ma41datenviewer/downloads/Wien/Testdaten/03_Kappazunder_Testdatensatz_2023.zip            (3.9 GB, 8 Sep 2023)
https://www.wien.gv.at/ma41datenviewer/downloads/Wien/Testdaten/03-Datenpaket-Testdatensatz-Kappazunder-2020.zip (5.5 GB, 8 Jul 2020)
```
The inner zips are stored uncompressed, so one picture can be read without downloading everything (tested for 2023).
No bbox query: read the metadata file and filter on x/y.
```
index,trajectory,gpsWeek,gpsSec,path,dataSource,sensor,x,y,z,rx,ry,rz
545076,20230908_112,2278,475208.459971,data\images\20230908_112\lb9-0\99088-0-0.jpg,lb9,0,4165.984,347908.914,9.914,-1.44355,1.45076,3.00334
```
- 2023: 232 panoramas, six faces each. Tested faces 4016x4016. LAZ point cloud, 745 MB.
- 2020: 1,452 image rows (about 242 panoramas). Faces 7130x7130 per the calibration file (I did not download a 2020 face). LAZ, 598 MB.
- **Projection**: cube map of six perspective faces with interior orientation; not equirectangular.
- **Pose**: full exterior orientation per face, GPS week and second, height. Coordinates EPSG:31256, heights EPSG:8881. Angles in
  radians, yaw positive north to east; rotation order in https://www.wien.gv.at/stadtentwicklung/stadtvermessung/pdf/datainterface-kappazunder-en.pdf (written for 2020).
  Stated accuracy: under 10 cm (2020), under 20 cm (2023).
- **Looked at**: two 2023 faces. Superb facades; cars blurred, survey car masked grey.
- **Suggest to proof**: this is a ready ground-truth place, with pictures, poses and laser scan in one open download.

**4b. Whole city: positions by program, pictures only through a form.** Every 3 m on the whole street network (stated).
```
https://stp.wien.gv.at/GeodatenviewerWMS?service=WMS&version=1.3.0&request=GetFeatureInfo&layers=KAPPAZUNDERPANO&query_layers=KAPPAZUNDERPANO&styles=&crs=EPSG:3857&bbox=1822060,6141300,1822360,6141600&width=600&height=600&i=256&j=497&format=image/png&feature_count=2&info_format=application/geo%2Bjson
-> {"TRAJECTORYID":"15752","LOSID":"6A","GPS_WEEK":"2108","EPOCH_S":"551795,94","IMAGE_NAME":"WE1H1JRU.jpg"}   (geometry is null)
```
The pictures come from https://geoportal.wien.gv.at/map/main/geodaten/ : draw an area, then confirm by **e-mail or city account**.
A person can do that free of charge and hand the package to an agent; I did not. Its text covers 2020 only; a 2023
citywide campaign is listed in the portal's map (about 34 TB of images), its availability not established.
The WFS `https://data.wien.gv.at/daten/geo` that should give positions as points answered HTTP 500 each time.

**Licence**: CC BY 4.0 for the 2020 citywide data and its positions, and for the city's geodata downloads generally:
https://www.wien.gv.at/stadtplanung/geodatenviewer-ogd-daten-herunterladen (credit starts "Datenquelle: Stadt Wien - ..."; copy the exact wording from that page).
The API result I read did not print a licence for the two test zips; that page lists both sets.

## 5. Boreas (University of Toronto)

`https://boreas.s3.amazonaws.com/?list-type=2&delimiter=/` (public S3 listing, tested). Per drive: `camera/<time>.png`,
`applanix/camera_poses.csv`, `applanix/gps_post_process.csv` (latitude/longitude **in radians**), `calib/`, `lidar/`, `radar/`.
```
GPSTime,easting,northing,altitude,vel_east,vel_north,vel_up,roll,pitch,heading,angvel_z,angvel_y,angvel_x
1630597331027681,-4.4125,0.5045,-0.2027,0.0003,0.0009,0.0017,1.5220,-1.3118,0.0306,...
```
Tested picture `boreas-2021-09-02-11-42/camera/1630597331027681.png`: 2448x2048 PNG, 3.0 MB. Perspective, one forward camera, 10 Hz (stated).
Roll, pitch, heading are given in radians for the rotated camera frame: use the pyboreas documentation, do not read them as a compass.
No bbox query, one repeated route; the drives I listed run from Nov 2020 to Sep 2021 (first 30 only). Value: the same street in all seasons, with lidar.
Licence CC BY 4.0, stated at https://registry.opendata.aws/boreas/ . A third-party dataset card reportedly calls the licence unknown, so recheck before shipping. I did not open the picture.

## 6. Fixed road cameras (light and weather references, not for walking a street)

- **Finland, Digitraffic**: `https://tie.digitraffic.fi/api/weathercam/v1/stations` (gzip required), 811 stations, 2,283 views.
  Detail `/stations/C01508`, picture `https://weathercam.digitraffic.fi/C0150801.jpg`, tested 1280x720. Direction only as a road direction or name.
  CC BY 4.0: https://www.digitraffic.fi/en/terms-of-service/
- **Singapore**: `https://api.data.gov.sg/v1/transport/traffic-images`, tested 1920x1080, latitude/longitude, no heading. My two
  calls differed: one returned only 7 cameras. Licence https://data.gov.sg/open-data-licence allows commercial use and adaptation with attribution.

---

# Not usable now

## Worth one e-mail or a free key 
- **Hong Kong, Streetscape 360 (Lands Department)**: the biggest prize. Its keyless position file, tested, holds **3,370,477 panorama
  positions** with height (lon 113.853-114.374, lat 22.205-22.562):
  `https://3d.map.gov.hk/mapviewer/panoramas/streetscape-360-api.zip`. The points have no date, id or heading. Pictures need an API key,
  free on request from the Lands Department. Terms allow copying and distribution, commercial too, with credit and an **indemnity
  clause**; they do not explicitly mention derivatives. https://portal.csdi.gov.hk/csdi-webpage/apidoc/streetscape-360-api
  The page shows an example URL containing a key; I did not use it.
- **Geograph (Britain and Ireland)**: 8.4 million photos, CC BY-SA. The docs tell agents to have their user register for a key first. I had
  made one keyless call before reading that, then stopped. https://www.geograph.org.uk/help/api
- **Vienna citywide pictures**: e-mail confirmation, see 4b.
- **Mapilio**: public pictures CC BY-SA, but its pricing page says originals cannot be downloaded (from a search summary). No public API docs found; one guessed endpoint gave 500.
- **Denmark, Dataforsyningen**: 401 without a token. (Skraafoto are aerial obliques anyway.)

## Closed licence or non-commercial
- **Vilnius 360** (Esri sample layer): "All rights reserved". **Prague REALMAP** (Mosaic): 13.5K, but non-commercial and registration (search results).
- **Argoverse 2**: the S3 listing is open, but the licence is non-commercial as far as I know (not rechecked).
- **Buenos Aires parcel facades**: `https://fotos.usig.buenosaires.gob.ar/getFoto?smp=017-009-018&i=0` works without a key (676x800, 1997-2010), but I found
  no licence for the photos. Do not use until the city confirms.
- **"MIT" Street View sets on Hugging Face and Zenodo**: several are named as Google Street View copies. The uploader cannot license them. Avoid.
- **Cologne, Stuttgart, Braunschweig**: official panoramas, internal use only. **Krefeld**: record says full 360 + lidar since 2017 but appears to be for administrative use, no download.

## Dead or unreachable today, retry later
- **Piraeus**: panorama layer listed CC BY 4.0; server reset every connection. **Papagou-Cholargos**: timed out.
- **Kalamata, Syros, Keratsini-Drapetsona**: listed CC BY 4.0, but the layer is unknown to their servers.
- **Dubai, Ajman**: no open street-level dataset found by search. **Sharjah** data portal: not reachable from here (502). **Riyadh**: ArcGIS panorama points are public, but the picture paths are on a local `E:\` drive.
- **Kansas DOT**: token required, videolog service gone. **Wikimedia Commons**: 429 on the first call from this shared address.
- **Berlin**: open 360 release announced in 2025; not in the city catalogue search yet. Watch it.

## Already covered by Mapillary
Detroit (city account `codgis`), Gävle (48,000 panoramas, 2015), Vermont DOT. **Global Streetscapes** (Hugging Face, CC BY-SA 4.0) is mostly
tables about 10 million Mapillary/KartaView pictures in 688 cities (Dubai 21,801, Abu Dhabi 12,064, no Sharjah): useful as an index, not a picture source.

## Searched, nothing usable found (search only, not proof of absence)
Finnish road-survey photos, Sweden (Trafikverket: key), Estonia, Latvia, Lithuania, Swiss cities, Rotterdam/The Hague/Utrecht/Eindhoven, Poland, Québec, Canada, Australia,
New Zealand, Japan (point clouds yes, pictures no), Taiwan, São Paulo, US state DOTs (WSDOT and CTDOT by request only), Washington DC (closed vendor imagery and Mapillary).
Not looked at: Belgium, Catalonia (ICGC), Italy's own portals, Philadelphia, New York City, Utah.
ArcGIS Online lists about 1,000 public oriented-imagery layers; I scanned titles and extents of about 700: mostly demos, drones and projects without a licence.
