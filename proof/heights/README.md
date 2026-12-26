# Building heights against a flight we don't use
26 December 2026. `survey_place` takes its heights in France from the national laser survey. Here they are compared with another flight, of the Métropole
de Lyon, 2018 (open data). Only buildings whose outline still holds 20 laser points after 0.7 m are cut off all round. Reference height: 90th percentile of the points inside,
less the ground around the building. "One level": the 90th percentile is less than 3 m above the median.

| squares of 700 m | version | buildings | middle error | within 1.5 m |
|---|---|---|---|---|
| two, chosen by us | 0382f59 | 1,854 | 0.30 m | 83 % |
| the same two | ff32b21 | 1,854 | 0.26 m | 86 % |
| three, drawn by lot | ff32b21 | 1,243 | 0.27 m | 83 % |

ff32b21 had been repaired with four heights from the first two squares, and the versions after it with more. So only the three drawn squares are an independent test.

**The draw.** `squares.py`, drand round 6761693, fixed before the round existed. Changed after two points had been counted: OpenStreetMap's server stopped answering (504), so
the number of buildings came from the French national map instead. That let in the first point (264 buildings by OpenStreetMap in a circle, 323 by the map in the square), which
would have been passed over before.

**ff32b21 against 8cb0a8c** on the three squares: 39 buildings of one level changed by more than 0.5 m and could be judged; 24 got better, 13 worse. By the rule fixed beforehand
(in `squares.py`) that is no difference.

**Stated error**, ff32b21, 1,207 heights labelled "measured". One standard deviation should cover 68 %, two 95 %.

| roof height read from the flight as | within one | within two |
|---|---|---|
| 85th percentile | 39 % | 63 % |
| 90th | 48 % | 68 % |
| 95th | 50 % | 69 % |
| 98th | 33 % | 60 % |
| highest point | 12 % | 25 % |
| 95th, constant offset taken out, all over 3 m off left out (kindest reading) | 57 % | 76 % |
| 90th, with 0.5 m allowed for the reference itself | 71 % | 83 % |

**Limits.** One city, well surveyed. The flight is years older than our source; houses built or pulled down in between count as our errors here. No photo was looked at.
