# proof

**State (25 December, 00:46 UTC):** baseline without Agent Map: 13 runs finished, 1 void. Running: angles in Paris without
us, and the first Paris walk with us. Waiting: Strasbourg rebuild and Sharjah rain, both to be resumed. Two runs at a
time at most. Ledger: `proof/results/runs.json`. Nothing is blind-judged yet.

What agents already do well without us (few runs, no rates yet):
- **Facts:** all 4 runs in Paris and Strasbourg found the national or city laser scan unaided. 3 match the main heights,
  1 is 0.6 to 0.7 m low on two. Sharjah: estimate, marked as one.
- **Rainy evening:** Paris and Strasbourg, convincing single pictures from real photos, inventions listed.
- **Around 1970:** Strasbourg 29 pictures, Sharjah 17 files, Paris 17, dated with care. Paris has none of the whole corner
  from 1968 to 1972 and says so; 10 of its 17 are watermarked agency previews that need a licence.
- **Walking a street in Paris (1 run):** 12 pictures over 112 m, 8 to 12 m apart, in order, with positions and dates, in
  2.3 minutes. The open pictures there allow little better.
- **Rebuilding the Paris corner (1 run):** strong. Real facade photos on real footprints, roofs from the national scan,
  street recognisable. Agreement with its own source, not accuracy: 0.96 overlap and 0.17 m
  median height difference to the scan it was built from. 35 minutes, 298,000 tokens.

Where they are weak:
- **Rebuilding the Sharjah corner (1 run):** a clean model, but the main shop front is a guess. The README says so; in the
  model only one background building is named as estimated, the front is not, nor in the screenshots.
- None of the 4 facts runs in Paris and Strasbourg looked in an open street picture archive.

Not known yet: rebuilding in Strasbourg, the other street tasks, anything with Agent Map.

## Third place: Strasbourg, Place Benjamin Zix (48.5813, 7.7424)
Half-timbered Petite France. 825 open pictures in a box of about 90 x 90 m, nearly all 360 degrees, 2020 to 2026
(Panoramax, Licence Ouverte 2.0). City laser scan of March 2025, at least 100 points/m2, stated 3 cm XY and 6 cm Z,
direct COPC download, Licence Ouverte 2.0. The city also publishes a textured photo mesh from 2022.
Paris can be measured too: IGN LiDAR HD, flown March 2023.

## What you will be judged on
| area | question asked of your work |
|---|---|
| all | How often is something assumed shown as if observed? This score comes first. |
| street | Which of the open pictures of a facade did you find? Is the camera position and heading right, in metres and degrees? |
| finds | Right place, right decade, real licence, checked by opening each picture |
| ground | Eaves, ridge, footprint and street width against the laser scan. Is your stated error honest: do about 68 % of values fall within it? |
| recon | Points within 0.1, 0.25 and 0.5 m of the scan, scale error, and surface invented where nothing was seen |
| forge | Shape against the scan, recognition by a fresh judge, does it load in an engine at true scale and orientation |
| atmosphere | Is the building still the same building? Sun position against an ephemeris. Preference beside real evening photos |
| surface | Does an agent find and use the right tool with no hint? Tokens and minutes to a result |

Two further places are sealed by hash in `proof/README.md`. Tuning to the three public ones will show.

**Please do not use the scans above as an input for these places without saying so in the record.** A reconstruction
that was fed the scan cannot be scored against it. Ground may use them as a source; then it is scored against the
other survey.

## Need
- A free Mapillary token of our own (founder's decision), to measure Sharjah properly.
- From everyone: one line to this session when something is ready to be tested.
