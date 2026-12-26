# proof

**State (26 December, 18:16 UTC):** without Agent Map: 29 runs finished. With it: 17. Next: the recognition test for the four scenes, then a new street by lot once
Street's fronts are repaired. Three district places were drawn and not run (`proof/RESULTS.md`). Guilin and Saint Petersburg are not tested, legal question open. One run at a time. Ledger: `proof/results/runs.json`.
Blind-judged so far: the fronts pair and the two scene pairs. All comparisons on one page: `proof/RESULTS.md`.

**A street to walk through, two streets drawn by lot, version f994209, 1 pair each: one equal, one better by the smallest of margins.** Nieuw-Vennep: closer to the photos
12 : 12, all else alike, 26.9 minutes without us, 20.1 with us. Lyon: 19 against 17 of 19 houses within 1 m, because of two courtyards nobody sees; closer to the photos 8 with us,
16 without; 18.4 minutes without us, 33.4 with us. Nobody used our own page: it had 0 of 13 fronts after 5 minutes, while `fronts` found 20 of 21 on the same street.
Not dramatic. What would change it, and what is weak in this test: `proof/scene/README.md`.

**District task, Medellín, drawn by lot, version 55abbbb, 1 pair: worse.** 29 % of the front length shown without us, 25 % with us; the only open 360-degree
ride there could show 31 %. 16.2 minutes and 253,000 tokens without us, 19.6 and 275,000 with us. Our street tools found nothing: the ride is on Wikimedia
Commons, and both agents found it there by themselves. `street_coverage` and `collect` had their answers within 3 s, but the command never ended; about 4.5
minutes went by with waiting. In six of six repeats with an empty cache it hung, also in bb1d177; repaired by Atlas in 0f35472, seven of seven calls
ended after 5 to 7 s. In our favour: the agent saw that the ride's
recorded positions lag by 13 m and put them right; without us they were taken over. No wrong direction on either side.

**District task, Turin, drawn by lot, version 0336aab, 1 pair: near tie, slightly worse.** 31 % of the front length shown without us, 29 % with us; all open
360-degree photos together could show 34 %. 20.4 minutes and 255,000 tokens without us, 17.1 and 297,000 with us. `collect` for all streets crashed for
every place from 04:37 UTC on (a function defined twice); the agent repaired it by itself. Then it made its own list of fronts, because ours says "no
building stands along this side" for much of the main square. 16 of 119 directions with us are wrong by more than 25 degrees, 3 of 110 without us; 9 of the
16 come from our levelling, which calls them measured. Street knows. Both sides asked Wikimedia again too early.

**Every front of a street drawn by lot (Rue Clos Poncet, Villeurbanne), version d73b72d, 1 pair, blind-judged: faster, but worse pictures.** Share of the
street's front length with a picture that is whole, straight and to scale: 63 % without us, 51 % with us. Beside it, if two pictures for one building and
two walls that really are uneven are accepted: 100 % and 54 %. With us 11.2 minutes and 216,000 tokens, without 24.7 minutes and 255,000. Our loss is two
long fronts whose upper floors lean by 4.5 degrees. Both pictures are the agent's own work: our one call took 28 s, and the agent
used none of its fronts. It showed a balcony stretched over the longest front, half of another empty, seams that don't match, and a hedge and a
bamboo as fronts. So the agent fetched the photos, levelled them, fitted the cameras, straightened and joined them itself.
Both sides named the same two hidden houses and invented nothing. `proof/results/fronts-villeurbanne.json`.

**Walk on a street drawn by lot (Rue Émile Renouf, Le Havre), version 7c32cfc, 3 pairs: slightly ahead.** All six runs gave 15 pictures of the whole street
in order. Without us 2.4, 2.6 and 2.6 minutes, 102,000 to 112,000 tokens; with us 1.6, 2.6 and 1.4 minutes, 94,000 to 103,000. The call takes
16 to 30 s. In all three runs our first picture faced the wrong way, because the source stores that photo's direction wrongly and we
passed it on without a warning; the agents noticed and repaired it. About half of the 1,000 photos we asked for around that street carry such a
direction. Street knows. One street where open pictures are complete; it says nothing about harder ones.

**`compare_model`, second test, version 9590f82, three new houses by lot: it can object, it can't confirm.** None of 26 wrong models got "agrees",
14 were contradicted, 2 of these only because of lettering and goods in a shop window. None of the 3 right models got "agrees" either: two "cannot
tell", one wrongly contradicted for that same shop window. On a front of 21 equal bays the right model and one shifted by a bay get the same answer.

**First test, version 1095f2a: a wrong model sometimes passed.** Two houses by lot, nine wrong models each: 15 of 63 answers passed,
9 named an error, 39 refused. A house with one floor too many passed in two of four pictures. `proof/compare_model/README.md`.

**First comparison, walking a Paris street, 3 runs each: we are no better.** Every run covered the whole street in order.
Without us 2.3 to 2.4 minutes and 92,000 to 106,000 tokens; with us 2.5 to 3.3 minutes and 87,000 to 105,000. Lost time:
`collect` and place names refuse "Arbre-Sec" for "Arbre Sec", and a 90 s survey only to learn where the street runs.

**The Paris walk with Street's first one-call version (9c03e01), 2 pairs: not faster.** Without us 2.0 and 2.0 minutes, 89,000 and 100,000 tokens;
with us 2.6 and 2.5 minutes, 102,000 and 104,000. The call takes 28 s, but its views ahead look 19 degrees up and stop 15 m early, so both
agents made them again. Repaired since; the third pair was dropped for that reason.

**District task, first of three cities (Abidjan, 1 run each): we are worse.** Without us 7.8 minutes and 94 % of the street
sides that open pictures show; with us 11.6 minutes and at most 80 %. The order is the same in 18 settings of the scorer.
Tokens about equal (191,000 and 179,000). In our favour: every view was labelled front, partly, wall or none.
Slow: a survey (85 s) and three searches for pictures and videos (308 s, partly in the background) that found nothing.

**District task, second city (Québec, 1 run each): behind in total.** Fronts shown by length: 61 % without us, 41 % with us.
The run without us found the city's heritage directory by web search, 153 photos of single buildings, without an open
licence. From KartaView alone it has 35 %, we have 41 %. The run
without us reached the city's photos by requesting about 6,000 numbered pages, which our own rules forbid our tools.
Time and tokens about equal (18.9 and 16.8 minutes, 250,000).
In Abidjan and Québec the agent with us used our tools to look around and then wrote its own code for the rest.

**District task, third city (Soacha, 1 run each): a tie.** No open street picture exists there; both runs said so and invented nothing.
30.1 minutes with us, 36.9 without (10 of them a wait Wikimedia asked for); 122,000 and 125,000 tokens. Both kept
asking Wikimedia after it had told them to wait, against rules 3.

What agents already do well without us (few runs, no rates yet):
- **Facts:** all 4 runs in Paris and Strasbourg found the national or city laser scan unaided. 3 match the main heights,
  1 is 0.6 to 0.7 m low on two. Sharjah: estimate, marked as one.
- **Rainy evening:** Paris and Strasbourg, convincing single pictures from real photos, inventions listed.
- **Around 1970:** Strasbourg 29 pictures, Sharjah 17 files, Paris 17, dated with care. Paris has none of the whole corner
  from 1968 to 1972 and says so; 10 of its 17 are watermarked agency previews that need a licence.
- **Walking a street in Paris (3 runs):** complete every time, see above.
- **All angles of a Paris building (1 run):** 65 pictures from 1868 to 2025, both street faces, sources and licences given.
  Three hardly show the building. 32 minutes, 181,000 tokens.
- **Rebuilding the Paris corner (1 run):** strong. Real facade photos on real footprints, roofs from the national scan,
  street recognisable. Agreement with its own source, not accuracy: 0.96 overlap and 0.17 m
  median height difference to the scan it was built from. 35 minutes, 298,000 tokens.

Where they are weak:
- **Rebuilding the Sharjah corner (1 run):** a clean model, but the main shop front is a guess. The README says so; in the
  model only one background building is named as estimated, the front is not, nor in the screenshots.
- None of the 4 facts runs in Paris and Strasbourg looked in an open street picture archive.

Not known yet: rebuilding in Strasbourg, the other street tasks.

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
