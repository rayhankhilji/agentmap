# Does Agent Map make agents better at real places?

Written by `proof/score/page.py` from `proof/results/runs.json`; don't edit by hand. Rules and every change to them: `proof/README.md`.

**Not dramatically, so far.** The same agent gets the same task with and without Agent Map, and no hint how to solve it. Ranges are the lowest and highest run.

**Every scored pair under the rules in force since 25 December: quality better with us in 1, equal in 7, worse in 3; shorter with us in 6, as long in 1, longer in 4; together 155 minutes without us and 142 with us, 1,945,000 and 1,956,000 tokens.** With the earlier rules, all scored pairs: quality better with us in 1, equal in 10, worse in 5; shorter with us in 7, as long in 1, longer in 8; together 189 minutes without us and 179 with us, 2,681,000 and 2,664,000 tokens. Nearly all the time saved comes from two pairs: Villeurbanne, where our pictures were worse, and Soacha, where Wikimedia made the run without us wait ten minutes. A near tie to our disadvantage counts as worse. Pairs of different tasks are not of equal weight, so this is a count, not a rate.

| task | runs each | version | minutes without / with | thousand tokens without / with | result |
|---|---|---|---|---|---|
| Walk down a street in Paris, first version | 3 | af11b25 | 2.3 to 2.4 / 2.5 to 3.3 | 92 to 106 / 87 to 105 | Worse: same pictures, more time. |
| The same walk, second version | 2 | 9c03e01 | 2.0 / 2.5 to 2.6 | 89 to 100 / 102 to 104 | Worse: same pictures, more time. Our views looked 19 degrees up, both agents made them again. |
| Walk down a street drawn by lot, Le Havre | 3 | 7c32cfc | 2.4 to 2.6 / 1.4 to 2.6 | 102 to 112 / 94 to 103 | Slightly better: same pictures, less time in two of three pairs. Our first picture faced the wrong way each time; the agents repaired it. |
| Every front of a street drawn by lot, Villeurbanne | 1 | d73b72d | 24.7 / 11.2 | 255 / 216 | Worse pictures in half the time: 63 % of the front length right without us, 51 % with us (100 % and 54 % on a milder reading). The agent with us could not use our fronts and made its own. |
| Every front of a district, Abidjan | 1 | ea7bf39 | 7.8 / 11.6 | 191 / 179 | Worse: 94 % of what open pictures show without us, at most 80 % with us, and slower. |
| Every front of a district, Québec | 1 | ea7bf39 | 18.9 / 16.8 | 251 / 247 | Worse in total: 61 % without us, 41 % with us. From KartaView alone 35 % and 41 %. |
| Every front of a district, Soacha | 1 | ea7bf39 | 36.9 / 30.1 | 125 / 122 | Tie: no open street picture exists there, and both said so. |
| Every front of a district, Turin | 1 | 0336aab | 20.4 / 17.1 | 255 / 297 | Near tie, slightly worse: 31 % of the front length shown without us, 29 % with us; the open 360-degree photos could show 34 %. Directions wrong by more than 25 degrees: 3 of 110 without us, 16 of 119 with us. Our call for this task crashed; the agent repaired it and then made its own cut-outs. |
| Every front of a district, Medellín | 1 | 55abbbb | 16.2 / 19.6 | 253 / 275 | Worse: 29 % of the front length shown without us, 25 % with us; the one open 360-degree ride there could show 31 %. Our street tools found no picture, and two of our calls never ended. Better with us: the agent noticed that the ride's recorded positions lag by 13 m and moved them; without us they were taken over. |
| A street to walk through, drawn by lot, Nieuw-Vennep | 1 | f994209 | 26.9 / 20.1 | 300 / 276 | Equal: both sides built a street one can walk through; closer to the photos 12 : 12 of 24 blind judgements, heights alike, on neither side a front that is right as a whole. Our fronts tool found 0 of 18 there, both agents made their own. |
| A street to walk through, drawn by lot, Lyon | 1 | f994209 | 18.4 / 33.4 | 250 / 269 | Better by our rule, and only just: 19 of 19 houses within 1 m of the survey with us, 17 without, because of two courtyards nobody sees from the street. Right fronts 82 % on both sides. Closer to the photos: 8 of 24 with us, 16 without (17 would have won the item). And 15 minutes slower. Our own page had 0 of 13 fronts after 5 minutes; the agent built its own. |

## What the table does not show
- The same walk, second version: The third pair was dropped, because the cause was known and repaired.
- Walk down a street drawn by lot, Le Havre: One street, where open pictures are complete.
- Every front of a street drawn by lot, Villeurbanne: One pair. Measured blind.
- Every front of a district, Abidjan: One pair.
- Every front of a district, Québec: One pair. The run without us read about 6,000 numbered pages of the city's site, which our rules forbid our tools.
- Every front of a district, Soacha: One pair.
- Every front of a district, Turin: One pair. The measure was written after the runs and repaired once, for both sides alike. Whether a front is hidden by trees or cars is not measured.
- Every front of a district, Medellín: One pair. Both agents found the same ride on Wikimedia Commons, which our count of open pictures had missed. Both asked Wikimedia again too early.
- A street to walk through, drawn by lot, Nieuw-Vennep: One pair. Hedges hide the ground floors, so "right fronts" could not tell the two sides apart. Equal rests on my own check of what was made up; by the judges' raw count (15 things without us, 7 with us) it would be better with us. `proof/scene/README.md`.
- A street to walk through, drawn by lot, Lyon: One pair. Someone walking there would not call ours the better one.
- Fewer than three pairs settle nothing. Until 25 December the two runs of a pair ran side by side on one machine; since then they follow each other.
- Of the district places of the second draw, 2 of 5 are run because the others had no open pictures by our count, which did not look at Wikimedia Commons and is to be repeated. No figure here is an average over the world.
- The agents with us are told that the tools exist. Whether an agent would pick them by itself is tested apart.

## Runs outside the table
- Finished, without a partner so far: facts-paris-1, facts-paris-2, facts-strasbourg-1, facts-strasbourg-2, facts-sharjah-1, rain-strasbourg-1, rain-paris-1, history-sharjah-1, history-strasbourg-1, history-paris-1, rebuild-sharjah-1, rebuild-paris-1, angles-paris-1, walk-paris-with-4
- Void, with the reason in the ledger: rain-sharjah-1, rebuild-paris-1 (first start), rebuild-strasbourg-1, rain-sharjah-2, walk-paris-with-5, walk-paris-with-6
- Stopped or never started, with the reason in the ledger: district-guilin-1, district-guilin-with-1, district-petersburg, walk-paris-6, walk-paris-with-9, walk-mulhouse 1 to 3, both sides, district-assiut, district-hail, district-cancun

## Tests of single tools
- `compare_model`, first test, version 1095f2a: a wrong model passed in 15 of 63 answers about single photos.
- `compare_model`, second test, version 9590f82, three new houses: 0 of 26 wrong models passed, but 0 of 3 right models did either, and one of them was rejected. It can object, it can't confirm yet. The cause of that rejection is repaired (7a3845e), checked on the same house; a third test on new houses is still to come. `proof/compare_model/README.md`.
- `survey_place`, building heights, version 3f1017b, scored once on three squares in three cities of the United States, drawn by lot, against older laser flights we don't use: 1,234 buildings, middle error 0.10 m, 86 % within 1.5 m. The stated error is right for the ordinary house (65 % within one; it should be 68 %). **By our rule it fails on gross errors:** 6.0 % of the heights labelled "measured" are more than 3 m off without a warning, 2 % were allowed. Looked into afterwards: in 58 of these 70 cases our height fits the newer flight, so the place or the older survey differs; in 8 we are wrong. The rule was too strict for flights so far apart. `proof/heights/holdout.md`.
- The same in one French city, version ff32b21, 1,242 buildings: middle error 0.17 m, 86 % within 1.5 m. For a short time on 26 December this page said the stated error was too small by half. That was our own mistake in measuring the ground: `proof/heights/README.md`.
