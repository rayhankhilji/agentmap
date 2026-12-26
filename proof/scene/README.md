# A street to walk through: the result

26 December 2026. Rule: `proof/score/scene.md`, written and sealed before the draw. Task: `proof/tasks/scene.md`. Our version f994209. The draw script is opened
in `draw_scene.py.txt`; its SHA-256 is the one in the rule. All answers of the judges, with the key: `judgements.json`.

**By the rule: one street equal, one street better with us, by the smallest of margins. Not "dramatically better".**

| | Zwanenstraat, Nieuw-Vennep (NL), 123 m | | Rue Duhamel, Lyon (FR), 221 m | |
|---|---|---|---|---|
| | without us | with us | without us | with us |
| page works offline, keyboard walks | yes | yes | yes | yes |
| steps one can take, end to end | 100 % | 100 % | 100 % | 100 % |
| houses within 1 m of the older flight | 8 of 8 | 8 of 8 | 17 of 19 | **19 of 19** |
| right fronts, share of the front length | 0 % | 0 % | 82 % | 82 % |
| closer to the photo, of 24 blind judgements | 12 | 12 | 16 | 8 |
| made up without saying so, as the judges counted | 15 | 7 | 9 | 7 |
| the same after my check | 7 | 7 | 6 | 5 |
| minutes | 26.9 | 20.1 | 18.4 | 33.4 |
| thousand tokens | 300 | 276 | 250 | 269 |
| tool calls | 60 | 56 | 57 | 68 |
| **result** | | **equal** | | **better** |

## How thin the win in Lyon is
- It rests on heights alone, 100 % against 89.5 %, where 10 points were needed. The two houses that decide it stand round courtyards, which the side without us
  roofed over; its README says so, and nobody sees it from the street. Looking only at the first 12 m behind the fronts it is 19 against 18 of 19, which would be a tie.
- In "closer to the photo" the side without us got 16 of 24. With 17 it would have won that item, and the pair would have been a tie.
- It took us 15 minutes longer.

Nobody walking down Rue Duhamel would say that ours is the better one. The rule stands as it was written, and so does this sentence.

## Made up without saying so: why there are two numbers
One judge looked at each model, and they were not equally strict: generic benches were a finding for one and "unclear" for the other. So I put the lists of a street
together, looked for every kind of thing on both sides, and counted what one sees while walking, what is not so in reality, and what the README does not say.
The same thing named twice counts once; a sentence in a README counts only through the thing it is about.
- Zwanenstraat, both sides: an empty lawn to the horizon, one bin and one bench for all, one chimney for all, invented surfaces of lawn and soil. Only with us: street-name signs that don't exist, a second downpipe beside
  the real one, a dark band across the roofs. Only without us: tiles of number 15 copied from number 9, a black edge on its dormer that is white, number plates of its own design.
- Rue Duhamel, with us: sky and dormers painted on the top of a wall, the red fence twice, the orange sign in the car park twice, garbled shop signs, a piece of roof in the
  air. Without us: tall spikes on roofs, a separate hipped roof on every house, dormers with sky in them, a strip of sky on a side wall, garbled signs, dark blue ground in the side street.
- Struck: brick tones and surfaces drawn from noise where the real thing looks the same, windowless walls (the rule says a plain wall is no invention), retouched asphalt, strips under 60 cm.

With the judges' own numbers the Dutch street would count as better with us too. I don't use them, because the difference comes from the judges and not from the
streets. "Dramatically" would be out of reach with either count: right fronts are as many on both sides, and both sides have a street one can walk through.
This count is mine alone and it decides something, so it is the weakest part of this test.

## What the agents without us did better
- Lyon: sharper pictures from newer photos (May 2025; ours December 2022), readable shop signs, closed trees instead of lumps, balconies that stand out, and 15 minutes less.
- Nieuw-Vennep: the wide tree, the speed bumps, darker brick and houses visible behind the conifer.

With us was better: the long set-back school in Lyon, clean where the other is smeared; roofs with their real chimneys; in Nieuw-Vennep the bungalow and the tree line.

## What the agents with us did with our tools
| | used | written by themselves, though a tool should have done it |
|---|---|---|
| Nieuw-Vennep | map, coverage, survey, picture from above, 326 photos by `collect` | download of house models and the city's base map; matching 124 photos with each other; front pictures; the whole model; page and walking |
| Lyon | map, coverage, survey, the city's own 3D model by `city_block` (this is where its good heights come from) | matching about 100 panoramas; front pictures; the whole model; page and walking |

- Nobody used our page to walk through. In Lyon it was asked for: after 5 minutes it had **0 of 13 fronts** and neither roof pictures nor paving; "the same call again continues".
- In Lyon `collect(what="fronts")` delivered **20 of 21 fronts** of the same street five minutes after it was called. By then
  the agent was matching panoramas itself. Nine minutes later it looked at two of our overview sheets, and went on with its own pictures; why, it didn't say. The sheets show faults one
  can see: white, burnt-out upper floors, seams that don't meet, the lettering of the hotel cut in two, cars before the walls.
- In Nieuw-Vennep `fronts` delivered **0 of 18**: "there are no panoramas along here, only flat pictures". Both agents made fronts from those flat pictures.

## What would most change this result
1. Put the fronts that `fronts` finds on the page to walk through, in the first call.
2. Use flat photos for fronts, not only panoramas.
3. Do the matching of cameras for the agent: all four wrote it themselves.

## Limits, and what was added on the way
- Two streets, one pair each. That settles nothing about how often this happens.
- The recognition test (chance 1 in 6) is not done yet. It is not one of the five items that decide.
- On Zwanenstraat hedges hide the ground floors, so no front could reach the 80 % that "right" asks for. There the item could not tell the two sides apart. The judge could confirm 44 % of the front with us, 48 % without.
- Written after the first run: the script for the straight-on views. After the second: larger cuts of the same real photos for the judge of the Dutch fronts, since the houses were too small in the first ones. After the third: one of the
  19 straight-on views in Lyon looks 25 m deep instead of 6, because that house stands back. The instruction for the honesty judge was made from `proof/judges/honesty.md` and narrowed to what one sees. All of it is the same for both sides.
- The spots of the six real photos are as published and can be off by some metres, for both sides alike. One photo in Lyon was clearly taken further along.
- The judges of the honesty question saw the logs, so they could tell which side was which. The other judges could not.
- The agent with us in Lyon once printed the first 3,000 characters of another log on this machine, by a file pattern that was too wide. It was about a house in Paris. It said so itself; nothing of it was used.
- Second flights: the Dutch reference is from 2020, the house models used by both sides mostly from the flight of 2023. The Lyon reference is from 2018; neither side used it. The two flights differ by at most 0.2 m on every counted house.
- Position, by moving each model over the reference in steps of 25 cm: with us 0.0 m on both streets, without us 0.35 m and 0.56 m, in steps where the gain is 0.02 m or less. So no difference worth naming.
