# Building heights against a flight we don't use
26 December 2026, `survey_place` at version ff32b21. It takes its heights from the newest national laser survey; here they are compared with an older,
separate flight. Reference height, as the tool itself defines a height: from the low end of the ground along the outline (5 % of the ground points within 3 m)
to the 95th percentile of the points inside, after 0.7 m are cut off all round. At least 20 points inside and 10 on the ground. Scorer: `score.py`.

| | one French city, 3 squares of 700 m drawn by lot | another country, 3 squares, the trial of the holdout's draw |
|---|---|---|
| buildings | 1,242 | 1,062 |
| middle error | 0.17 m | 0.08 m |
| within 1.5 m | 86 % | 85 % |
| labelled "measured" | 1,206 | 1,012 |
| within one stated error (should be 68 %), roof read as 90 % / 95 % of the points | 64 / 59 % | 60 / 69 % |
| within two (should be 95 %) | 79 / 78 % | 80 / 84 % |
| over 3 m off with a stated error under 1.5 m | 7.2 % | 4.8 % |

**So:** the ordinary height is good and its stated error about right. But 5 to 7 in 100 "measured" heights are more than 3 m off this older flight without a word. How many of them are
changed houses was not known here; in the later test, `holdout.md`, it was most of them: 58 of 70. In the French city there
are 92 (whatever their stated error): 59 too high, 33 too low, 68 with less than 100 m2. In a few that were looked into, a small house had been given the height of a taller neighbour. A wider error for all doesn't cure that; the houses at risk have to be marked.
One of the three squares in the other country is clearly worse than the rest: 112 buildings, middle error 0.50 m, 57 % within 1.5 m.

## Correction
Between 11:01 UTC and the push of this text this page said that the stated error is "too small", about half of what it should be, and gave a middle error of 0.27 m. **That was wrong, and the
mistake was ours, not the tool's:** we had taken the ground from 6 to 11 m around the house, at its 20th percentile. On a slope that is another height than the
one the tool states. It came out when the scorer was written a second time and gave other numbers. By the old reading 48 to 50 % lay within one stated error. The tool's owner had
already doubled the stated errors because of it (69de035) and has been asked to take that back.

## The draw in France
`squares.py`, drand round 6761693, fixed before the round existed. Changed after two points had been counted: OpenStreetMap's server stopped answering (504), so
the number of buildings came from the French national map instead. That let in the first point (264 buildings by OpenStreetMap in a circle, 323 by the map in the square), which
would have been passed over before. ff32b21 had been repaired with four heights from two other squares of the same city; those squares are not counted here.

**ff32b21 against 8cb0a8c** on the three squares, with the old ground: 24 buildings better, 13 worse. By the rule fixed beforehand (in `squares.py`) that is no difference. With the
right ground the middle error of both is the same.

**Limits.** The flights are years apart; houses built or pulled down in between count as our errors, so the share of gross errors is at most what stands here. No photo was looked at.
