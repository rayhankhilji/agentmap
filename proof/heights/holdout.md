# Holdout for heights and their stated error
Written 26 December 2026, 11:14 UTC, before the draw. The next version of the heights is scored here **once**, on places nobody has seen.

**Where.** Three squares of 700 m in three cities, not in the city used so far, each covered by two open flights. The country, the frame and the draw are sealed: SHA-256
`29a817edc316a7952d0b08b7c1771233b9626dec55252e4c9a5267c98d3726aa`, opened with the result. Ground, who owns the heights, names a commit when it is final. The first drand round at
least ten minutes after that commit is pushed decides. The draw was tried with an old round; its three places are left out.

**Scored** by `score.py`, all three squares together, for heights labelled "measured":
1. *Ordinary error:* share within one stated error, by the kinder of two readings of the roof (90 or 95 % of the points). Under 60 %: too small. Over 78 %: too wide. Between: right.
2. *Gross errors:* share over 3 m off (95 %) although the stated error is under 1.5 m. At most 2 %: warned of. More: not warned of. If the tool marks houses at risk in another way,
   that mark counts as a warning, provided it is named here before the draw. The share of houses with a warning is given too: warning of everything is no warning.
3. Middle error and share within 1.5 m, beside ff32b21 on the same squares.

**Known before.** ff32b21 on the trial places: ordinary error right (69 %), gross errors 4.8 %, not warned of. The limits above were set after seeing that, and before any later version was scored.
Houses built or pulled down between the flights count as errors, for every version alike. If a square turns out to have fewer than 50 buildings to compare, that is reported, not replaced.
