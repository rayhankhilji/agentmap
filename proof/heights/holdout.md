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

**Named before the draw** (26 December, 11:28 UTC). The version is 3f1017b. A house at risk has a stated error of at least 1.5 m and the words "small, with several levels or against a taller
house: 1 in 5 such heights is over 1.5 m off". Its maker had read limit 2 above before choosing 1.5 m and says so; so the share of gross errors is also given with limits of 1 and 2 m, and
the "1 in 5" is checked. Whether more than 15 % of the heights carry the warning is reported as "too many warned".

## Opened: the result (11:59 UTC)
The draw is `draw_holdout.py.txt`, round 6761820, named before it existed. The ten minutes were counted from our own push of the paragraph above, not from the push of 3f1017b, which came earlier.
Drawn: Aurora, Boston and Costa Mesa in the United States. Older flights 2008, 2015, 2011; ours 2018, 2021, 2018. Trial places: Glendale, Lancaster, Albany.

| three squares together | ff32b21 | 3f1017b |
|---|---|---|
| buildings / labelled "measured" | 1,234 / 1,168 | 1,234 / 1,168 |
| middle error, within 1.5 m | 0.10 m, 86 % | 0.10 m, 86 % |
| within one stated error (kinder reading) | 62 %: right | 65 %: right |
| within two | 81 % | 82 % |
| over 3 m off with a stated error under 1.5 m | 7.8 % | **6.0 %: not warned of** |
| the same with a limit of 1 m / 2 m | 6.9 / 8.0 % | 5.4 / 8.0 % |
| with a warning | 2.6 % | 9.3 % |

**By the rule: ordinary error right, gross errors not warned of.** Single squares: Aurora and Costa Mesa like the whole; Boston is clearly worse (75 heights, 40 % within one, middle error 0.74 m).

**Looked into afterwards, so no part of the verdict.** The 70 gross errors were compared with the raw points of the newer flight, the one our heights come from:
in 58 our height fits the newer flight and the older flight shows something else, so the house, a tree or the older survey differs, not our reading. In 8 the two flights agree and we are
wrong. In 4 nothing fits. Among the 931 houses on which both flights agree within 0.5 m, 0.6 % (6) are over 3 m off without a warning, and 75 / 93 % lie within one and two stated errors.
So the limit of 2 % was badly set by us: with flights six to ten years apart no tool could have met it. The 0.6 % is the fairer number, but it leaves out
houses that are hard to read, because there the flights agree less often.

**The new mark didn't help here:** 6 unwarned gross errors among those 931 before it and 6 after. The 8 real ones are larger houses (70 to 722 m2), most of them given 3 to 10 m too much, while
the mark looks for houses under 100 m2. Its sentence "1 in 5 is over 1.5 m off" fits: 7 of 35.
