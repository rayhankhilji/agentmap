# Can compare_model be trusted to say a model is right?

**Second test, 26 December 2026, version 9590f82: it no longer calls a wrong model right, but it calls no right model right either.** Three new houses
drawn by lot, one right model and up to eleven wrong ones each, one question each with four street pictures. Houses, models and pictures were
committed before the first question and public before the first answer about a wrong model (`rule2.md`, `picks2.md`, `build2.py`); all answers are in `results2.json`.

| | agrees | contradicts | cannot tell |
|---|---|---|---|
| right model (3) | **0** | **1, a false alarm** | 2 |
| wrong model (26) | **0** | 14 | 12 |
| 8 % larger as a whole or moved 3 m, which the camera can hide (6) | 0 | 1 | 5 |

| model | C, Lyon, 21 bays | D, Lyon, 9 bays | E, Amsterdam, 1725 |
|---|---|---|---|
| right | cannot tell | cannot tell | contradicts |
| one bay to the right | **cannot tell** | contradicts | contradicts |
| one bay to the left | **cannot tell** | contradicts | contradicts* |
| half a bay aside | contradicts | cannot tell | cannot tell |
| floor added | contradicts | contradicts | contradicts* |
| floor removed | contradicts | cannot tell | cannot tell |
| bay removed | contradicts | contradicts | cannot tell |
| mirrored | cannot tell | cannot tell | symmetric, left out |
| heights 8 % larger | contradicts | cannot tell | cannot tell |
| another house | contradicts | contradicts | cannot tell |
| whole model 8 % larger | cannot tell | cannot tell | contradicts* |
| moved 3 m | cannot tell | cannot tell | cannot tell |

- \* The only reason given is "the photo has clear lines where the model is plain", the same reason that wrongly condemns the right model of E.
  There the lines are goods and lettering in a shop window; the camera was found and the miss was 5 cm. So these three say nothing about the model.
  That leaves 12 of 26 wrong models contradicted for a reason that holds.
- **After the repair** (Forge, 7a3845e; repeated on bb1d177, 26 December, 09:04 UTC, house E only, same models and pictures): lines on the ground floor no longer
  count as an objection. The right model gets "cannot tell" instead of the false alarm. The three starred answers became "cannot tell" too, so of E's
  ten wrong models one is contradicted, before it was four. Nothing got "agrees". This shows that the cause is gone, not how it does on houses it has not
  seen: Forge knew this house. C and D were not repeated.
- On C the right model and the one with all windows one bay aside get the same answer. The tool found the camera in all four pictures of the right model,
  with a miss of 6 to 8 cm, and still could not tell.
- No reason names the change ("one floor too many"). They list rows of the model without a match in the photo.
- One single photo spoke for a model without any objection, and that model was wrong: D moved by 3 m, which the camera hides.
- An answer took 2.6 to 5.7 minutes, three at a time on four cores, for some minutes beside our own test suite.
- Weak points: three houses. The pictures follow a fixed rule and stand 3 to 10 m from the wall, some far to the side; an agent that picks wide pictures by
  hand may get more answers. The right models are plain: no glazing bars, no shop fittings, one wall colour. They were checked on a picture outside the test
  to about 10 cm, by eye.

# First test: does compare_model ever say a wrong model is right?

**Yes.** This is a small test: two houses drawn by lot, for each one right model and nine wrong ones, compared once with the same street pictures
(25 December 2026, version 1095f2a). Of 63 answers about wrong models, 15 passed, 9 named an error, 39 were refusals.
The rule was written and sealed before the draw: `rule.md`, SHA-256 in `proof/README.md`. `picks.md` lists the houses passed over.

"pass": camera accepted, every part within 30 cm, no warning. "off": some part more than 30 cm away. "refused": no camera found.

| model | Lyon, 4 pictures | Amsterdam, 3 pictures |
|---|---|---|
| right | 2 pass, 2 off | 2 pass, 1 refused |
| windows one bay aside | 2 pass, 2 off | 1 pass, 2 refused |
| windows half a bay aside | 2 pass, 1 off, 1 refused | 3 refused |
| one floor added | 2 pass, 1 off, 1 refused | 3 refused |
| one bay removed | 4 refused | 3 refused |
| mirrored | 1 pass, 3 off | 1 pass, 2 refused |
| heights 8 % larger | 1 pass, 3 refused | 3 refused |
| whole model 8 % larger | 2 pass, 2 off | 3 refused |
| the other house | 4 refused | 3 refused |
| moved 3 m along the street | 3 pass, 1 refused | 3 refused |

- Worst case: a house with six rows of windows instead of five passed in two of four pictures, with an overall miss of 8 cm.
  Windows half a bay aside (1.4 m) passed twice: the camera moved sideways until the rows fitted.
- The only trace there is `contradicted`: 0.35 to 0.44 for windows or frames with the extra floor, up to 0.24 on the right model. The
  sealed rule did not count this number as a warning, because the tool does not call it one.
- The right model was found and rated at about 6 cm in six of seven pictures. Yet in two of them the tool calls the shop
  openings 38 and 53 cm off, while its own `miss_cm` for them is 20 and 24: false alarms by the rule. One picture was refused.
- "8 % larger" and "3 m along" can be hidden by the camera in principle; the tool's own description says so.
- Weak points of this test: two houses only; the Lyon front is almost symmetric, so its mirrored model is only slightly wrong;
  a traffic mirror hides one window in one Amsterdam picture; that house's right model was measured on one of its three
  test pictures. The right models were checked on other pictures: nearly all windows within about 15 cm.

Rebuild the models: `uv run python proof/compare_model/build.py <folder>`. All answers: `results.json`.
