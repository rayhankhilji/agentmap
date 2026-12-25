# Does compare_model ever say a wrong model is right?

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
