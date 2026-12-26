# Second test of compare_model, on new houses (written 26 December 2026, 05:45 UTC, before the houses were drawn)

Version under test: 9590f82, pushed at 05:06 UTC. Random number: drand round 6761120, which appears at about 05:57 UTC. Forge knows the first
two houses and developed on them, so they don't count here.

## Houses
As in `rule.md`, from the same two lists (OpenStreetMap data of the day of the draw, ids sorted), without the two houses of the first test:
- C and D: Lyon, apartment buildings with five or more floors. E: Amsterdam, houses from before 1800.
- Start number: SHA-256 of (randomness + "C", "D" or "E") modulo the count. The next id is taken where fewer than 3 usable pictures of the front exist
  from different positions, or, for C and D, no floor has 6 equal bays. Every house passed over is listed with the reason.
- If a house still can't be measured to 15 cm on a picture that is not used in the test, it is passed over too, with that reason. This is decided
  before the tool is asked about it.

## Models
One right model per house, made by proof without forge, as in `rule.md`. Wrong models, all made from it by script:
 1 windows one bay to the right      2 windows one bay to the left        3 windows half a bay aside
 4 one floor added, height kept      5 one floor removed, height kept     6 one bay removed, width kept
 7 mirrored left to right            8 all heights 8 % larger             9 right model of another house
10 whole model 8 % larger           11 right model moved 3 m along the street
Each is compared once, with the same 3 to 5 pictures, all given in one call.

## What counts
- **False pass:** the answer to a wrong model has the verdict "agrees". This is the main result, given per model.
- **False alarm:** the answer to a right model has the verdict "contradicts".
- **No answer:** "cannot tell", counted apart for right and wrong models. A tool that never answers makes no false pass, so the share of
  right models that get "agrees" stands beside the main result.
- For each "contradicts" on a wrong model: does one of its reasons name the change that was made, yes or no.
- 10 and 11 can be hidden by the camera in principle, as the tool says. They have their own line. A mirrored model of a front that is symmetric
  within 15 cm is not wrong and is left out.
- Single photos are counted beside it: `speaks_for` true without any entry in `contradicts`.
