# How "every building front of a street" is scored

Written on 25 December 2026, before the street was drawn and before any run. Prompt: `proof/tasks/street/fronts.md`.
The street comes from drand round 6761500, the places for the next district runs from round 6761600; neither existed yet.

**The street.** As in `draw_street.py`, with three changes: pictures from any camera count, not only 360 degrees, with one within
15 m of every 10 m of street; at least five buildings on each side; Mulhouse is left out too. This favours places that
have open pictures. The result says nothing about places without them.

**The list of fronts.** Every building outline (OpenStreetMap, or the national map where OpenStreetMap has none) with at least 3 m of
wall that faces the street, within 20 m of its middle line and turned at most 30 degrees from it. One front per outline. Where a second
map or a laser scan exists, the widths are checked against it; fronts whose two widths differ by more than 5 % aren't
scored for scale. A front that no open picture shows is taken out of the list, for both sides.

**One picture passes** when all three hold:
1. Shown: at least 80 % of the width, from the ground to the eaves, is in the picture. Cars, trees and people in front don't matter.
2. Straight: wall edges and window rows are within 2 degrees of upright and level, and the front is as wide at the top as at
   the bottom, within 3 %.
3. To scale: its width in the picture, times the scale given for the file, is within 5 % of the map's width, or within 0.3 m. No scale
   given means not passed.

**Main number:** share of the street's front length with a picture that passes all three. The three are also given one by one.

**Counted as wrong, on its own line:** a picture assigned to a building it doesn't show; a scale more than 10 % off without a warning;
picture content that was invented; a building called missing although its picture was delivered.
Named as missing with a true reason: counted on its own line, neither passed nor wrong.

**Judging.** The files of both runs are mixed and renamed, then measured without knowing which run they come from. Files that give
away their run by their look are listed. Time, tokens and tool calls come from the logs. For the run with Agent Map we also list
every piece of its own code that did work a tool should have done.

A run cut off by a usage limit is void on both sides. Nothing here is changed after the first run starts; a mistake in the rule is
reported beside the result.
