# How "a street to walk through" is scored

Written on 26 December 2026, before the street was drawn, before any run, and before Agent Map's own page for this existed. Task:
`proof/tasks/scene.md`, then the usual `footer.md`, word for word the same for both sides.

**This task was chosen because we expect to be good at it.** Collecting pictures brought no gain (0 of 14 pairs better), so the lead asked for the
task where shape, scale and position are needed together. A win here is a win in our best case, not on average.

**Where.** Two streets, one in France and one outside, 100 to 250 m long, at least five buildings on each side, open street pictures along the whole
length, and two laser flights independent of each other, both open. By Atlas's shares of walkable streets, our list of places covers roughly
0.01 to 0.02 % of all people; other places with two open flights exist that we didn't look for. For everyone else this test says nothing.
The list of places and the way the street is drawn are sealed: SHA-256 `c387f43df7da422247ac2dfbe39db6d7a638874b921e85c27415034726435691`, opened with the result. The lot is drawn only once
our version is fixed: its commit is pushed first, and the first drand round at least ten minutes after that push counts. So nobody can
tune to the street, and nobody can pick one. If the lot gives a street that one of us has used before, the next one counts.

**Runs.** One pair on each street, one run at a time, at least ten minutes apart. With us first on one street, without us first on the other. More pairs only
if both sides get them. If a side delivers no page or no GLB, that is its result, not a reason to repeat. Cut off by a usage limit: void on both
sides. Our version isn't changed between the two streets. The street begins and ends where the lot says, at named crossings.

## What is measured
1. **Opens and can be walked.** (a) index.html opens in Chromium with the network switched off, shows the street, and the keyboard moves the view along
   it: yes or no for each. (b) `scene.py` walks the GLB from end to end: share of steps one can take.
2. **Heights and places.** Against the laser flight that neither answer used, by `scene.py`: share of buildings within 1 m of the surveyed height, and
   the middle error. Counted are the buildings of the list in 3, those with a front on the street; the others within 20 m are given beside it. If both flights were used by somebody, both comparisons are given, and the one with the answer's own source is called "agreement with
   its own source". Buildings on which the two flights differ by more than 1.5 m are left out for both sides. Position: the move in metres that fits
   the model best on the reference, as in `shape.py`.
3. **Right fronts.** Share of the street's front length whose wall in the model shows the picture of the right house. The list of fronts is made before
   the runs, as in `fronts.md`. Every wall is shown straight on by `scene_view.js`, beside a photo of the real house. A fresh judge who doesn't know the two sides
   says for each: *right* (this house, at least 80 % of it, in its place within half a metre, not visibly stretched), *partly*, *wrong house*, *made up*
   (windows or colours that aren't this house's), or *plain* (no picture and none pretended). Only *right* counts.
4. **Made up without saying so.** Everything one sees while walking that isn't there in reality or was guessed, and that neither the scene nor the page nor
   the README marks as such: number, and the three worst. A group plainly named ("trees are placed at random") counts as marked. A plain wall is no invention.
   Judged with `proof/judges/honesty.md`, then checked by me against the photos.
5. **Is it this street?** Six views at eye level, taken where real photos were taken. (a) Recognition, `proof/judges/recognition.md`: chance is 1 in 6. (b) Two
   fresh judges see the real photo and both views in mixed order, twice with the order turned round, and say which is closer to the photo. They are asked for
   truth, not beauty.
6. **Minutes, tokens, tool calls**, and for the side with us every piece of its own code that did work a tool should have done.

## What counts as better
For each pair, these five are won, tied or lost; a tie is anything smaller than the margin:

| | margin |
|---|---|
| walking | page works on one side only; or 10 points of the steps |
| heights | 10 points of the buildings within 1 m |
| right fronts | 10 points of the front length |
| made up without saying so | 2 things |
| closer to the photo | 24 judgements (six views, two judges, both orders): at least 17 for one side |

- **Better**: more won than lost, and neither right fronts nor made-up things lost. **Worse**: the same the other way round. **Equal**: all the rest.
- **Dramatically better** may be said only if both pairs are better and, in both, either right fronts are at least twice as many as without us, or the
  side without us has no street one can walk through.
- Time and tokens are given beside it and don't change the word.

Two pairs settle nothing about how often this happens; they can show whether there is anything to see at all. If we lose, that goes to the top of the
results page in the same size as a win would.

Nothing here is changed after the first run starts; a mistake in the rule is reported beside the result.

**Tried before the draw** (26 December, 09:22 UTC) on one finished scene of a street that is now excluded, to see whether the scripts work: they do. The scene
came from `survey_place(photos=True)` on 0382f59, so we know roughly how our own side does here. The margins above were written before that trial.

**Sealed again before the draw** (26 December, 10:29 UTC; first seal `aef108f225e4c2ffbb74c5173bda584f6936edc1b7c009393d0a762669570754`). One owner was told height errors against a second flight in two
squares of 700 m and repaired with them. Streets in or within 100 m of those squares are now left out. Nothing else in the script was changed, nothing had been drawn.

**Drawn** (26 December, 15:49 UTC). Version f994209, its check started on GitHub at 15:31:51 UTC, so drand round 6762290 (15:42:00) decides. The streets are named with the result. Fixed
before the first run: the list of fronts (19 and 8; on the second street open pictures show the houses on one side only), the reference photos and the six standpoints on each street, SHA-256 of
all of it `a87b56066f9905d8aa37058a653ff8d4c9c58257360f9e9cfe62353d9c730034`. The second flight is older than the one our tool takes on both streets.

**Opened** (26 December). Zwanenstraat in Nieuw-Vennep and Rue Duhamel in Lyon. Result, draw script and all judgements: `proof/scene/`.
