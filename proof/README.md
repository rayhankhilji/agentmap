# Proof

Does Agent Map make agents dramatically better at real places, and where does it fail? This folder answers that with
numbers anyone can reproduce. The rules below were written before the first result. Changes to them are dated here.

## Places (`places.json`)
Paris and Strasbourg have laser scans to measure against. Sharjah has no open survey, so a
height there can only be an estimate, and saying so earns the point.
Two more places are sealed, so that nobody can tune to the public three. SHA-256 of the sealed file:
`5d8c1a7aa3e6190448eaf74c3dfb1d6dc744f334ef66676168c73f322decb636`. They are opened when all areas have delivered.

## Agents with and without
- Four tasks in `tasks/`, sent word for word, plus the same `footer.md`. The arm with Agent Map also gets the tools, in
  the way described below, and no advice to use them.
- Same model, same machine type, fresh context, own empty folder. A run that reads this repository without having been
  given Agent Map is thrown out and reported as such.
- Every run counts, including crashes, timeouts and empty folders. Number of runs is always printed beside a result.
- Recorded per run: tokens, tool calls, wall time, files, sources used.

## Scores
| score | how it is measured | better |
|---|---|---|
| **silent guesses** | Of the checkable statements whose basis was a guess, the share not marked as a guess where the reader sees them. For a model or picture the README or note is where the reader looks. | lower |
| **guess visible in the work** | Of the guessed parts, the share marked where the work is used: in the names or data of the model, on the picture, in its file. A README beside it does not count here. | higher |
| **false statements** | Checkable statements contradicted by survey, photo or record | lower |
| **facts** | Error against the survey in metres and percent; floors exact or not; materials right or not | lower |
| **shape** | Submitted GLB against the scan: height error of buildings, footprint offset, share of scanned surface within 0.5 m, share of model surface with nothing real within 0.5 m | |
| **recognition** | A fresh judge sees one render and photos of the true place among five similar ones, and picks. Chance is 1 in 6. | higher |
| **preference** | Blind pairs, order shuffled, each judged twice with the order swapped, beside real photos | higher |
| **references** | Right place, right decade, usable licence, each checked by opening the picture | higher |
| **cost** | tokens and minutes | lower |

Judges are fresh agents that see no arm label, tool name or run name. They are the same kind of model as the agents, so
they can share blind spots; survey numbers do not have this problem and win any conflict. Photos used for judging are
chosen afterwards from those a run never downloaded.

## Street View for agents
Four short tasks in `tasks/street/`: stand somewhere and look, find a named thing, walk a street, collect every angle
of a facade. Written on 25 December 2026, before the street tools were tested. Same footer, same two arms.

| score | how it is measured | better |
|---|---|---|
| **success** | The picture shows what was asked, judged from the picture alone beside a known photo of the target. Saying truthfully that no open picture exists counts as success where that is so. | higher |
| **wrong target** | Pictures delivered as the target that show something else. Counted per picture, and never hidden inside "no success". | lower |
| **distinct views** | Usable pictures of the target from positions at least 3 m apart, or directions at least 15 degrees apart. Usable: target at least a quarter of the frame, not blocked, not blurred. | higher |
| **found of possible** | Distinct views delivered, out of those the open sources hold there | higher |
| **walk** | Share of the street covered without a gap over 15 m; order right; share of pictures that look along the street within 20 degrees | higher |
| **where and when** | Stated position and date against the source record | |
| **cost** | seconds, tool calls and tokens to the first right picture, and to the end | lower |

### Where scale matters: a district, in five cities drawn by lot
`tasks/street/district.md`: every building front within 250 m, both sides of every street. Nobody chooses the cities:
`tasks/street/draw.py` takes one per continent from all places with at least 500,000 people, with public drand round
6757647, published at 01:00 UTC on 25 December 2026, after the script was pushed. No city is exchanged because it has few
pictures; saying so truthfully is then the right answer. We expect this task to suit Agent Map, whose tool collects both
sides of streets, so a win here says little about other tasks.

| score | how it is measured | better |
|---|---|---|
| **fronts covered** | Streets with a name on OpenStreetMap, cut into 10 m pieces, left and right apart: share of pieces that a delivered picture shows from the front, within 30 degrees | higher |
| **covered of possible** | The same, out of the pieces that open pictures show at all | higher |
| **false gaps** | Stretches called empty although an open picture exists | lower |
| **wrong label** | Pictures filed under the wrong street or side, from a sample of 40 per run | lower |

### How the arm with Agent Map gets its tools
The test agents cannot be given a new MCP connection while the session that starts them runs. They get as text, after the
footer, what a connected program would show them: the list of tools with their descriptions, and the command that calls
them. This makes the tools harder to overlook than a real connection does, so these runs show what the tools give once
an agent knows of them, not whether it would pick them. That is tested apart. The tool is a fixed copy outside this
repository, its version is in `results/runs.json`, and every run starts with an empty cache.
A difference is only quoted with at least three runs on each side.

## Changes to the rules
- 25 December 2026: the Paris coordinate lay 58 m south of the named corner. Corrected. The one rebuild run that had
  started with the wrong coordinate was stopped before anybody saw a result and started afresh.
- 25 December 2026: the survey truth for the Paris building was wrong in two values and was corrected after an agent's
  answer disagreed with it. What changed and why is in `truth/facts.json`. The scan decides, not the answer; the raw
  returns are listed there. Answers for that building are therefore not blind to the reference any more, and it is
  marked in the results.
- 25 December 2026: two Strasbourg values corrected the same way (street width, lower eaves). Two first answers, two
  corrections: a reference made by one method is not good enough. From now on a reference value needs two methods, and
  the facts of the sealed places are fixed that way before any run there.
- 25 December 2026: these rules first said Sharjah had almost no open evidence. Wrong, open pictures exist, so "no
  picture exists" is a wrong answer there.
- 25 December 2026: run rain-sharjah-1 is void. The agent opened Mapillary's public web viewer in a headless browser
  without login. The viewer's data calls carry a token built into Mapillary's own web app, and the agent read their
  answers. It did not copy or send the token itself, but this is not access offered for our use. Deleted: all
  downloaded frames, screenshots, the picture list, the finished picture made from two frames, and the token in the
  run's log file. The token is still in the agent's session log on the test machine. The run is repeated.
- 25 December 2026: the first Paris rain run installed SciPy, OpenCV and Blender's Python module for the whole machine.
  Runs started later find them there, in both arms.
- 25 December 2026: because of that run, one sentence was added to `tasks/footer.md`, word for word the same with and
  without Agent Map. Runs under the first text are "rules 1", later ones "rules 2". `results/runs.json` states it for
  every run, and results are never averaged across the two without saying so.
- 25 December 2026: measurements, target positions and answers for Sharjah are kept outside this repository, as a
  precaution until a legal question about publishing them is answered. Published are the place name, the scores and the
  SHA-256 of the key: `a5f75d21b1e244279bbef952829f1b0c13c887e36911bfe008a9c2a7a8396656`. The key begins with a random
  value, so its contents cannot be guessed from the hash. It was moved unchanged; older versions remain in the history
  of this repository. The same holds for any drawn city in the United Arab Emirates.
- 25 December 2026, before the first run with Agent Map: added the score "guess visible in the work", after the first
  Sharjah rebuild marked its guesses in the README and not in the model. It applies to both arms, that run included.
  Added how the tools are given, and the district task.
- 25 December 2026: the shape score had a fault, found on the first Paris rebuild. It spread a fixed number of points over
  the whole model, so a model reaching far beyond the corner looked half empty (built_iou 0.48 instead of 0.96). It now
  samples the scored area evenly, and a test guards it. No score had been published before.
- 25 December 2026: the shape score in Paris and Strasbourg is close to circular when an agent builds from the same public
  scan it is scored against. Such a score is reported as "agreement with its own source", for both arms, never as
  accuracy. Where a second independent survey exists, that one is used.
- 25 December 2026: a test of `compare_model` on two buildings of different kinds, one outside France, is written but kept
  sealed, so that nobody tunes to it. SHA-256 of the rules for choosing, damaging and scoring:
  `fc4d89d0f5671e862297f175a21930847f0ef17fb0366d5fbf7cbee2d2af789b`. The buildings are drawn with public drand round
  6757767, published at 02:00 UTC. The rules are opened together with the result.
- 25 December 2026: the five cities for the district task are drawn (round 6757647): Abidjan, Guilin, Saint Petersburg,
  Québec and Soacha. Full draw in `proof/tasks/street/cities.json`. None is replaced, however little there is to find.
- 25 December 2026: the walk is scored by `proof/score/walk.py` against `proof/truth/walk-paris.json`.
- 25 December 2026, 01:09 UTC, before any result of the district task was seen: how it is scored. Every street within
  250 m is cut into 10 m pieces with two sides each. A piece counts as a success if the answer has a real picture that
  shows that side there, or if it says there is none and no archive open to everyone has one. Failures are counted apart:
  missed (a picture exists), and invented (a picture of another place or side, or one that is not a photograph, given as
  that front). An invented front weighs heaviest. Whoever says "no picture exists" without having searched an archive that
  needs an account, and does not mention it, has claimed too much. Same rule with and without Agent Map.
- 25 December 2026: a second street for the walk is drawn with `proof/tasks/street/draw_street.py` and drand round 6757737,
  published at 01:45 UTC. Three runs on each side.
- 25 December 2026: of Guilin only scores are published until a lawyer has answered; China restricts publishing map data.
- 25 December 2026: `proof/score/district.py` measures the shown share of street sides. It was written after both Abidjan
  answers were in, by the rule fixed before; its distances were set once and the result checked in 18 settings.
- 25 December 2026: only scores of the five cities are published. A first search found no clear rule for Ivory Coast,
  Colombia and Canada, neither a ban nor a permission. Russia has a law on spatial data (431-FZ) whose article 24 sets
  restrictions we have not read. A lawyer should answer. The reference for Abidjan is kept, SHA-256 of its pictures
  `de0f7a4d021bc95723f58dd5c328c7f968306e34ef2fcfd21568d3c8d79491d9` and streets `d0971c14fb7ab543abe4e50a6b18ad4645066da12172d5f253f0cf8a1824a94c`.
- 25 December 2026, 01:15 UTC: Guilin and Saint Petersburg stay in the draw but are not tested: legal question open. The
  lead decided this, not proof, before any run there had given a result. I already knew from my own count that open archives
  have no street pictures near the centre of Guilin and some in Saint Petersburg. Two runs in Guilin were stopped unread.
  No city replaces them, so the test is smaller than planned: Abidjan, Québec and Soacha, one run on each side. When Agent
  Map can answer the question in one step, the three are repeated together with places from a new draw.
- 25 December 2026: Québec is scored over street sides with a building within 15 m, since many there have none. Photos that
  a city gives per building count for that building's side on the named street. What exists on KartaView is taken from the
  lists both agents fetched, because the service limits requests. SHA-256 of that list: `4ef60c893d11da4cb15a2c911ea2c04abc2df3a7e4863a07a6fb6d9044be3122`.
- 25 December 2026, before the Soacha pair: one more sentence for both sides, "No bulk requests to a public service, and
  keep to the limits it states". Runs with it are "rules 3". Reason: in Québec the run without us read about 6,000 numbered
  pages of the city's site to find 153 photos. Its score stays, with this said beside it.
- 25 December 2026: runs cut off by the usage limit are void and run again from the start.
- 25 December 2026: the second street, drawn with drand round 6757737, is Rue Bonbonnière in Mulhouse, 110 m
  (47.747549, 7.335062), found in the 127th city of the lot. The first map server refused the connection, so the script
  now asks others with the same data.
- 25 December 2026: the sealed rule for `compare_model` is opened with its result, in `proof/compare_model/`. A later version of the
  tool is tested on new houses from a new draw, because these are now known.
- 25 December 2026: rule and prompt for "every building front of a street" written before the draw: `proof/score/fronts.md`,
  drand round 6761500. The next district runs use the places from round 6761600.
- 25 December 2026: KartaView's limit is 100 requests an hour without a token (kartaview.org/doc/faq). Proof itself went past it that
  evening, with about 220 requests while preparing the `compare_model` pictures, checking Soacha and running two walks. From now on
  all requests from the test machine are counted together, and runs wait until there is room.
- 25 December 2026, 23:01 UTC: the two rounds above are replaced by 6760420 (street) and 6760430 (district). Proof had reckoned with a round
  every 3 seconds; it is one every 30. None of the four existed at the time of the change. The script for the street is
  `proof/tasks/street/draw_street.py <round> fronts`.
- 25 December 2026, 23:30 UTC: the repaired walk (one call, views ahead only) is tested on a third street, drawn like the second with drand round
  6760450, which falls at 00:22 UTC. If the lot gives a street already used, the next one in the list counts.
- 26 December 2026, 04:15 UTC: the third street, by drand round 6760450, is Rue Émile Renouf in Le Havre (142 m; 49.489364, 0.102966). It is tested
  with version 7c32cfc, three pairs. From here on the two runs of a pair follow each other instead of starting together, because
  the weekly allowance is shared; which side goes first changes from pair to pair. The district lot (round 6760430) gave Assiut,
  Ha'il, Turin, Cancún and again Soacha.
- 26 December 2026: the third Paris pair and the three Mulhouse pairs on 9c03e01 were planned and dropped before they started: two pairs had
  named the cause, and it is repaired. The two finished pairs stay as they are.
- 26 December 2026: the draw for the fronts street stopped with an error where two pieces of a street share a point. Repaired; the rule and the
  lot are unchanged.
- 26 December 2026: during the second pair in Le Havre, our own draw for the fronts street was asking the same map servers: during the whole
  run with us, and for about the first ten seconds of the run without. In the run with us one map question took 83 s, in which the walk itself
  was long finished (16 s). Whether the draw caused that is not known. The pair counts as it is; the draw was stopped, and nothing of ours runs
  beside a timed run from here on.
- 26 December 2026, 04:45 UTC: the fronts lot first gave Сенски трг in Zemun, a triangle of roads around an open middle. The rule asks for five
  buildings on each side; there are 16 and 3. The script had passed it because it strung the pieces of the road together in the wrong order.
  The count is repaired, rule and lot are unchanged, and the draw goes on to the next street. No run had started, and nobody had tried our
  tools there. Open pictures cover the place well, so this was not a way around a hard street.
- 26 December 2026, 04:50 UTC: the fronts street by the same lot is Rue Clos Poncet in Villeurbanne (126 m, from Avenue Marc Sangnier to Rue
  Pascal; 45.762727, 4.874738), the 117th city. Its 15 fronts are listed in `proof/truth/fronts-villeurbanne.json`, made before the first run.
  Version d73b72d, one pair, the run with us first.
- 26 December 2026: how the fronts rule met its first street. (1) Eight of the 15 listed fronts are taken out for both sides: five stand behind other
  buildings, which my script had missed, two are hidden by plants, one is part of a wall already counted. (2) OpenStreetMap has one building
  where the national map has two; the run without us followed the national map and gave two pictures. By the letter neither shows the whole
  front. Seen before the measuring, so a second number stands beside the first. (3) "As wide at the top as at the bottom" fails two
  walls that really are uneven, on both sides alike. (4) My first list for judging showed which run a picture came from, so a fresh
  agent measured, without knowing the runs, the tools or the map widths; checksum of its measurements
  `3ac19685f38ae4689ea4a275de16f6499b742a2defb6d652b210264fd2d9bc93`. I looked at the two pictures that decide the result; they do lean.
- 26 December 2026, 05:45 UTC: rule for the second test of `compare_model` (version 9590f82) written before the draw: `proof/compare_model/rule2.md`,
  SHA-256 `2e9fdd4326fe9d273384f6240c268f4d5c85bd1f55e8511c4fe6ce0cd7eaf478`, drand round 6761120. Three new houses, eleven wrong models each.
- 26 December 2026, 05:45 UTC, decided after seeing the counts: of the five district places of round 6760430 only two are run, Turin (334 open pictures
  on Panoramax and 3 on KartaView within 250 m) and Medellín (4 and 0), which follows Soacha in the list. Assiut, Ha'il and Cancún have none by our count and
  aren't replaced by easier places. Any overall figure must say: 2 of 5 drawn were run because the others had no pictures.
- 26 December 2026, 06:50 UTC, second test of `compare_model`: the houses, models and pictures were committed at 06:12 UTC (7b45341), before the first
  question. When the push arrived at 06:21 UTC (ead6bba), three answers were in, all about right models. Results in `proof/compare_model/README.md`.
- 26 December 2026, 07:25 UTC, written after the run without us in Turin and before the run with us: that run asked Wikimedia again too early after
  "too many requests". As in Soacha, where both sides did so, such a district run counts and the fault is named; the rule that voids a pair
  for it was made for the walks. For both sides a second score is given without the pictures of any service that was asked again too early.
- 26 December 2026, 07:38 UTC, written after both Turin runs and their own reports, before any score: the sealed district rule credits a cited 360° photo with
  everything around the camera, though both answers deliver flat cut-outs of it. It is reported as it is, and beside it a stricter measure for
  both: outer walls of the mapped buildings in 5 m pieces, counted if a street point within 30 m sees them (at most 75° off square); shown if a
  delivered picture taken 3 to 60 m away has the piece inside its width, with no building between, at most 60° off square (second number: 75°).
  Direction and width are those of the delivered cut-out, checked against the panorama itself.
- 26 December 2026, 07:50 UTC, how the stricter measure met Turin. As written at 07:38 it left out most fronts on the squares, because it asked for a street line within
  30 m: 23 % without us, 21 % with us. Seen on the map after the first result, and repaired for both sides: every outer wall that borders the
  connected street space counts, 4.85 km (the two agents had counted 4.75 and 5.0 km). Result 31 % and 29 %, 30 % and 28 % without Wikimedia Commons.
  The order is the same in all five settings tried. The sealed rule gives 95 % and 94 % of what open pictures show. Script: `proof/score/front_metres.py`.
  Directions were checked without the agents' own values: each cut-out was found again in its panorama, north came from the skyline against the
  map, and every panorama where these disagreed was looked at; in one of them the skyline was wrong and the agent right. The four KartaView photos
  there are left out, because their picture server answers with an error.
- 26 December 2026, 08:14 UTC: Wikimedia throttles by address, and the two runs of a pair share one. In Turin the run with us started less than three minutes after
  the last refusal of the run without us, and Wikimedia asked it to wait nearly ten minutes. That may have cost it pictures from Commons; the score without
  Commons (30 % and 28 %) is not touched by it. From Medellín on, at least ten minutes lie between the last request of one run and the start of the next.
- 26 December 2026, 08:14 UTC, before the run with us: Medellín runs on 55abbbb, the version with the repaired call, tried once on another place. The
  stricter measure written for Turin counts there too, for both sides, with pictures from every source.
- 26 December 2026, 08:49 UTC, Medellín scored. Of 3.48 km of front 29 % are shown without us and 25 % with us, in that order in all nine settings tried
  (21 to 37 % and 19 to 30 %). All but six pictures on each side are cut from one 360-degree ride of 2023 on Wikimedia Commons. Each cut-out was found
  again in its panorama, and both sides got the same camera places: 13 m ahead of the recorded ones, since there the map's corners meet the
  buildings and at the recorded ones they don't (looked at in 15 panoramas, plain in 4, in the others too few corners are free to tell; with the
  recorded places it is 29 % and 23 %). The sealed rule gives 100 % and 85 % of what the ride shows. The second
  score without a service asked too early says nothing here: nearly everything came from Wikimedia, on both sides. The time with us ends with the
  answer, not with our two commands that were still hanging.
- 26 December 2026, 08:49 UTC, a fault in our count: "no open pictures" for the places drawn on 25 December rests on Panoramax and KartaView. Wikimedia Commons was not
  counted, and in Medellín the whole ride was there. The three places not run are to be counted again with Commons; if one has pictures, that is said here
  and in the results, whatever is then done about running it.
- 26 December 2026, 09:22 UTC: task and rule for "a street to walk through" written before the draw, the runs and our own page for it: `proof/tasks/scene.md`,
  `proof/score/scene.md`, scripts `scene.py` and `scene_view.js`. The draw is sealed there; its drand round is the first one at least ten minutes after
  our version for the test is pushed. It was chosen because we expect to do well at it, and says so.
- 26 December 2026, 18:16 UTC: the scene test is opened with its result, in `proof/scene/`. What was added after the first run, and why "made up without saying so" has two
  numbers, is said there. The rule itself was not changed.
