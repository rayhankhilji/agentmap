"""Write proof/RESULTS.md from the ledger, so that the page never says anything the ledger does not.

uv run python proof/score/page.py
"""

import json
from collections import Counter
from pathlib import Path

PROOF = Path(__file__).parents[1]
# task, runs without, runs with, what came out, what it does not show, quality with us
PAIRS = [
    (
        "Walk down a street in Paris, first version",
        ["walk-paris-1", "walk-paris-2", "walk-paris-3"],
        ["walk-paris-with-1", "walk-paris-with-2", "walk-paris-with-3"],
        "Worse: same pictures, more time.",
        "",
        "equal",
    ),
    (
        "The same walk, second version",
        ["walk-paris-4", "walk-paris-5"],
        ["walk-paris-with-7", "walk-paris-with-8"],
        "Worse: same pictures, more time. Our views looked 19 degrees up, both agents made them again.",
        "The third pair was dropped, because the cause was known and repaired.",
        "equal",
    ),
    (
        "Walk down a street drawn by lot, Le Havre",
        ["walk-lehavre-1", "walk-lehavre-2", "walk-lehavre-3"],
        ["walk-lehavre-with-1", "walk-lehavre-with-2", "walk-lehavre-with-3"],
        "Slightly better: same pictures, less time in two of three pairs. Our first picture faced the wrong way each time; the agents repaired it.",
        "One street, where open pictures are complete.",
        "equal",
    ),
    (
        "Every front of a street drawn by lot, Villeurbanne",
        ["fronts-1"],
        ["fronts-with-1"],
        "Worse pictures in half the time: 63 % of the front length right without us, 51 % with us (100 % and 54 % on a milder reading). "
        "The agent with us could not use our fronts and made its own.",
        "One pair. Measured blind.",
        "worse",
    ),
    (
        "Every front of a district, Abidjan",
        ["district-abidjan-1"],
        ["district-abidjan-with-1"],
        "Worse: 94 % of what open pictures show without us, at most 80 % with us, and slower.",
        "One pair.",
        "worse",
    ),
    (
        "Every front of a district, Québec",
        ["district-quebec-1"],
        ["district-quebec-with-1"],
        "Worse in total: 61 % without us, 41 % with us. From KartaView alone 35 % and 41 %.",
        "One pair. The run without us read about 6,000 numbered pages of the city's site, which our rules forbid our tools.",
        "worse",
    ),
    (
        "Every front of a district, Soacha",
        ["district-soacha-1"],
        ["district-soacha-with-1"],
        "Tie: no open street picture exists there, and both said so.",
        "One pair.",
        "equal",
    ),
    (
        "Every front of a district, Turin",
        ["district-turin-1"],
        ["district-turin-with-1"],
        "Near tie, slightly worse: 31 % of the front length shown without us, 29 % with us; the open 360-degree photos could show 34 %. Directions wrong by "
        "more than 25 degrees: 3 of 110 without us, 16 of 119 with us. Our call for this task crashed; the agent repaired it and then made its own cut-outs.",
        "One pair. The measure was written after the runs and repaired once, for both sides alike. Whether a front is hidden by trees or cars is not measured.",
        "worse",
    ),
    (
        "Every front of a district, Medellín",
        ["district-medellin-1"],
        ["district-medellin-with-1"],
        "Worse: 29 % of the front length shown without us, 25 % with us; the one open 360-degree ride there could show 31 %. Our street tools found no picture, and two "
        "of our calls never ended. Better with us: the agent noticed that the ride's recorded positions lag by 13 m and moved them; without us they were taken over.",
        "One pair. Both agents found the same ride on Wikimedia Commons, which our count of open pictures had missed. Both asked Wikimedia again too early.",
        "worse",
    ),
    (
        "A street to walk through, drawn by lot, Nieuw-Vennep",
        ["scene-nl-1"],
        ["scene-nl-with-1"],
        "Equal: both sides built a street one can walk through; closer to the photos 12 : 12 of 24 blind judgements, heights alike, on neither side a front that is right as a whole. "
        "Our fronts tool found 0 of 18 there, both agents made their own.",
        "One pair. Hedges hide the ground floors, so \"right fronts\" could not tell the two sides apart. Equal rests on my own check of what was made up; by the judges' "
        "raw count (15 things without us, 7 with us) it would be better with us. `proof/scene/README.md`.",
        "equal",
    ),
    (
        "A street to walk through, drawn by lot, Lyon",
        ["scene-fr-1"],
        ["scene-fr-with-1"],
        "Better by our rule, and only just: 19 of 19 houses within 1 m of the survey with us, 17 without, because of two courtyards nobody sees from the street. Right fronts 82 % on both sides. "
        "Closer to the photos: 8 of 24 with us, 16 without (17 would have won the item). And 15 minutes slower. Our own page had 0 of 13 fronts after 5 minutes; the agent built its own.",
        "One pair. Someone walking there would not call ours the better one.",
        "better",
    ),
]


def span(runs, key, form):
    values = sorted(r[key] for r in runs)
    return form(values[0]) if values[0] == values[-1] else f"{form(values[0])} to {form(values[-1])}"


def tally(runs: dict, rules: set[int]) -> str:
    """Better, equal, worse, and the sums of time and tokens, over every pair under these rules."""
    quality, faster, sums = Counter(), Counter(), Counter()
    for _, without, with_, _, _, verdict in PAIRS:
        for a, b in zip((runs[n] for n in without), (runs[n] for n in with_), strict=True):
            if a["rules"] not in rules:
                continue
            quality[verdict] += 1
            faster["shorter" if b["minutes"] < a["minutes"] else "longer" if b["minutes"] > a["minutes"] else "same"] += 1
            for side, r in (("without", a), ("with", b)):
                sums[side, "minutes"] += r["minutes"]
                sums[side, "tokens"] += r["tokens"]
    return (
        f"quality better with us in {quality['better']}, equal in {quality['equal']}, worse in {quality['worse']}; "
        f"shorter with us in {faster['shorter']}, as long in {faster['same']}, longer in {faster['longer']}; "
        f"together {sums['without', 'minutes']:.0f} minutes without us and {sums['with', 'minutes']:.0f} with us, "
        f"{round(sums['without', 'tokens'], -3):,} and {round(sums['with', 'tokens'], -3):,} tokens"
    )


def page() -> str:
    runs = {r["run"]: r for r in json.loads((PROOF / "results/runs.json").read_text(encoding="utf-8"))["runs"]}
    out = [
        "# Does Agent Map make agents better at real places?",
        "",
        "Written by `proof/score/page.py` from `proof/results/runs.json`; don't edit by hand. Rules and every change to them: `proof/README.md`.",
        "",
        "**Not dramatically, so far.** The same agent gets the same task with and without Agent Map, and no hint how to solve it. Ranges are the lowest and highest run.",
        "",
        f"**Every scored pair under the rules in force since 25 December: {tally(runs, {3})}.** With the earlier rules, all scored pairs: {tally(runs, {1, 2, 3})}. "
        "Nearly all the time saved comes from two pairs: Villeurbanne, where our pictures were worse, and Soacha, where Wikimedia made the run without us wait ten minutes. "
        "A near tie to our disadvantage counts as worse. Pairs of different tasks are not of equal weight, so this is a count, not a rate.",
        "",
        "| task | runs each | version | minutes without / with | thousand tokens without / with | result |",
        "|---|---|---|---|---|---|",
    ]
    weak = []
    for task, without, with_, result, limits, _ in PAIRS:
        a, b = [runs[n] for n in without], [runs[n] for n in with_]
        if any(r["status"] != "done" for r in a + b) or len(a) != len(b):
            raise ValueError(f"{task}: only finished pairs belong in the table")
        cost = [f"{span(a, k, f)} / {span(b, k, f)}" for k, f in (("minutes", str), ("tokens", lambda t: str(round(t / 1000))))]
        out.append(f"| {task} | {len(a)} | {', '.join(sorted({r['tool'] for r in b}))} | {cost[0]} | {cost[1]} | {result} |")
        if limits:
            weak.append(f"- {task}: {limits}")
    inside = {n for _, a, b, *_ in PAIRS for n in a + b}
    rest = [n for n, r in runs.items() if n not in inside]
    left = {s: [n for n in rest if runs[n]["status"] == s] for s in ("done", "void", "stopped", "not run")}
    out += [
        "",
        "## What the table does not show",
        *weak,
        "- Fewer than three pairs settle nothing. Until 25 December the two runs of a pair ran side by side on one machine; since then they follow each other.",
        "- Of the district places of the second draw, 2 of 5 are run because the others had no open pictures by our count, which did not look at Wikimedia Commons and is to be repeated. No figure here is an average over the world.",
        "- The agents with us are told that the tools exist. Whether an agent would pick them by itself is tested apart.",
        "",
        "## Runs outside the table",
        f"- Finished, without a partner so far: {', '.join(left['done'])}",
        f"- Void, with the reason in the ledger: {', '.join(left['void'])}",
        f"- Stopped or never started, with the reason in the ledger: {', '.join(left['stopped'] + left['not run'])}",
        "",
        "## Tests of single tools",
        "- `compare_model`, first test, version 1095f2a: a wrong model passed in 15 of 63 answers about single photos.",
        "- `compare_model`, second test, version 9590f82, three new houses: 0 of 26 wrong models passed, but 0 of 3 right models did either, and one of them "
        "was rejected. It can object, it can't confirm yet. The cause of that rejection is repaired (7a3845e), checked on the same house; a third test on new houses is still to come. `proof/compare_model/README.md`.",
        "- `survey_place`, building heights, version 3f1017b, scored once on three squares in three cities of the United States, drawn by lot, against older laser flights we don't use: "
        "1,234 buildings, middle error 0.10 m, 86 % within 1.5 m. The stated error is right for the ordinary house (65 % within one; it should be 68 %). **By our rule it "
        "fails on gross errors:** 6.0 % of the heights labelled \"measured\" are more than 3 m off without a warning, 2 % were allowed. Looked into afterwards: in 58 of these 70 cases our height "
        "fits the newer flight, so the place or the older survey differs; in 8 we are wrong. The rule was too strict for flights so far apart. `proof/heights/holdout.md`.",
        "- The same in one French city, version ff32b21, 1,242 buildings: middle error 0.17 m, 86 % within 1.5 m. For a short time on 26 December this page said the stated error was "
        "too small by half. That was our own mistake in measuring the ground: `proof/heights/README.md`.",
        "",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    (PROOF / "RESULTS.md").write_text(page(), encoding="utf-8")
