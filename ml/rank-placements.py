"""Step 5: rank every 8-channel placement that uses matching left and right channels.

    python ml/rank-placements.py                 (all 70, one run)
    python ml/rank-placements.py --runs 3 --only 2367 2357 0123
    python ml/rank-placements.py --report        (only remake the table)

There are 8 matching left and right pairs of channels, so 70 ways to pick 4 of them. This is
a quicker test than compare-placements.py: the 18 children are split into 6 groups, and one
alarm level is chosen for everyone afterwards. That flatters every placement a little, so
only use it to compare placements with each other. The kept-aside patients are not touched.
Finished steps are kept in data/rankings/, so it can be stopped and restarted.
"""
import argparse
import json
import time
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pandas as pd

import train
from features import FEATURES
from layouts import ALL_18, FINAL_PATIENTS, LAYOUTS
from recordings import DATA

STEPS = DATA / "rankings"
PAIRS = [("FP1-F7", "FP2-F8"), ("F7-T7", "F8-T8"), ("T7-P7", "T8-P8"), ("P7-O1", "P8-O2"),
         ("FP1-F3", "FP2-F4"), ("F3-C3", "F4-C4"), ("C3-P3", "C4-P4"), ("P3-O1", "P4-O2")]
PLACEMENTS = {"".join(map(str, c)): [PAIRS[i][side] for side in (0, 1) for i in c]
              for c in combinations(range(8), 4)}
NAMES = {frozenset(channels): name for name, channels in LAYOUTS.items()}
LIMITS = [0.5, 1.0]  # false alarms per hour


def run_step(recordings, channels, seed):
    index = [ALL_18.index(c) for c in channels]
    for r in recordings:
        r.inputs = train.model_inputs(r, index, "boosting")
    children = np.random.default_rng(seed).permutation(sorted({r.child for r in recordings}))
    scores = {}
    for i in range(6):
        left_out = set(children[i::6])
        test_on = [r for r in recordings if r.child in left_out]
        model = train.fit([r for r in recordings if r.child not in left_out],
                          SimpleNamespace(model="boosting"), seed)
        scores.update({r.name: s for r, s in zip(
            test_on, train.predict(model, test_on, train.SMOOTH["boosting"]))})
    scores = [scores[r.name] for r in recordings]
    everything = np.concatenate(scores)
    levels = np.unique(np.quantile(everything, 1 - np.geomspace(1e-4, 0.1, 80)))
    result = {"auprc": float(train.average_precision_score(
        np.concatenate([r.y for r in recordings]), everything)), "caught": {}}
    for limit in LIMITS:
        level = train.choose_level(recordings, scores, limit, levels)
        result["caught"][str(limit)] = sum(
            int(train.count_alarms(r, s, level)[0]) for r, s in zip(recordings, scores))
    return result


def report():
    rows = []
    for path in sorted(STEPS.glob("*.json")):
        key, run = path.stem.split("-run")
        step = json.loads(path.read_text())
        rows.append({"placement": key, "run": int(run), "auprc": step["auprc"],
                     "at_1_per_hour": step["caught"]["1.0"],
                     "at_half_per_hour": step["caught"]["0.5"]})
    rows = pd.DataFrame(rows)
    first = rows[rows.run == 1].set_index("placement")
    table = rows.groupby("placement")[["at_1_per_hour", "at_half_per_hour", "auprc"]].mean()
    table["runs"] = rows.groupby("placement").size()
    # Rank on the first run only, because every placement has that one.
    table["rank_in_run_1"] = first.at_1_per_hour.rank(ascending=False, method="min")
    table["left_channels"] = [" ".join(PLACEMENTS[k][:4]) for k in table.index]
    table["name"] = [NAMES.get(frozenset(PLACEMENTS[k]), "") for k in table.index]
    table["electrodes"] = [len({e for c in PLACEMENTS[k] for e in c.split("-")})
                           for k in table.index]
    table = table.sort_values(["rank_in_run_1", "at_half_per_hour"], ascending=[True, False])
    table = table[["name", "left_channels", "electrodes", "rank_in_run_1", "at_1_per_hour",
                   "at_half_per_hour", "auprc", "runs"]]
    train.RESULTS.mkdir(exist_ok=True)
    table.round(3).to_csv(train.RESULTS / "all-70-placements.csv")
    print(table.head(10).round(2).to_string())
    print("\nNamed placements:\n" + table[table.name != ""].round(2).to_string())

    print("\nAverage seizures caught with and without each channel (run 1, 1 false alarm per hour)")
    for i, (left, right) in enumerate(PAIRS):
        has = first.index.str.contains(str(i))
        gain = first[has].at_1_per_hour.mean() - first[~has].at_1_per_hour.mean()
        print(f"  {left} and {right}: {gain:+.1f}")
    print("\nSaved to ml/results/all-70-placements.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=1, help="repeats with different random seeds")
    parser.add_argument("--only", nargs="+", choices=list(PLACEMENTS), metavar="CODE",
                        default=list(PLACEMENTS), help="placement codes, as in the results table")
    parser.add_argument("--report", action="store_true", help="only remake the table")
    args = parser.parse_args()
    if not args.report:
        recordings = [train.Recording(p) for p in sorted(FEATURES.glob("*.npz"))
                      if p.stem[:5] not in FINAL_PATIENTS]
        STEPS.mkdir(exist_ok=True)
        todo = [(run, key) for run in range(1, args.runs + 1) for key in args.only
                if not (STEPS / f"{key}-run{run}.json").exists()]
        start = time.time()
        for i, (run, key) in enumerate(todo, 1):
            result = run_step(recordings, PLACEMENTS[key], run - 1)
            (STEPS / f"{key}-run{run}.json").write_text(json.dumps(result))
            print(f"  {i}/{len(todo)}  {key}, run {run}: {result['caught']['1.0']} caught, "
                  f"{(time.time() - start) / 60:.0f} minutes", flush=True)
    report()


if __name__ == "__main__":
    main()
