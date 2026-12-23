"""Step 4: a detailed comparison of the electrode placements, with the final model.

    python ml/compare-placements.py            (about 3 hours, can be stopped and restarted)
    python ml/compare-placements.py --report   (only remake the tables and chart)

Trains and tests exactly like train.py: gradient boosting, one child left out at a time, on
the 18 children used to develop the model. The five kept-aside patients are not touched.
On top of the headline numbers it records which seizures each placement caught, at four
different limits on false alarms, so the placements can be compared properly.

Every finished step is kept in data/placements/. The tables and chart go in ml/results/.
"""
import argparse
import json
import time
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import train
from features import FEATURES
from layouts import ALL_18, FINAL_PATIENTS, LAYOUTS, electrodes
from recordings import DATA

STEPS = DATA / "placements"
ARGS = SimpleNamespace(model="boosting")
LIMITS = [0.25, 0.5, 1.0, 2.0]  # false alarms per hour to aim for
MAIN = 1.0                      # the limit used everywhere else in the project
CHOSEN = "sides8"
NAMES = {"all18": "All 18 channels", "sides8": "Sides 8", "mixed8": "Mixed 8",
         "separate8": "Separate 8", "top8": "Top 8", "back8": "Back 8"}
LENGTHS = {"under 20 s": (0, 20), "20 to 60 s": (20, 60), "over 60 s": (60, 1e9)}


def choose_levels(recordings, scores):
    """Like train.choose_level, but for every limit in one pass."""
    levels = np.unique(np.quantile(np.concatenate(scores), 1 - np.geomspace(1e-4, 0.1, 80)))
    hours = sum(r.hours for r in recordings)
    chosen = {}
    for level in levels:
        false = sum(train.count_alarms(r, s, level)[1] for r, s in zip(recordings, scores))
        for limit in LIMITS:
            if limit not in chosen and false / hours <= limit:
                chosen[limit] = level
        if len(chosen) == len(LIMITS):
            break
    return {limit: chosen.get(limit, 1.0) for limit in LIMITS}


def run_step(train_on, test_on, seed):
    """Train without one child, then record what happens to each of that child's seizures."""
    smooth = train.SMOOTH["boosting"]
    children = sorted({r.child for r in train_on})
    held, scores = [], []
    for group in (children[i::3] for i in range(3)):
        inner = [r for r in train_on if r.child in group]
        model = train.fit([r for r in train_on if r.child not in group], ARGS, seed)
        held += inner
        scores += train.predict(model, inner, smooth)
    levels = choose_levels(held, scores)

    test_scores = train.predict(train.fit(train_on, ARGS, seed), test_on, smooth)
    y = np.concatenate([r.y for r in test_on])
    s = np.concatenate(test_scores)
    result = {"hours": sum(r.hours for r in test_on),
              "auroc": train.roc_auc_score(y, s), "auprc": train.average_precision_score(y, s),
              "limits": {}}
    for limit, level in levels.items():
        seizures, false = [], 0
        for r, score in zip(test_on, test_scores):
            false += train.count_alarms(r, score, level)[1]
            ends = (np.flatnonzero(score >= level) + 1) * train.WINDOW
            for start, end in r.seizures:
                hits = ends[(ends > start) & (ends <= end + train.GRACE)]
                seizures.append({"recording": r.name, "start": int(start), "end": int(end),
                                 "caught": bool(len(hits)),
                                 "delay": int(hits[0] - start) if len(hits) else None})
        result["limits"][str(limit)] = {"level": float(level), "false_alarms": false,
                                        "seizures": seizures}
    return result


def step_file(layout, seed, child):
    return STEPS / f"{layout}-seed{seed}-{child}.json"


def run_all(layouts, seeds):
    recordings = [train.Recording(p) for p in sorted(FEATURES.glob("*.npz"))
                  if p.stem[:5] not in FINAL_PATIENTS]
    children = sorted({r.child for r in recordings})
    if len(children) < 4:
        raise SystemExit("Need at least 4 children. Run python ml/extract-features.py first.")
    STEPS.mkdir(exist_ok=True)
    print(f"{len(children)} children, {sum(len(r.seizures) for r in recordings)} seizures, "
          f"{sum(r.hours for r in recordings):.0f} hours")
    todo = [(layout, seed, child) for seed in range(seeds) for layout in layouts
            for child in children if not step_file(layout, seed, child).exists()]
    print(f"{len(todo)} of {len(layouts) * seeds * len(children)} steps to do", flush=True)

    ready, start = None, time.time()
    for i, (layout, seed, child) in enumerate(todo, 1):
        if ready != layout:
            channels = [ALL_18.index(c) for c in LAYOUTS[layout]]
            for r in recordings:
                r.inputs = train.model_inputs(r, channels, "boosting")
            ready = layout
        result = run_step([r for r in recordings if r.child != child],
                          [r for r in recordings if r.child == child], seed)
        out = step_file(layout, seed, child)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(out)
        spent = (time.time() - start) / 60
        print(f"  {i}/{len(todo)}  run {seed + 1}, {NAMES[layout]}, {child}   "
              f"{spent:.0f} minutes, about {spent / i * (len(todo) - i):.0f} left      ",
              end="\r", flush=True)
    print()


def load(layouts, seeds):
    """One row per layout, run, limit and child, and one row per seizure."""
    rows, seizures = [], []
    for path in sorted(STEPS.glob("*.json")):
        layout, seed, child = path.stem.split("-")
        seed = int(seed[4:])
        if layout not in layouts or seed >= seeds:
            continue
        step = json.loads(path.read_text())
        for limit, d in step["limits"].items():
            key = {"layout": layout, "seed": seed, "limit": float(limit), "child": child}
            rows.append({**key, "seizures": len(d["seizures"]),
                         "caught": sum(s["caught"] for s in d["seizures"]),
                         "false_alarms": d["false_alarms"], "hours": step["hours"],
                         "auroc": step["auroc"], "auprc": step["auprc"]})
            seizures += [{**key, **s} for s in d["seizures"]]
    return pd.DataFrame(rows), pd.DataFrame(seizures)


def table_of(rows, column):
    """Children down the side, layouts across, averaged over the runs."""
    return rows.pivot_table(index="child", columns="layout", values=column, aggfunc="mean")


def interval(values, total, repeats=20000):
    """95% interval for a percentage, from redrawing the children at random."""
    pick = np.random.default_rng(0).integers(0, len(total), (repeats, len(total)))
    return np.percentile(100 * values[pick].sum(1) / total[pick].sum(1), [2.5, 97.5])


def report(layouts, seeds):
    rows, seizures = load(layouts, seeds)
    steps = rows[rows.limit == MAIN].groupby("layout").size()
    if len(steps) < len(layouts) or steps.min() != steps.max():
        print("Note: some steps are missing, so this report is not complete yet.")
    out = train.RESULTS
    out.mkdir(exist_ok=True)

    main = rows[rows.limit == MAIN]
    caught = table_of(main, "caught")
    total = main.groupby("child").seizures.first().reindex(caught.index).to_numpy()
    summary = []
    for layout in layouts:
        d = main[main.layout == layout]
        runs = d.groupby("seed").caught.sum()
        low, high = interval(caught[layout].to_numpy(), total)
        line = {"placement": NAMES[layout], "electrodes": len(electrodes(layout)),
                "caught": runs.mean(), "of": int(total.sum()),
                "runs": " ".join(str(c) for c in runs),
                "sensitivity_%": 100 * runs.mean() / total.sum(), "low_%": low, "high_%": high,
                "false_alarms_per_hour": d.false_alarms.sum() / d.hours.sum(),
                "auprc": d.auprc.mean()}
        if CHOSEN in layouts and layout != CHOSEN:
            gap = (caught[layout] - caught[CHOSEN]).to_numpy()
            line["minus_sides8"] = 100 * gap.sum() / total.sum()
            line["gap_low"], line["gap_high"] = interval(gap, total)
            line["children_better"] = int((gap > 0).sum())
            line["children_worse"] = int((gap < 0).sum())
        summary.append(line)
    summary = pd.DataFrame(summary)

    by_limit = rows.groupby(["layout", "limit"])[
        ["caught", "seizures", "false_alarms", "hours"]].sum().reset_index()
    by_limit["sensitivity_%"] = 100 * by_limit.caught / by_limit.seizures
    by_limit["false_alarms_per_hour"] = by_limit.false_alarms / by_limit.hours

    at_main = seizures[seizures.limit == MAIN].copy()
    length = at_main.end - at_main.start
    at_main["length"] = ""
    for name, (shortest, longest) in LENGTHS.items():
        at_main.loc[(length >= shortest) & (length < longest), "length"] = name
    by_length = at_main.groupby(["layout", "length"]).agg(
        caught=("caught", "mean"), seizures=("caught", "size"),
        typical_delay=("delay", "median")).reset_index()
    by_length["seizures"] //= main.seed.nunique()
    by_length["caught"] *= 100

    summary.round(2).to_csv(out / "placements.csv", index=False)
    by_limit.round(3).to_csv(out / "placements-by-false-alarms.csv", index=False)
    by_length.round(1).to_csv(out / "placements-by-seizure-length.csv", index=False)
    caught[layouts].round(2).assign(seizures=total).to_csv(out / "placements-by-child.csv")
    draw(summary, caught[layouts], total, main, layouts, out / "placements.png")

    def show(title, table, digits):
        print(f"\n{title}\n{table.round(digits).to_string()}")

    first = ["placement", "electrodes", "caught", "of", "runs", "sensitivity_%", "low_%",
             "high_%", "false_alarms_per_hour"]
    show("SEIZURES CAUGHT, aiming for 1 false alarm per hour (low and high: 95% interval)",
         summary[first].set_index("placement"), 2)
    if "gap_low" in summary:
        show("COMPARED WITH SIDES 8, in percentage points (low and high: 95% interval)",
             summary[summary.gap_low.notna()].set_index("placement")[
                 ["minus_sides8", "gap_low", "gap_high", "children_better", "children_worse"]], 1)
    wide = by_limit.assign(cell=[f"{s:.0f}% at {f:.2f}" for s, f in zip(
        by_limit["sensitivity_%"], by_limit.false_alarms_per_hour)])
    show("SEIZURES CAUGHT AT DIFFERENT LIMITS (columns: false alarms per hour aimed for)",
         wide.pivot(index="layout", columns="limit", values="cell").loc[layouts], 0)
    show("SEIZURES CAUGHT BY SEIZURE LENGTH (%)",
         by_length.pivot(index="layout", columns="length", values="caught")
         .loc[layouts, list(LENGTHS)], 0)
    show("SEIZURES CAUGHT BY CHILD (average of the runs)",
         caught[layouts].assign(seizures=total), 1)
    print("\nSaved to ml/results: placements.png and four placements tables")


def draw(summary, caught, total, main, layouts, path):
    ink, soft, line = "#191919", "#666666", "#e7e7e7"
    blue = "#257de0"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": soft,
                         "xtick.color": soft, "ytick.color": ink})
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6.2), width_ratios=[1, 1.15])
    places = np.arange(len(layouts))[::-1]

    runs = main.groupby(["layout", "seed"])[["caught", "seizures"]].sum()
    runs = 100 * runs.caught / runs.seizures
    left.hlines(places, summary["low_%"], summary["high_%"], color=blue, alpha=0.35, linewidth=6)
    for place, layout, value in zip(places, layouts, summary["sensitivity_%"]):
        left.plot(runs[layout], [place - 0.16] * len(runs[layout]), "|", color=soft, markersize=8,
                  clip_on=False)
        left.plot(value, place, "o", color=blue, markersize=10, markeredgecolor="white",
                  markeredgewidth=2, clip_on=False)
        left.text(value, place + 0.12, f"{value:.1f}%", ha="center", va="bottom")
    left.set_yticks(places, [f"{NAMES[k]}\n{len(electrodes(k))} electrodes" for k in layouts])
    left.set_ylim(-0.6, len(layouts) - 0.4)
    left.set_xlim(0, 100)
    left.set_xlabel("Seizures caught (%)")
    left.set_title("Overall: average, 95% interval (bar) and each run (ticks)", loc="left",
                   fontsize=11)
    left.grid(axis="x", color=line, linewidth=0.8)
    left.set_axisbelow(True)
    left.spines[["top", "right", "left"]].set_visible(False)
    left.spines["bottom"].set_color(line)
    left.tick_params(length=0)

    share = caught.to_numpy() / total[:, None]
    scale = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#cde2fb", "#6da7ec",
                                                        "#2a78d6", "#0d366b"])
    right.pcolormesh(share[::-1], cmap=scale, vmin=0, vmax=1, edgecolor="white", linewidth=2)
    for i, row in enumerate(caught.to_numpy()[::-1]):
        for j, value in enumerate(row):
            dark = share[::-1][i, j] > 0.55
            right.text(j + 0.5, i + 0.5, f"{value:.1f}".replace(".0", ""), ha="center",
                       va="center", color="white" if dark else ink, fontsize=9)
    right.set_yticks(np.arange(len(total)) + 0.5,
                     [f"{c} ({n})" for c, n in zip(caught.index[::-1], total[::-1])])
    right.set_xticks(np.arange(len(layouts)) + 0.5, [NAMES[k].replace(" channels", "")
                                                     for k in layouts])
    right.xaxis.tick_top()
    right.tick_params(length=0)
    right.spines[:].set_visible(False)
    right.set_title("By child: seizures caught (total in brackets), darker is better", loc="left",
                    fontsize=11, pad=24)
    fig.tight_layout(w_pad=3)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layouts", nargs="+", choices=LAYOUTS,
                        default=["all18", "sides8", "back8", "mixed8", "separate8",
                                 "top8"])
    parser.add_argument("--seeds", type=int, default=3, help="repeats with different random seeds")
    parser.add_argument("--report", action="store_true", help="only remake the tables and chart")
    args = parser.parse_args()
    if not args.report:
        run_all(args.layouts, args.seeds)
    report(args.layouts, args.seeds)


if __name__ == "__main__":
    main()
