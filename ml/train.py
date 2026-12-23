"""Step 2: compare 18 channels with the 8-channel layouts.

    python ml/train.py
    python ml/train.py --layouts all18 sides8
    python ml/train.py --model forest                     (the first, simpler model)
    python ml/train.py --final --layouts all18 sides8     (once, at the very end)

Uses every patient that extract-features.py has processed. Each child is tested
in turn by a model trained only on the other children. The alarm level is also
chosen on those other children, never on the one being tested.

Models:
    boosting   gradient boosting that also sees how the signal has been changing
    forest     random forest that sees one window at a time
Results go in ml/results/.
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from features import FEATURES, WINDOW
from layouts import ALL_18, FINAL_PATIENTS, LAYOUTS, SAME_CHILD, electrodes
from recordings import ROOT

RESULTS = ROOT / "ml" / "results"
SMOOTH = {"boosting": 5, "forest": 3}  # average the score over this many windows
GRACE = 60          # seconds after a seizure when an alarm still counts as correct
REFRACTORY = 60     # alarms closer together than this count as one
NORMAL_PER_SEIZURE = 20  # normal windows kept per seizure window, for training only


class Recording:
    def __init__(self, path):
        with np.load(path) as f:
            x, self.seizures = f["features"], f["seizures"]
        # Express each feature relative to its usual level in this recording, so
        # that children with naturally bigger signals look alike. No labels used.
        middle = np.median(x, axis=0)
        q1, q3 = np.percentile(x, [25, 75], axis=0)
        self.x = np.clip((x - middle) / np.maximum(q3 - q1, 0.05), -20, 20).astype(np.float32)
        self.name = path.stem
        self.patient = path.stem[:5]
        self.child = SAME_CHILD.get(self.patient, self.patient)

        starts = np.arange(len(x)) * WINDOW
        overlap = np.zeros(len(x))
        near = np.zeros(len(x), bool)
        for s, e in self.seizures:
            overlap += np.clip(np.minimum(starts + WINDOW, e) - np.maximum(starts, s), 0, None)
            near |= (starts + WINDOW > s - GRACE) & (starts < e + GRACE)
        self.y = overlap >= WINDOW / 2
        self.normal = ~near  # windows safely away from any seizure

    @property
    def hours(self):
        return len(self.y) * WINDOW / 3600


def trailing_mean(a, windows, lag=0):
    """Mean of the `windows` rows ending `lag` rows ago. Never looks ahead."""
    total = np.cumsum(np.vstack([np.zeros((1, a.shape[1])), a]), axis=0)
    end = np.clip(np.arange(len(a)) + 1 - lag, 1, len(a))
    start = np.clip(end - windows, 0, None)
    return ((total[end] - total[start]) / (end - start)[:, None]).astype(np.float32)


def model_inputs(r, channels, model):
    """Return the table one model sees for one recording: windows x numbers."""
    x = r.x[:, channels]
    now = x.reshape(len(x), -1)
    if model == "forest":
        return now
    change = now - trailing_mean(now, 30, lag=3)  # against the previous 2 minutes
    by_size = np.sort(x, axis=1)
    change_by_size = np.sort(change.reshape(x.shape), axis=1)
    return np.hstack([
        now,
        change,
        trailing_mean(now, 3),  # the last 12 seconds
        # The strongest two channels and the typical one, wherever they are on the head.
        by_size[:, -1], by_size[:, -2], np.median(x, axis=1), x.mean(axis=1),
        change_by_size[:, -1], change_by_size[:, -2], np.median(change_by_size, axis=1),
    ]).astype(np.float32)


def fit(recordings, args, seed):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    seizure_windows = sum(r.y.sum() for r in recordings)
    normal_windows = sum(r.normal.sum() for r in recordings)
    keep = min(1.0, NORMAL_PER_SEIZURE * seizure_windows / normal_windows)
    for r in recordings:
        pick = r.y | (r.normal & (rng.random(len(r.y)) < keep))
        xs.append(r.inputs[pick])
        ys.append(r.y[pick])
    x, y = np.vstack(xs), np.concatenate(ys)
    if args.model == "forest":
        model = RandomForestClassifier(args.trees, min_samples_leaf=3, n_jobs=-1,
                                       class_weight="balanced_subsample", random_state=seed)
    else:
        model = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=5, max_features=0.3, early_stopping=False, random_state=seed)
    return model.fit(x, y)


def predict(model, recordings, smooth):
    """Return one array of smoothed scores per recording. Uses past windows only."""
    score = model.predict_proba(np.vstack([r.inputs for r in recordings]))[:, 1]
    parts = np.split(score, np.cumsum([len(r.y) for r in recordings])[:-1])
    return [np.convolve(np.pad(p, (smooth - 1, 0), mode="edge"), np.ones(smooth) / smooth, "valid")
            for p in parts]


def count_alarms(r, score, level):
    """Return (seizures caught, false alarms) for one recording."""
    ends = (np.flatnonzero(score >= level) + 1) * WINDOW  # an alarm sounds when its window ends
    correct = np.zeros(len(ends), bool)
    caught = 0
    for s, e in r.seizures:
        hit = (ends > s) & (ends <= e + GRACE)
        caught += hit.any()
        correct |= hit
    false, last = 0, -np.inf
    for t in ends[~correct]:
        if t - last >= REFRACTORY:
            false += 1
            last = t
    return caught, false


def choose_level(recordings, scores, target, levels):
    """Lowest alarm level that keeps false alarms per hour at or under the target."""
    hours = sum(r.hours for r in recordings)
    for level in levels:
        false = sum(count_alarms(r, s, level)[1] for r, s in zip(recordings, scores))
        if false / hours <= target:
            return level
    return 1.0


def evaluate(train, test, args, seed):
    """Pick the alarm level inside `train`, then score `test` with it."""
    smooth = SMOOTH[args.model]
    children = sorted({r.child for r in train})
    groups = [children[i::3] for i in range(3) if children[i::3]]
    held, scores = [], []
    for group in groups:
        inner = [r for r in train if r.child in group]
        model = fit([r for r in train if r.child not in group], args, seed)
        held += inner
        scores += predict(model, inner, smooth)
    if args.model == "forest":
        levels = np.arange(0.02, 1.0, 0.02)
    else:  # boosting scores bunch up near 0 and 1, so space the levels by how rare they are
        levels = np.unique(np.quantile(np.concatenate(scores), 1 - np.geomspace(1e-4, 0.1, 80)))
    level = choose_level(held, scores, args.target, levels)

    test_scores = predict(fit(train, args, seed), test, smooth)
    rows = []
    for child in sorted({r.child for r in test}):
        pairs = [(r, s) for r, s in zip(test, test_scores) if r.child == child]
        counts = [count_alarms(r, s, level) for r, s in pairs]
        y = np.concatenate([r.y for r, _ in pairs])
        s = np.concatenate([s for _, s in pairs])
        rows.append({
            "child": child, "seed": seed, "level": level,
            "seizures": sum(len(r.seizures) for r, _ in pairs),
            "caught": sum(c for c, _ in counts),
            "false_alarms": sum(f for _, f in counts),
            "hours": sum(r.hours for r, _ in pairs),
            "auroc": roc_auc_score(y, s), "auprc": average_precision_score(y, s),
        })
    return rows


def summarise(rows):
    table = []
    for layout, d in rows.groupby("layout", sort=False):
        table.append({
            "layout": layout,
            "channels": len(LAYOUTS[layout]),
            "electrodes": len(electrodes(layout)),
            "sensitivity_%": 100 * d.caught.sum() / d.seizures.sum(),
            "false_alarms_per_hour": d.false_alarms.sum() / d.hours.sum(),
            "auroc": d.auroc.mean(),
            "auprc": d.auprc.mean(),
        })
    return pd.DataFrame(table)


def plot(summary, out, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, column, label in ((axes[0], "sensitivity_%", "Seizures caught (%)"),
                              (axes[1], "false_alarms_per_hour", "False alarms per hour")):
        bars = ax.bar(summary.layout, summary[column], color="#4C78A8")
        ax.bar_label(bars, fmt="%.0f" if "%" in column else "%.2f")
        ax.set_title(label)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 108)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layouts", nargs="+", choices=LAYOUTS, default=list(LAYOUTS))
    parser.add_argument("--model", choices=list(SMOOTH), default="boosting")
    parser.add_argument("--seeds", type=int, default=3, help="repeats with different random seeds")
    parser.add_argument("--trees", type=int, default=200, help="only used by the forest")
    parser.add_argument("--target", type=float, default=1.0,
                        help="false alarms per hour to aim for when choosing the alarm level")
    parser.add_argument("--final", action="store_true",
                        help="score the kept-aside patients. Do this once, at the very end")
    args = parser.parse_args()

    recordings = [Recording(p) for p in sorted(FEATURES.glob("*.npz"))]
    kept_aside = [r for r in recordings if r.patient in FINAL_PATIENTS]
    working = [r for r in recordings if r.patient not in FINAL_PATIENTS]
    children = sorted({r.child for r in working if len(r.seizures)})
    if len(children) < 4:
        raise SystemExit("Need at least 4 patients. Run python ml/extract-features.py first.")
    if args.final:
        missing = set(FINAL_PATIENTS) - {r.patient for r in kept_aside}
        if missing:
            raise SystemExit(f"Extract features for {sorted(missing)} first.")
        folds = [(working, kept_aside)]
    else:
        folds = [([r for r in working if r.child != c], [r for r in working if r.child == c])
                 for c in children]

    tested = [r for _, test in folds for r in test]
    print(f"Model: {args.model}")
    print(f"Testing on {len({r.child for r in tested})} children, "
          f"{sum(len(r.seizures) for r in tested)} seizures, {sum(r.hours for r in tested):.0f} hours")

    rows = []
    for layout in args.layouts:
        channels = [ALL_18.index(c) for c in LAYOUTS[layout]]
        start = time.time()
        for r in working + (kept_aside if args.final else []):
            r.inputs = model_inputs(r, channels, args.model)
        for seed in range(args.seeds):
            for i, (train, test) in enumerate(folds, 1):
                rows += [{"layout": layout, **row} for row in evaluate(train, test, args, seed)]
                done = seed * len(folds) + i
                print(f"  {layout}: {done}/{len(folds) * args.seeds}, "
                      f"{(time.time() - start) / 60:.1f} minutes", end="\r", flush=True)
        print(f"  {layout} done in {(time.time() - start) / 60:.1f} minutes" + " " * 10, flush=True)

    rows = pd.DataFrame(rows)
    summary = summarise(rows)
    RESULTS.mkdir(exist_ok=True)
    name = ("final" if args.final else "comparison") + f"-{args.model}"
    rows.round(4).to_csv(RESULTS / f"{name}-per-child.csv", index=False)
    summary.round(4).to_csv(RESULTS / f"{name}.csv", index=False)
    plot(summary, RESULTS / f"{name}.png",
         f"{len({r.child for r in tested})} children, {args.model}, average of {args.seeds} run(s)")

    print("\n" + summary.round(2).to_string(index=False))
    print(f"\nSaved to {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
