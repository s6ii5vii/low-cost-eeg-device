"""Step 2: compare 18 channels with the 8-channel layouts.

    python ml/train.py
    python ml/train.py --layouts all18 top8
    python ml/train.py --final --layouts all18 sides8     (once, at the very end)

Uses every patient that extract-features.py has processed. Each child is tested
in turn by a random forest trained only on the other children. The alarm level
is also chosen on those other children, never on the one being tested.
Results go in ml/results/.
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from features import FEATURES, N_FEATURES, WINDOW
from layouts import ALL_18, FINAL_PATIENTS, LAYOUTS, SAME_CHILD, electrodes
from recordings import ROOT

RESULTS = ROOT / "ml" / "results"
SMOOTH = 3          # average the score over this many windows (12 seconds)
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
        self.x = np.clip((x - middle) / np.maximum(q3 - q1, 0.05), -20, 20)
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


def fit(recordings, channels, seed, trees):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    seizure_windows = sum(r.y.sum() for r in recordings)
    normal_windows = sum(r.normal.sum() for r in recordings)
    keep = min(1.0, NORMAL_PER_SEIZURE * seizure_windows / normal_windows)
    for r in recordings:
        pick = r.y | (r.normal & (rng.random(len(r.y)) < keep))
        xs.append(r.x[pick][:, channels].reshape(pick.sum(), len(channels) * N_FEATURES))
        ys.append(r.y[pick])
    model = RandomForestClassifier(trees, min_samples_leaf=3, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=seed)
    return model.fit(np.vstack(xs), np.concatenate(ys))


def predict(model, recordings, channels):
    """Return one array of smoothed scores per recording. Uses past windows only."""
    x = np.vstack([r.x[:, channels].reshape(len(r.x), -1) for r in recordings])
    score = model.predict_proba(x)[:, 1]
    parts = np.split(score, np.cumsum([len(r.x) for r in recordings])[:-1])
    return [np.convolve(np.pad(p, (SMOOTH - 1, 0), mode="edge"), np.ones(SMOOTH) / SMOOTH, "valid")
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


def choose_level(recordings, scores, target):
    """Lowest alarm level that keeps false alarms per hour at or under the target."""
    hours = sum(r.hours for r in recordings)
    for level in np.arange(0.02, 1.0, 0.02):
        false = sum(count_alarms(r, s, level)[1] for r, s in zip(recordings, scores))
        if false / hours <= target:
            return level
    return 1.0


def evaluate(train, test, channels, seed, trees, target):
    """Pick the alarm level inside `train`, then score `test` with it."""
    children = sorted({r.child for r in train})
    groups = [children[i::3] for i in range(3) if children[i::3]]
    held, scores = [], []
    for group in groups:
        inner = [r for r in train if r.child in group]
        model = fit([r for r in train if r.child not in group], channels, seed, trees)
        held += inner
        scores += predict(model, inner, channels)
    level = choose_level(held, scores, target)

    test_scores = predict(fit(train, channels, seed, trees), test, channels)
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
    parser.add_argument("--seeds", type=int, default=3, help="repeats with different random seeds")
    parser.add_argument("--trees", type=int, default=200)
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
    print(f"Testing on {len({r.child for r in tested})} children, "
          f"{sum(len(r.seizures) for r in tested)} seizures, {sum(r.hours for r in tested):.0f} hours")

    rows = []
    for layout in args.layouts:
        channels = [ALL_18.index(c) for c in LAYOUTS[layout]]
        start = time.time()
        for seed in range(args.seeds):
            for train, test in folds:
                rows += [{"layout": layout, **row}
                         for row in evaluate(train, test, channels, seed, args.trees, args.target)]
        print(f"  {layout} done in {(time.time() - start) / 60:.1f} minutes", flush=True)

    rows = pd.DataFrame(rows)
    summary = summarise(rows)
    RESULTS.mkdir(exist_ok=True)
    name = "final" if args.final else "comparison"
    rows.round(4).to_csv(RESULTS / f"{name}-per-child.csv", index=False)
    summary.round(4).to_csv(RESULTS / f"{name}.csv", index=False)
    plot(summary, RESULTS / f"{name}.png",
         f"{len({r.child for r in tested})} children, average of {args.seeds} run(s)")

    print("\n" + summary.round(2).to_string(index=False))
    print(f"\nSaved to {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
