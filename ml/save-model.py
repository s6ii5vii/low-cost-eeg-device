"""Train the finished model on all of CHB-MIT and save it.

    python ml/save-model.py

Run this after every decision has been made. It trains on all 23 CHB-MIT patients, so there
is nobody left in that dataset to score it on: use test-siena.py for that. The alarm level
is chosen the same way as in train.py, on children the model has not seen.

The files go in ml/models/. The device should use sides8-seed0.joblib.
"""
import argparse
import time
from types import SimpleNamespace

import joblib
import numpy as np
import sklearn

import train
from features import FEATURES, RATE, WINDOW
from layouts import ALL_18, LAYOUTS
from recordings import ROOT

MODELS = ROOT / "ml" / "models"
ARGS = SimpleNamespace(model="boosting")
LIMITS = [0.25, 0.5, 1.0, 2.0]  # false alarms per hour to aim for. 1 is the main one
PATIENTS = 24                   # folders in CHB-MIT (chb01 and chb21 are the same child)


def choose_levels(recordings, scores):
    """Like train.choose_level, but for every limit in one pass."""
    levels = np.unique(np.quantile(np.concatenate(scores), 1 - np.geomspace(1e-4, 0.1, 80)))
    hours = sum(r.hours for r in recordings)
    chosen = {}
    for level in levels:
        false = sum(train.count_alarms(r, s, level)[1] for r, s in zip(recordings, scores))
        for limit in LIMITS:
            if limit not in chosen and false / hours <= limit:
                chosen[limit] = float(level)
        if len(chosen) == len(LIMITS):
            break
    return {limit: chosen.get(limit, 1.0) for limit in LIMITS}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layouts", nargs="+", choices=LAYOUTS,
                        default=["all18", "sides8", "back8"])
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    recordings = [train.Recording(p) for p in sorted(FEATURES.glob("*.npz"))]
    found = len({r.patient for r in recordings})
    if found != PATIENTS:
        raise SystemExit(f"Found {found} of {PATIENTS} CHB-MIT patients in data/features/. "
                         "Run python ml/prepare-signals.py --final first.")
    children = sorted({r.child for r in recordings})
    print(f"Training on {len(children)} children, {sum(len(r.seizures) for r in recordings)} "
          f"seizures, {sum(r.hours for r in recordings):.0f} hours", flush=True)
    MODELS.mkdir(exist_ok=True)
    smooth = train.SMOOTH["boosting"]
    start = time.time()
    for layout in args.layouts:
        channels = [ALL_18.index(c) for c in LAYOUTS[layout]]
        for r in recordings:
            r.inputs = train.model_inputs(r, channels, "boosting")
        for seed in range(args.seeds):
            out = MODELS / f"{layout}-seed{seed}.joblib"
            if out.exists():
                continue
            held, scores = [], []
            for group in (children[i::3] for i in range(3)):
                inner = [r for r in recordings if r.child in group]
                model = train.fit([r for r in recordings if r.child not in group], ARGS, seed)
                held += inner
                scores += train.predict(model, inner, smooth)
            joblib.dump({
                "model": train.fit(recordings, ARGS, seed),
                "levels": choose_levels(held, scores),
                "layout": layout, "channels": LAYOUTS[layout], "seed": seed,
                "samples_per_second": RATE, "window_seconds": WINDOW, "windows_averaged": smooth,
                "scikit_learn": sklearn.__version__,
            }, out, compress=3)
            print(f"  {out.name} saved, {(time.time() - start) / 60:.1f} minutes", flush=True)
    print("All models ready in ml/models/")


if __name__ == "__main__":
    main()
