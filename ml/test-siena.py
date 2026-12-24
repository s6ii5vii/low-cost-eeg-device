"""Test the saved models on a different hospital: the Siena Scalp EEG Database.

    python ml/test-siena.py --prepare     (stream the recordings, about 22 GB, keep features)
    python ml/test-siena.py               (score the saved models)

14 adults, 47 seizures, https://physionet.org/content/siena-scalp-eeg/1.0.0/. Each recording
is downloaded from PhysioNet's public Amazon mirror and deleted once its features are made.

Rules, fixed before the first run: the models are trained only on CHB-MIT, the alarm levels
come only from CHB-MIT, and nothing is changed after seeing these results.

Seizure times are in siena-seizures.csv. They were typed from the dataset's own lists, and
the note column says where a list had a mistake and how it was read.
"""
import argparse
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

import joblib
import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import resample_poly

import train
from features import RATE, WINDOW, window_features
from layouts import ALL_18, electrodes
from recordings import DATA, ROOT

MIRROR = "https://physionet-open.s3.amazonaws.com/siena-scalp-eeg/1.0.0"
FEATURES = DATA / "siena-features"
MODELS = ROOT / "ml" / "models"
SEIZURES = ROOT / "ml" / "siena-seizures.csv"
OLD_NAMES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}  # Siena uses the older names
SIENA_RATE = 512
MAIN = 1.0
CHOSEN = "sides8"
LENGTHS = {"under 20 s": (0, 20), "20 to 60 s": (20, 60), "over 60 s": (60, 1e9)}


def recording_features(path):
    """The same features as CHB-MIT: 18 pairs of electrodes at 256 Hz, in 4-second windows."""
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    if raw.info["sfreq"] != SIENA_RATE:
        raise ValueError(f"{path.name} is not sampled at {SIENA_RATE} Hz")
    names = {n.upper().replace("EEG ", "").strip(): i for i, n in enumerate(raw.ch_names)}
    place = {e: names[OLD_NAMES.get(e, e)] for e in electrodes("all18")}
    picks = sorted(place.values())
    row = {e: picks.index(i) for e, i in place.items()}
    plus = [row[c.split("-")[0]] for c in ALL_18]
    minus = [row[c.split("-")[1]] for c in ALL_18]

    # Ten minutes at a time, with 2 extra seconds each side so that resampling is clean.
    last = raw.n_times // (WINDOW * SIENA_RATE) * (WINDOW * SIENA_RATE)
    chunk, extra, half = 600 * SIENA_RATE, 2 * SIENA_RATE, SIENA_RATE // RATE
    out = []
    for a in range(0, last, chunk):
        b = min(a + chunk, last)
        first, stop = max(0, a - extra), min(raw.n_times, b + extra)
        x = raw.get_data(picks=picks, start=first, stop=stop) * 1e6  # microvolts
        pairs = resample_poly(x[plus] - x[minus], 1, half, axis=1)
        begin = (a - first) // half
        out.append(window_features(pairs[:, begin:begin + (b - a) // half]))
    return np.concatenate(out)


def prepare_one(name, seizures):
    stem = Path(name).stem
    out = FEATURES / f"{stem}.npz"
    if out.exists():
        return f"{stem}: already done"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "recording.edf"
        for wait in (0, 5, 20, 60):
            time.sleep(wait)
            try:
                with urllib.request.urlopen(f"{MIRROR}/{name}", timeout=120) as r:
                    with open(path, "wb") as f:
                        shutil.copyfileobj(r, f, 1 << 20)
                break
            except OSError as error:
                problem = error
        else:
            return f"{stem}: FAILED, {problem}"
        features = recording_features(path)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, features=features, seizures=np.array(seizures, dtype=int).reshape(-1, 2))
    tmp.replace(out)
    return f"{stem}: {len(features) * WINDOW / 3600:.1f} hours, {len(seizures)} seizure(s)"


def prepare(jobs):
    FEATURES.mkdir(parents=True, exist_ok=True)
    times = pd.read_csv(SEIZURES)
    with urllib.request.urlopen(f"{MIRROR}/RECORDS", timeout=60) as r:
        names = r.read().decode().split()
    unknown = set(times.recording) - {Path(n).stem for n in names}
    if unknown:
        raise SystemExit(f"siena-seizures.csv names recordings that do not exist: {unknown}")
    start, failed = time.time(), 0
    work = (delayed(prepare_one)(n, times[times.recording == Path(n).stem][["start", "end"]]
                                 .to_numpy()) for n in names)
    for i, message in enumerate(Parallel(n_jobs=jobs, return_as="generator_unordered")(work), 1):
        failed += "FAILED" in message
        print(f"[{i}/{len(names)}] {message}, {(time.time() - start) / 60:.1f} minutes so far",
              flush=True)
    print(f"{failed} failed. Run this again to retry them." if failed else "Siena is ready.")


def load_recordings():
    recordings = []
    for path in sorted(FEATURES.glob("*.npz")):
        r = train.Recording(path)
        r.patient = r.child = path.stem.split("-")[0]
        recordings.append(r)
    expected = pd.read_csv(SEIZURES)
    if (len(recordings), sum(len(r.seizures) for r in recordings)) != (
            expected.recording.nunique(), len(expected)):
        raise SystemExit("Some recordings are missing. Run with --prepare first.")
    return recordings


def score(recordings, files):
    """One row per model, limit and patient, and one row per seizure."""
    rows, seizures = [], []
    for path in files:
        saved = joblib.load(path)
        channels = [ALL_18.index(c) for c in saved["channels"]]
        for r in recordings:
            r.inputs = train.model_inputs(r, channels, "boosting")
        scores = train.predict(saved["model"], recordings, saved["windows_averaged"])
        for limit, level in saved["levels"].items():
            key = {"layout": saved["layout"], "seed": saved["seed"], "limit": limit}
            for patient in sorted({r.patient for r in recordings}):
                own = [(r, s) for r, s in zip(recordings, scores) if r.patient == patient]
                counts = [train.count_alarms(r, s, level) for r, s in own]
                rows.append({**key, "patient": patient,
                             "seizures": sum(len(r.seizures) for r, _ in own),
                             "caught": sum(int(c) for c, _ in counts),
                             "false_alarms": sum(f for _, f in counts),
                             "hours": sum(r.hours for r, _ in own)})
            for r, s in zip(recordings, scores):
                ends = (np.flatnonzero(s >= level) + 1) * WINDOW
                for a, b in r.seizures:
                    hits = ends[(ends > a) & (ends <= b + train.GRACE)]
                    seizures.append({**key, "recording": r.name, "start": a, "end": b,
                                     "caught": len(hits) > 0,
                                     "delay": hits[0] - a if len(hits) else np.nan})
        print(f"  {path.stem} scored", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(seizures)


def interval(values, total, repeats=20000):
    """95% interval for a percentage, from redrawing the patients at random."""
    pick = np.random.default_rng(0).integers(0, len(total), (repeats, len(total)))
    return np.percentile(100 * values[pick].sum(1) / total[pick].sum(1), [2.5, 97.5])


def report(rows, seizures):
    layouts = [k for k in ("all18", "sides8", "back8") if k in set(rows.layout)]
    layouts += sorted(set(rows.layout) - set(layouts))
    main_rows = rows[rows.limit == MAIN]
    caught = main_rows.pivot_table(index="patient", columns="layout", values="caught")
    total = main_rows.groupby("patient").seizures.first().to_numpy()
    summary = []
    for layout in layouts:
        d = main_rows[main_rows.layout == layout]
        runs = d.groupby("seed").caught.sum()
        low, high = interval(caught[layout].to_numpy(), total)
        line = {"layout": layout, "electrodes": len(electrodes(layout)), "caught": runs.mean(),
                "of": total.sum(), "runs": " ".join(map(str, runs)),
                "sensitivity_%": 100 * runs.mean() / total.sum(), "low_%": low, "high_%": high,
                "false_alarms_per_hour": d.false_alarms.sum() / d.hours.sum()}
        if CHOSEN in layouts and layout != CHOSEN:
            gap = (caught[layout] - caught[CHOSEN]).to_numpy()
            line["minus_sides8"] = 100 * gap.sum() / total.sum()
            line["gap_low"], line["gap_high"] = interval(gap, total)
        summary.append(line)
    summary = pd.DataFrame(summary).set_index("layout")

    limits = rows.groupby(["layout", "limit"])[
        ["caught", "seizures", "false_alarms", "hours"]].sum()
    limits["sensitivity_%"] = 100 * limits.caught / limits.seizures
    limits["false_alarms_per_hour"] = limits.false_alarms / limits.hours
    lengths = seizures[seizures.limit == MAIN].copy()
    spent = lengths.end - lengths.start
    for name, (shortest, longest) in LENGTHS.items():
        lengths.loc[(spent >= shortest) & (spent < longest), "length"] = name
    lengths = lengths.groupby(["layout", "length"]).agg(
        caught=("caught", "mean"), seizures=("recording", "size"),
        typical_delay=("delay", "median"))
    lengths["caught"] *= 100
    lengths["seizures"] //= rows.seed.nunique()
    alarms = (main_rows.assign(rate=main_rows.false_alarms / main_rows.hours)
              .pivot_table(index="patient", columns="layout", values="rate")[layouts])
    patients = caught[layouts].assign(seizures=total).join(alarms, rsuffix="_false_per_hour")

    out = train.RESULTS
    out.mkdir(exist_ok=True)
    summary.round(2).to_csv(out / "siena.csv")
    limits.round(3).to_csv(out / "siena-by-false-alarms.csv")
    lengths.round(1).to_csv(out / "siena-by-seizure-length.csv")
    patients.round(2).to_csv(out / "siena-by-patient.csv")
    for title, table in (("SIENA, aiming for 1 false alarm per hour", summary),
                         ("AT DIFFERENT FALSE ALARM LIMITS",
                          limits[["sensitivity_%", "false_alarms_per_hour"]].unstack("layout")),
                         ("BY SEIZURE LENGTH (% caught)", lengths), ("BY PATIENT", patients)):
        print(f"\n{title}\n{table.round(2).to_string()}")
    print("\nSaved to ml/results: four siena tables")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prepare", action="store_true", help="download and make the features")
    parser.add_argument("--jobs", type=int, default=3, help="recordings to prepare at once")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.jobs)
        return
    recordings = load_recordings()
    files = sorted(MODELS.glob("*.joblib"))
    if not files:
        raise SystemExit("No saved models. Run python ml/save-model.py first.")
    print(f"Siena: {len({r.patient for r in recordings})} patients, "
          f"{sum(len(r.seizures) for r in recordings)} seizures, "
          f"{sum(r.hours for r in recordings):.0f} hours, {len(files)} models", flush=True)
    report(*score(recordings, files))


if __name__ == "__main__":
    main()
