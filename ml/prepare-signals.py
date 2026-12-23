"""Get the 8 side channels ready for the neural networks.

    python ml/prepare-signals.py
    python ml/prepare-signals.py --final      (also the five kept-aside patients)

For every recording: keeps the 8 side channels, resamples them from 256 to 200 Hz,
and saves them in data/signals/. It also makes the features that the gradient
boosting model uses. A recording that is not in data/ is downloaded from
PhysioNet's public Amazon mirror and deleted once it has been processed, so this
runs on Google Colab without Google Drive. Finished recordings are skipped.
"""
import argparse
import shutil
import time
import urllib.request

import mne
import numpy as np
from joblib import Parallel, delayed
from scipy.signal import resample_poly

from features import FEATURES, process
from layouts import FINAL_PATIENTS, LAYOUTS
from recordings import DATA

MIRRORS = [
    "https://physionet-open.s3.amazonaws.com/chbmit/1.0.0",
    "https://physionet.org/files/chbmit/1.0.0",  # slower, only used if Amazon fails
]
SIGNALS = DATA / "signals"
UNIT = 0.1  # microvolts per step in the saved whole numbers


def download(name, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    problem = None
    for wait in (0, 5, 15):
        time.sleep(wait)
        for mirror in MIRRORS:
            url = f"{mirror}/{name.replace('+', '%2B')}"  # chb02_16+ has a plus in its name
            try:
                with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                part.replace(path)
                return
            except OSError as error:
                problem = error
    raise RuntimeError(f"could not download {name}: {problem}")


def side_channels(path):
    """Return the 8 side channels at 200 Hz as whole numbers, or None if one is missing."""
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    # T8-P8 appears twice in most files; MNE calls the first copy T8-P8-0.
    names = [c if c in raw.ch_names else f"{c}-0" for c in LAYOUTS["sides8"]]
    if any(n not in raw.ch_names for n in names):
        return None
    rows = []
    for n in names:
        x = raw.get_data(picks=[n])[0] * 1e6 / UNIT
        rows.append(np.clip(np.round(resample_poly(x, 25, 32)), -32767, 32767).astype(np.int16))
    return np.stack(rows)


def prepare(name):
    path = DATA / name
    out = SIGNALS / f"{path.stem}.npy"
    if out.exists() and (FEATURES / f"{path.stem}.npz").exists():
        return f"{path.stem}: already done"
    ours = not path.exists()  # only delete what this script downloaded
    if ours:
        try:
            download(name, path)
        except RuntimeError as error:
            return f"FAILED, {error}"
    try:
        signal = side_channels(path)
        if signal is None:
            return f"{path.stem}: SKIPPED, does not have the side channels"
        process(path)
        tmp = out.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.save(f, signal)
        tmp.replace(out)
        return f"{path.stem}: {signal.shape[1] / 200 / 60:.0f} minutes"
    finally:
        if ours:
            path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final", action="store_true", help="also prepare the kept-aside patients")
    parser.add_argument("--jobs", type=int, default=4, help="recordings to process at once")
    args = parser.parse_args()

    SIGNALS.mkdir(parents=True, exist_ok=True)
    FEATURES.mkdir(parents=True, exist_ok=True)
    if not (DATA / "RECORDS").exists():
        download("RECORDS", DATA / "RECORDS")
    names = (DATA / "RECORDS").read_text().split()
    if not args.final:
        names = [n for n in names if n.split("/")[0] not in FINAL_PATIENTS]
    for patient in sorted({n.split("/")[0] for n in names}):
        if not (DATA / patient / f"{patient}-summary.txt").exists():
            download(f"{patient}/{patient}-summary.txt", DATA / patient / f"{patient}-summary.txt")

    start = time.time()
    results = Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
        delayed(prepare)(n) for n in names)
    failed = 0
    for i, message in enumerate(results, 1):
        failed += message.startswith("FAILED")
        if "SKIPPED" in message or "FAILED" in message or i % 20 == 0 or i == len(names):
            print(f"[{i}/{len(names)}] {message}, {(time.time() - start) / 60:.1f} minutes so far",
                  flush=True)
    print(f"{failed} failed. Run this again to retry them." if failed else "All recordings ready.")


if __name__ == "__main__":
    main()
