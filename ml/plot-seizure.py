"""Load one CHB-MIT recording, cut it to 8 channels and plot a seizure.

Run from anywhere:
    python ml/plot-seizure.py
    python ml/plot-seizure.py --record chb01_04

EEG = electroencephalography; EDF = European Data Format (the recording files).
"""
import argparse

import matplotlib.pyplot as plt
import mne
import numpy as np

from recordings import DATA, ROOT, seizure_times

FIGURES = ROOT / "ml" / "figures"

# Eight bipolar pairs (each channel is one electrode minus its neighbour).
# Front to back over the left side, then the right side.
# F = frontal, FP = frontal pole, C = central, P = parietal, O = occipital.
# Odd numbers are on the left of the head, even numbers on the right.
CHANNELS_8 = [
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
]


def load_record(record):
    """Load every channel of one recording."""
    path = DATA / record.split("_")[0][:5] / f"{record}.edf"
    # CHB-MIT lists T8-P8 twice; MNE renames the copies, which is harmless here.
    return mne.io.read_raw_edf(path, preload=True, verbose="ERROR")


def reduce_to_8(raw):
    """Return a copy with only CHANNELS_8, in that order."""
    missing = [c for c in CHANNELS_8 if c not in raw.ch_names]
    if missing:
        raise ValueError(f"Recording has no channel(s): {missing}")
    return raw.copy().pick(CHANNELS_8)


def plot_channels(raw, start, end, title, out, pad=20, spacing=300):
    """Plot from `pad` seconds before the seizure to `pad` seconds after it."""
    # Filter a copy for viewing only: 0.5-40 Hz removes drift and mains hum.
    view = raw.copy().filter(0.5, 40, verbose="ERROR")
    t0, t1 = max(0, start - pad), min(raw.times[-1], end + pad)
    data, times = view.get_data(tmin=t0, tmax=t1, return_times=True)
    data = data * 1e6  # volts to microvolts
    offsets = -np.arange(len(data)) * spacing

    fig, ax = plt.subplots(figsize=(14, 1.5 + 0.6 * len(data)))
    ax.axvspan(start, end, color="tab:red", alpha=0.15, label="Marked seizure")
    ax.plot(times, data.T + offsets, color="black", linewidth=0.5)
    ax.set_yticks(offsets, raw.ch_names)
    ax.set_ylim(offsets[-1] - spacing, spacing)
    ax.set_xlim(t0, t1)
    ax.set_xlabel("Time in recording (seconds)")
    ax.set_title(f"{title} (channels spaced {spacing} µV apart)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"Saved {out.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", default="chb01_03")
    parser.add_argument("--no-show", action="store_true", help="save the plots without opening them")
    args = parser.parse_args()

    seizures = seizure_times(args.record)
    if not seizures:
        raise SystemExit(f"{args.record} has no marked seizure. Try chb01_03 or chb01_04.")

    raw = load_record(args.record)
    raw8 = reduce_to_8(raw)
    print(f"{args.record}: {len(raw.ch_names)} channels, {raw.info['sfreq']:.0f} Hz, "
          f"{raw.times[-1] / 60:.0f} minutes")
    print(f"Kept 8: {', '.join(raw8.ch_names)}")

    FIGURES.mkdir(parents=True, exist_ok=True)
    for i, (start, end) in enumerate(seizures, 1):
        print(f"Seizure {i}: {start}-{end} s ({end - start} s long)")
        for name, r in (("all", raw), ("8ch", raw8)):
            plot_channels(r, start, end, f"{args.record}, seizure {i}, {len(r.ch_names)} channels",
                          FIGURES / f"{args.record}-seizure{i}-{name}.png".replace("_", "-"))
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
