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

from layouts import LAYOUTS
from recordings import DATA, ROOT, seizure_times

FIGURES = ROOT / "ml" / "figures"

# The 8 channels chosen for the device (see layouts.py). Each one is an electrode
# minus its neighbour: front to back along the left side, then the right side.
CHANNELS_8 = LAYOUTS["sides8"]
LEFT, RIGHT, INK, MUTED = "#1b64be", "#bc4c00", "#1f2328", "#59636e"


def load_record(record):
    """Load every channel of one recording."""
    path = DATA / record.split("_")[0][:5] / f"{record}.edf"
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    # CHB-MIT lists T8-P8 twice, and MNE renames the copies. Drop the second one.
    if "T8-P8-0" in raw.ch_names:
        raw.drop_channels("T8-P8-1").rename_channels({"T8-P8-0": "T8-P8"})
    return raw


def reduce_to_8(raw):
    """Return a copy with only CHANNELS_8, in that order."""
    missing = [c for c in CHANNELS_8 if c not in raw.ch_names]
    if missing:
        raise ValueError(f"Recording has no channel(s): {missing}")
    return raw.copy().pick(CHANNELS_8)


def side_color(channel):
    """Blue for the left of the head, orange for the right, grey for the middle."""
    last = channel.split("-")[0][-1]
    return (LEFT if int(last) % 2 else RIGHT) if last.isdigit() else MUTED


def plot_channels(raw, start, end, title, out, pad=20, spacing=600):
    """Plot from `pad` seconds before the seizure to `pad` seconds after it."""
    # Filter a copy for viewing only: 0.5-40 Hz removes drift and mains hum.
    view = raw.copy().filter(0.5, 40, verbose="ERROR")
    t0, t1 = max(0, start - pad), min(raw.times[-1], end + pad)
    data, times = view.get_data(tmin=t0, tmax=t1, return_times=True)
    data = data * 1e6  # volts to microvolts
    times = times - start  # so that 0 is the start of the seizure
    rows = -np.arange(len(data)) * spacing
    top, bottom = spacing * 1.35, rows[-1] - spacing

    fig, ax = plt.subplots(figsize=(11, 1.5 + 0.65 * len(data)), layout="constrained")
    ax.axvspan(0, end - start, color="#cf222e", alpha=0.10, lw=0)
    ax.text((end - start) / 2, top, f"Marked seizure, {end - start} seconds", color="#a40e26",
            size=11, weight="bold", ha="center", va="bottom")
    for name, row, signal in zip(raw.ch_names, rows, data):
        ax.plot(times, row + signal, color=side_color(name), lw=0.5)
    ax.set_yticks(rows, raw.ch_names, size=11, color=INK)
    ax.set_ylim(bottom, top)
    ax.set_xlim(times[0], times[-1])
    ax.tick_params(length=0, labelsize=11, labelcolor=INK)
    ax.set_xlabel("Seconds from the start of the seizure", size=11, color=INK)
    ax.set_title(title, size=13, weight="bold", color=INK, loc="left", pad=26)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Scale bar, just outside the right edge
    x = times[-1] + 1
    ax.plot([x, x], [rows[-1], rows[-1] + spacing], color=INK, lw=1.8, clip_on=False)
    ax.text(x + 0.7, rows[-1] + spacing / 2, f"{spacing} µV", size=10, color=INK, va="center")
    fig.savefig(out, dpi=130)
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
            plot_channels(r, start, end, f"{args.record}, seizure {i}, on {len(r.ch_names)} channels",
                          FIGURES / f"{args.record}-seizure{i}-{name}.png".replace("_", "-"))
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
