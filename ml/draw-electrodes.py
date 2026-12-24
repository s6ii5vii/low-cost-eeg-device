"""Draw the 10 electrodes, and the 8 channels they make, for the README.

Run from anywhere:
    python ml/draw-electrodes.py

Saves a light and a dark version in ml/figures/. The positions follow the 10-20 system,
the standard way to place EEG (electroencephalography) electrodes. The signals are real.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from layouts import ALL_18, LAYOUTS, electrodes
from recordings import DATA, ROOT

FIGURES = ROOT / "ml" / "figures"
CHANNELS = LAYOUTS["sides8"]
RECORD, START, SECONDS = "chb01_03", 1801, 6  # a calm stretch, long before the seizure
ROW = 135  # microvolts between two signals

THEMES = {
    "light": dict(back="#ffffff", ink="#1f2328", muted="#59636e", head="#f4f6f8",
                  outline="#8c959f", spare="#afb8c1", left="#1b64be", right="#bc4c00"),
    "dark": dict(back="#0d1117", ink="#e6edf3", muted="#9198a1", head="#161b22",
                 outline="#6e7681", spare="#545d68", left="#6aabf1", right="#f0883e"),
}

# Angle from the nose and distance from the top of the head, both in degrees.
# The rim of the drawing is 90 degrees from the top.
RING = {"FP1": -18, "F7": -54, "T7": -90, "P7": -126, "O1": -162,
        "FP2": 18, "F8": 54, "T8": 90, "P8": 126, "O2": 162}
MIDDLE = {"FZ": (0, 36), "CZ": (0, 0), "PZ": (180, 36), "C3": (-90, 36), "C4": (90, 36)}
HALFWAY = {"F3": ("F7", "FZ"), "F4": ("F8", "FZ"), "P3": ("P7", "PZ"), "P4": ("P8", "PZ")}


def on_head(angle, down):
    """A point on a round head: x to the right, y to the nose, z up."""
    a, d = np.radians([angle, down])
    return np.array([np.sin(d) * np.sin(a), np.sin(d) * np.cos(a), np.cos(d)])


def flat(point):
    """The same point on paper, seen from above."""
    down = np.arccos(np.clip(point[2], -1, 1)) / (np.pi / 2)
    size = np.hypot(point[0], point[1])
    return point[:2] / size * down if size > 1e-9 else np.zeros(2)


def positions():
    """Where each of the 19 standard electrodes goes on the drawing."""
    head = {name: on_head(angle, 72) for name, angle in RING.items()}
    head |= {name: on_head(*where) for name, where in MIDDLE.items()}
    for name, (a, b) in HALFWAY.items():
        middle = head[a] + head[b]
        head[name] = middle / np.linalg.norm(middle)
    return {name: flat(point) for name, point in head.items()}


def signals():
    """The 8 channels in microvolts, filtered to 0.5-40 Hz for viewing only."""
    raw = mne.io.read_raw_edf(DATA / RECORD.split("_")[0] / f"{RECORD}.edf", verbose="ERROR")
    # CHB-MIT lists T8-P8 twice, and MNE renames the copies.
    raw.pick([c if c in raw.ch_names else f"{c}-0" for c in CHANNELS])
    raw.load_data(verbose="ERROR").filter(0.5, 40, verbose="ERROR")
    data, times = raw.get_data(tmin=START, tmax=START + SECONDS, return_times=True)
    order = [raw.ch_names.index(c if c in raw.ch_names else f"{c}-0") for c in CHANNELS]
    return times - START, data[order] * 1e6


def badge(ax, x, y, number, color, theme):
    """The small numbered disc that marks a channel in both halves of the drawing."""
    ax.plot(x, y, "o", ms=17, color=color, mec=theme["back"], mew=1.6, zorder=6, clip_on=False)
    ax.text(x, y, str(number), color=theme["back"], size=10, weight="bold",
            ha="center", va="center_baseline", zorder=7)


def draw_head(ax, theme):
    where = positions()
    line = dict(ec=theme["outline"], lw=1.8, joinstyle="round", capstyle="round")

    # Ears and nose first, so that the head covers where they join it.
    curve, move = Path.CURVE4, Path.MOVETO
    for side in (-1, 1):
        ear = np.array([(0.97, 0.20), (1.08, 0.30), (1.13, 0.16), (1.10, 0.02),
                        (1.09, -0.10), (1.11, -0.26), (0.96, -0.20)]) * (side, 1)
        ax.add_patch(PathPatch(Path(ear, [move] + [curve] * 6), fc=theme["head"], **line))
    nose = [(-0.17, 0.96), (-0.09, 1.06), (-0.07, 1.17), (0, 1.17),
            (0.07, 1.17), (0.09, 1.06), (0.17, 0.96)]
    ax.add_patch(PathPatch(Path(nose, [move] + [curve] * 6), fc=theme["head"], **line))
    ax.add_patch(plt.Circle((0, 0), 1, fc=theme["head"], ec=theme["outline"], lw=1.8))

    used = electrodes("sides8")
    for name in sorted({e for pair in ALL_18 for e in pair.split("-")} - used):
        ax.plot(*where[name], "o", ms=7.5, color=theme["spare"])

    for number, pair in enumerate(CHANNELS, 1):
        a, b = (RING[e] for e in pair.split("-"))
        color = theme["left"] if a < 0 else theme["right"]
        arc = np.radians(np.linspace(a, b, 60))
        ax.plot(0.8 * np.sin(arc), 0.8 * np.cos(arc), color=color, lw=5, zorder=3)
        middle = np.radians((a + b) / 2)
        badge(ax, 0.8 * np.sin(middle), 0.8 * np.cos(middle), number, color, theme)

    for name in used:
        color = theme["left"] if RING[name] < 0 else theme["right"]
        ax.plot(*where[name], "o", ms=30, mfc=theme["back"], mec=color, mew=2.4, zorder=4)
        ax.text(*where[name], name, size=10, weight="bold", color=theme["ink"],
                ha="center", va="center_baseline", zorder=5)

    for x, y, text, color in ((0, 1.27, "Front", "muted"), (0, -1.12, "Back", "muted"),
                              (-0.98, 0.80, "Left", "left"), (0.98, 0.80, "Right", "right")):
        ax.text(x, y, text, size=10, color=theme[color], ha="center", va="center")

    # Key
    y = -1.38
    ax.plot(-1.13, y, "o", ms=11, mfc=theme["back"], mec=theme["ink"], mew=1.8)
    ax.text(-1.03, y, "Electrode", size=9, color=theme["ink"], va="center_baseline")
    ax.plot([-0.55, -0.35], [y, y], color=theme["ink"], lw=5, solid_capstyle="butt")
    ax.text(-0.29, y, "Channel", size=9, color=theme["ink"], va="center_baseline")
    ax.plot(0.24, y, "o", ms=7.5, color=theme["spare"])
    ax.text(0.31, y, "Extra ones for 18 channels", size=9, color=theme["ink"], va="center_baseline")

    ax.set(xlim=(-1.28, 1.28), ylim=(-1.47, 1.36), aspect="equal")
    ax.axis("off")


def draw_signals(ax, theme):
    times, data = signals()
    rows = [-k - (0.75 if k > 3 else 0) for k in range(8)]
    for number, (pair, row, signal) in enumerate(zip(CHANNELS, rows, data), 1):
        color = theme["left"] if number < 5 else theme["right"]
        first, second = pair.split("-")
        badge(ax, -1.82, row, number, color, theme)
        ax.text(-1.52, row, f"{first} \N{MINUS SIGN} {second}", size=10, color=theme["ink"],
                va="center_baseline")
        ax.plot(times, row + (signal - signal.mean()) / ROW, color=color, lw=0.95)
    for row, text, color in ((rows[0], "Left side", "left"), (rows[4], "Right side", "right")):
        ax.text(-1.95, row + 0.62, text, size=10, color=theme[color], va="center")

    # Scale: 1 second across, 100 microvolts up
    x, y = SECONDS - 1, rows[-1] - 1.55
    ax.plot([x, x, x + 1], [y + 100 / ROW, y, y], color=theme["ink"], lw=1.6,
            solid_joinstyle="miter")
    ax.text(x + 0.5, y - 0.14, "1 second", size=9, color=theme["ink"], ha="center", va="top")
    ax.text(x - 0.1, y + 50 / ROW, "100 µV", size=9, color=theme["ink"], ha="right", va="center")

    ax.set(xlim=(-2.05, SECONDS), ylim=(y - 0.55, 1.0))
    ax.axis("off")


def draw(theme):
    fig = plt.figure(figsize=(9.8, 5.5), facecolor=theme["back"])
    draw_head(fig.add_axes([0.01, 0.0, 0.46, 0.91]), theme)
    draw_signals(fig.add_axes([0.52, 0.0, 0.455, 0.91]), theme)
    for x, text in ((0.03, "10 electrodes on the head"),
                    (0.527, "8 channels: one electrode minus the next")):
        fig.text(x, 0.945, text, size=12.5, weight="bold", color=theme["ink"], va="center")
    return fig


def main():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in ("Inter", "Segoe UI", "Arial", "DejaVu Sans") if f in installed]
    plt.rcParams.update({"font.family": fonts, "svg.fonttype": "path", "svg.hashsalt": "eeg"})
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        out = FIGURES / f"electrodes-{name}.svg"
        draw(theme).savefig(out, facecolor=theme["back"], metadata={"Date": None})
        print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
