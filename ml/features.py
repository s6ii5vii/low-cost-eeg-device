"""Turn one raw recording into features. Used by extract-features.py and train.py."""
import mne
import numpy as np

from layouts import ALL_18
from recordings import DATA, seizure_times

FEATURES = DATA / "features"
WINDOW = 4  # seconds
RATE = 256  # samples per second in every CHB-MIT recording
BANDS = {  # Hz
    "delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45),
}
N_FEATURES = len(BANDS) + 1  # the bands plus line length


def window_features(signal):
    """signal: channels x samples, in microvolts. Returns windows x channels x features."""
    size = WINDOW * RATE
    n = signal.shape[1] // size
    x = signal[:, : n * size].reshape(len(signal), n, size)
    x = x - x.mean(axis=2, keepdims=True)
    freqs = np.fft.rfftfreq(size, 1 / RATE)

    power = np.abs(np.fft.rfft(x * np.hanning(size), axis=2)) ** 2 / size
    out = [power[:, :, (freqs >= lo) & (freqs < hi)].mean(axis=2) for lo, hi in BANDS.values()]

    # Line length, after removing drift and mains hum (60 Hz in this dataset).
    spectrum = np.fft.rfft(x, axis=2)
    spectrum[:, :, (freqs < 0.5) | (freqs > 45)] = 0
    clean = np.fft.irfft(spectrum, n=size, axis=2)
    out.append(np.abs(np.diff(clean, axis=2)).mean(axis=2))

    # Logs, because the raw values span several orders of magnitude.
    return np.log10(np.stack(out, axis=2) + 1e-3).transpose(1, 0, 2).astype(np.float32)


def recording_features(path):
    """Return windows x channels x features, or None if a standard channel is missing."""
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    # T8-P8 appears twice in most files; MNE calls the first copy T8-P8-0.
    names = [c if c in raw.ch_names else f"{c}-0" for c in ALL_18]
    if any(n not in raw.ch_names for n in names):
        return None
    if raw.info["sfreq"] != RATE:
        raise ValueError(f"{path.name} is not sampled at {RATE} Hz")
    picks = sorted(raw.ch_names.index(n) for n in names)
    order = [picks.index(raw.ch_names.index(n)) for n in names]  # back to ALL_18 order
    # Ten minutes at a time, because some recordings are 4 hours long.
    chunk = 150 * WINDOW * RATE
    last = raw.n_times // (WINDOW * RATE) * (WINDOW * RATE)
    return np.concatenate([
        window_features(raw.get_data(picks=picks, start=a, stop=min(a + chunk, last))[order] * 1e6)
        for a in range(0, last, chunk)
    ])


def process(path):
    out = FEATURES / f"{path.stem}.npz"
    if out.exists():
        return f"{path.stem}: already done"
    features = recording_features(path)
    if features is None:
        return f"{path.stem}: SKIPPED, does not have the 18 standard channels"
    try:
        seizures = seizure_times(path.stem)
    except ValueError:
        seizures = []  # a few chb24 files are not in the summary; none has a marked seizure
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as f:  # write then rename, so a stopped run leaves no broken file
        np.savez(f, features=features, seizures=np.array(seizures, dtype=int).reshape(-1, 2))
    tmp.replace(out)
    return f"{path.stem}: {len(features)} windows, {len(seizures)} seizure(s)"
