"""Where the dataset lives, and when each seizure happens."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def seizure_times(record):
    """Return [(start, end), ...] in seconds, read from the patient's summary file."""
    patient = record.split("_")[0][:5]
    text = (DATA / patient / f"{patient}-summary.txt").read_text()
    for block in text.split("File Name:")[1:]:
        if block.split()[0] == f"{record}.edf":
            starts = re.findall(r"Seizure.*Start Time:\s*(\d+)", block)
            ends = re.findall(r"Seizure.*End Time:\s*(\d+)", block)
            return [(int(s), int(e)) for s, e in zip(starts, ends)]
    raise ValueError(f"{record} is not listed in {patient}-summary.txt")
