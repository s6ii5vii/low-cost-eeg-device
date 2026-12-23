"""The channel layouts being compared, and the patients kept aside.

Each channel is a bipolar pair: one electrode minus its neighbour.
FP = frontal pole, F = frontal, T = temporal, C = central, P = parietal,
O = occipital, Z = midline. Odd numbers are left, even numbers are right.
"""

# The 18 standard pairs. Every usable CHB-MIT recording has all of them.
ALL_18 = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]

LAYOUTS = {
    "all18": ALL_18,
    # 10 electrodes, over the top of the head
    "top8": ["FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2"],
    # 10 electrodes, over the temporal lobes
    "sides8": ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP2-F8", "F8-T8", "T8-P8", "P8-O2"],
    # 12 electrodes
    "mixed8": ["F7-T7", "T7-P7", "F3-C3", "C3-P3", "F8-T8", "T8-P8", "F4-C4", "C4-P4"],
    # 16 electrodes, none shared
    "separate8": ["FP1-F7", "T7-P7", "F3-C3", "P3-O1", "FP2-F8", "T8-P8", "F4-C4", "P4-O2"],
    # 10 electrodes, over the back half of the head. One of the best of all 70 placements in
    # rank-placements.py, but only on the 18 children, and found after the final test.
    "back8": ["T7-P7", "P7-O1", "C3-P3", "P3-O1", "T8-P8", "P8-O2", "C4-P4", "P4-O2"],
}

# Kept out of every experiment until the very end (train.py --final).
FINAL_PATIENTS = ["chb19", "chb20", "chb22", "chb23", "chb24"]

# chb21 is the same child as chb01, recorded later, so they must stay together.
SAME_CHILD = {"chb21": "chb01"}


def electrodes(layout):
    """Return the set of electrodes a layout needs."""
    return {e for pair in LAYOUTS[layout] for e in pair.split("-")}
