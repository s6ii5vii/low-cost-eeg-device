"""Step 1: turn the raw recordings into a small table of features.

    python ml/extract-features.py                     (chb01 to chb05)
    python ml/extract-features.py --patients all

Each recording is cut into 4-second windows. For all 18 channels, each window
gets 6 numbers: the signal power in 5 frequency bands, and the line length
(how much the signal moves up and down). Results go in data/features/.
Finished recordings are skipped, so you can stop and restart at any time.
"""
import argparse
import time

from joblib import Parallel, delayed

from features import FEATURES, process
from recordings import DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--patients", nargs="+", metavar="PATIENT",
                        default=["chb01", "chb02", "chb03", "chb04", "chb05"],
                        help="for example chb01 chb02, or all")
    parser.add_argument("--jobs", type=int, default=2,
                        help="recordings to process at once (use 1 if you run out of memory)")
    args = parser.parse_args()

    pattern = ["chb[0-9][0-9]"] if args.patients == ["all"] else args.patients
    files = sorted(f for p in pattern for f in DATA.glob(f"{p}/*.edf"))
    if not files:
        raise SystemExit(f"No recordings found for {args.patients} in {DATA}")
    FEATURES.mkdir(exist_ok=True)

    start = time.time()
    results = Parallel(n_jobs=args.jobs, return_as="generator")(delayed(process)(f) for f in files)
    for i, message in enumerate(results, 1):
        print(f"[{i}/{len(files)}] {message}", flush=True)
    print(f"Finished in {(time.time() - start) / 60:.1f} minutes. Next: python ml/train.py")


if __name__ == "__main__":
    main()
