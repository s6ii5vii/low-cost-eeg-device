# 8-channel experiment

Two questions, using the public CHB-MIT recordings:

1. How much seizure detection do we lose by using 8 channels instead of 18?
2. Which placement of the 8 channels loses the least?

## Setup

Run everything from the repo root. The dataset is about 46 GB and is not stored in Git.

```
pip install awscli -r ml/requirements.txt
aws s3 sync --no-sign-request s3://physionet-open/chbmit/1.0.0/ ./data/
```

## Run

```
python ml/plot-seizure.py        # look at one seizure
python ml/extract-features.py    # step 1: recordings to features (chb01 to chb05)
python ml/train.py               # step 2: compare the layouts
```

Add `--patients all` to step 1 to process everyone. Finished recordings are skipped, so it can be stopped and restarted.

## Method

- **Windows:** 4 seconds each, labelled seizure if at least half the window is inside a marked seizure.
- **Features:** power in 5 frequency bands plus line length, for each channel, scaled to that recording's usual level. The scaling uses the whole recording, so a live device would need a running version.
- **Model:** gradient boosting, with the same settings for every layout. It also sees how each channel has changed from the previous 2 minutes, its average over the last 12 seconds, and the strongest channels wherever they are on the head. The first model, a random forest that sees one window at a time, is still there as `python ml/train.py --model forest`.
- **Testing:** each child is tested by a model trained only on other children. chb01 and chb21 are the same child, so they stay together.
- **Alarm level:** chosen on the training children to aim for 1 false alarm per hour, then applied to the test child.
- **Caught:** an alarm sounds between the start of the seizure and 60 seconds after it ends.
- **Kept aside:** chb19, chb20, chb22, chb23 and chb24 are only used by `python ml/train.py --final`, once, at the end.
- **Left out:** chb12_27, chb12_28 and chb12_29, which were recorded with a different set of channels.

The layouts are listed in `ml/layouts.py`.
