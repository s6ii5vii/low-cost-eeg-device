# Seizure detection with 10 electrodes and 8 channels

This folder answers four questions with public recordings. The results are summed up in the [main README](../README.md), and every table is in `results/`.

| Question | Script | Main table in `results/` |
|---|---|---|
| How much do we lose with 10 electrodes (8 channels) instead of 19 (18 channels)? | `train.py` | `comparison-boosting.csv`, `final-boosting.csv` |
| Which placement of the 8 channels is best? | `compare-placements.py`, `rank-placements.py` | `placements.csv`, `all-70-placements.csv` |
| Do neural networks do better? | `train-networks.py` | `five-groups-*.csv` |
| Does it work at another hospital? | `save-model.py`, `test-siena.py` | `siena.csv` |

## Setup

Run everything from the repo root. The dataset is about 46 GB and is not stored in Git.

```
pip install awscli -r ml/requirements.txt
aws s3 sync --no-sign-request s3://physionet-open/chbmit/1.0.0/ ./data/
```

`requirements.txt` asks for scikit-learn 1.6.1, because the saved models may not open in other versions. That version needs Python 3.9 to 3.13.

## Run

```
python ml/plot-seizure.py        # look at one seizure
python ml/extract-features.py    # step 1: recordings to features (chb01 to chb05)
python ml/train.py               # step 2: compare the layouts
```

Add `--patients all` to step 1 to process everyone, as in the published results. Finished recordings are skipped, so it can be stopped and restarted.

`plot-seizure.py` makes this picture. Before the seizure the signals are small. During it they grow, most of all on the right side of the head.

![One 40-second seizure on the 8 chosen channels, with 20 seconds before and after it](figures/chb01-03-seizure1-8ch.png)

`python ml/draw-electrodes.py` makes the drawing of the head in the main README.

### Electrode placements

```
python ml/compare-placements.py            # about 3 hours, can be stopped and restarted
python ml/compare-placements.py --report   # only remake the tables and chart
```

`python ml/rank-placements.py` is a quicker test that ranks all 70 placements with matching left and right channels. Its table is `ml/results/all-70-placements.csv`.

`compare-placements.py` trains and tests exactly like `train.py`, on the same 18 children, and also records which seizures each placement caught, at four limits on false alarms. It writes `placements.png` and four tables to `ml/results/`.

![Seizures caught by each electrode placement, overall and for each patient](results/placements.png)

### Neural networks

These need a graphics card, so they run on Google Colab. `prepare-signals.py` downloads any recording that is not in `data/`, so nothing has to be uploaded.

```
git clone https://github.com/ycq091044/BIOT.git ../BIOT
pip install linear-attention-transformer
python ml/prepare-signals.py                             # the 8 side channels at 200 Hz
python ml/train-networks.py --model cnn                  # small network, trained from scratch
python ml/train-networks.py --model biot                 # network already trained on hospital EEG
python ml/train-networks.py --model boosting             # gradient boosting, on the same groups
python ml/train-networks.py --model boosting+biot        # average of two finished models
```

These use 5 groups of children instead of leaving out one child at a time, so their scores should only be compared with each other, not with `train.py`.

### Finished model and a second hospital

```
python ml/save-model.py             # train on all of CHB-MIT and save, in ml/models/
python ml/test-siena.py --prepare   # stream the Siena recordings (22 GB) and keep the features
python ml/test-siena.py             # score the saved models on Siena
```

The Siena Scalp EEG Database has 14 adults from another hospital. It is only used for testing: the models and the alarm level come from CHB-MIT alone, and nothing is changed after seeing the results. `ml/siena-seizures.csv` holds the seizure times, with a note where the dataset's own lists had a mistake. `ml/siena-test.ipynb` runs all of this on Google Colab.

## Method

- **Windows:** 4 seconds each, labelled seizure if at least half the window is inside a marked seizure.
- **Features:** power in 5 frequency bands plus line length, for each channel, scaled to that recording's usual level. The scaling uses the whole recording, so a live device would need a running version.
- **Model:** gradient boosting, with the same settings for every layout. It also sees how each channel has changed from the previous 2 minutes, its average over the last 12 seconds, and the strongest channels wherever they are on the head. The first model, a random forest that sees one window at a time, is still there as `python ml/train.py --model forest`.
- **Testing:** each child is tested by a model trained only on other children. chb01 and chb21 are the same child, so they stay together.
- **Alarm level:** chosen on the training children to aim for 1 false alarm per hour, then applied to the test child.
- **Caught:** an alarm sounds between the start of the seizure and 60 seconds after it ends.
- **Kept aside:** chb19, chb20, chb22, chb23 and chb24 were only used by `python ml/train.py --final`, once, at the end. After that, `save-model.py` trains the finished models on everyone.
- **Final test:** `python ml/train.py --final --seeds 3 --layouts all18 sides8`. It has been run, so running it again after changing anything would not be a fair test.
- **Left out:** chb12_27, chb12_28 and chb12_29, which were recorded with a different set of channels.

The layouts are listed in `ml/layouts.py`.
