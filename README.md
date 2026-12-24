# Low-Cost 8-Channel EEG For Rural Ghana

A low-cost, portable EEG (electroencephalography, the recording of brain activity) device to support neurological assessment in rural Ghana. It uses 10 electrodes on the head to record 8 channels. It will record offline and sync over Bluetooth, so that a specialist somewhere else can review the recording. The software marks moments that might be seizures, to show the specialist where to look first.

**Main result so far:** in three tests on public recordings, our 10 electrodes (8 channels) caught almost as many seizures as the usual 19 electrodes (18 channels): about 53% for both, 87% against 93%, and 84% against 88%.

**This is a research project, not a diagnostic device.** The software misses some seizures and raises false alarms, so it cannot replace a specialist reading the recording.

## Where the project is

| Stage | Status |
|---|---|
| Find out whether 10 electrodes and 8 channels are enough, using public recordings | Done |
| Build the device (ADS1299 and ESP32-S3) | Next |
| Record our own data, with ethics approval, consent and clinical supervision | Planned |
| Test the software on our own recordings | Planned |

## Technicalities

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="ml/figures/electrodes-dark.svg">
  <img src="ml/figures/electrodes-light.svg" alt="A head seen from above with 10 electrodes, 5 down each side. Neighbouring electrodes are joined to make 4 channels on each side, and the 8 signals they give are shown next to it.">
</picture>

*The head is seen from above. The signals are 6 seconds of a real recording from CHB-MIT. The bias electrode is not drawn.*

- **An electrode is a sensor on the head. A channel is a signal.** Each channel is the difference between two electrodes, so 8 channels does not mean 8 electrodes.
- **We get 8 channels from 10 electrodes.** Neighbouring channels share an electrode, so 5 electrodes in a row make 4 channels on each side of the head.
- **8 channels can use up to 16 electrodes.** The ADS1299, the chip that reads the signals, has 16 inputs, two for each channel. It gives 8 channels however many electrodes we connect. We tested 16 separate electrodes, and they were not clearly better than 10, which need fewer parts and less time to put on.
- **There is one more electrode, called the bias.** It does not record a signal. It helps cancel electrical noise from the body and the room.
- **The letters say where an electrode sits:** FP is the very front of the head, F the front, C the centre, T the side, P towards the back, and O the back. Odd numbers are on the left, even numbers are on the right, and Z is the middle line.
- **A seizure is "caught"** if the software raises an alarm between its start and 60 seconds after its end. An alarm at any other time is a **false alarm**.
- **Catching more seizures usually means more false alarms.** That is why the main results give both numbers.
- **Cross-validation** means testing each person with a model that was trained only on the other people.

## Are 10 electrodes enough?

The hospital recordings we used have 19 electrodes, which make 18 standard channels. Using 10 electrodes and 8 channels makes the device cheaper and quicker to put on, but it could miss seizures. We trained a seizure detector on public recordings and tested it on people it had never seen, with both setups.

| Test | People | Seizures | 10 electrodes, 8 channels | 19 electrodes, 18 channels |
|---|---|---|---|---|
| Cross-validation, CHB-MIT | 18 | 148 | 52.5% caught, 1.11 false alarms per hour | 52.7% caught, 1.11 per hour |
| Patients kept aside until the end, CHB-MIT | 5 | 37 | 87.4% caught, 0.70 per hour | 92.8% caught, 0.73 per hour |
| A second hospital, Siena | 14 | 47 | 83.7% caught, 1.90 per hour | 87.9% caught, 1.70 per hour |

Each number is the average of 3 runs. The last two tests were each run once, after the model, the 10 electrodes and the alarm setting had been fixed.

**10 well-placed electrodes are still useful, with a small loss.** On new patients they caught 4 to 5 percentage points fewer seizures than 19 electrodes, which was about 2 seizures in each test.

### What else we found

- **Placement made little difference.** On the 18 cross-validation patients, at about 1 false alarm per hour, none of the four other 8-channel placements we compared in detail, with 10, 12 or 16 electrodes, was clearly better or worse than the one we chose, over the sides of the head ([see the chart](ml/README.md#electrode-placements)).
- **Seizure length mattered much more.** On the same patients, our 10 electrodes caught 83% of seizures longer than 60 seconds, 38% of those between 20 and 60 seconds, and 12% of those under 20 seconds.
- **Bigger models did not help.** On the same groups of patients, gradient boosting caught 80 of 148 seizures, a small convolutional neural network 62, and BIOT, a network already trained on hospital EEG, 32.

### Limits

- Results vary a lot from person to person, and the groups are small.
- False alarms at the second hospital were almost double the target of 1 per hour. Two of the 14 patients caused most of them.
- CHB-MIT is mostly children, and 13 of the 14 Siena patients have temporal lobe seizures, which start close to our electrodes.
- Nothing has been tested on our own hardware yet, or on recordings made in Ghana.

## Planned hardware

- **Analogue front end:** ADS1299, 8 channels, based on the open-source [Low-Cost-EEG](https://github.com/XavierAsghar/Low-Cost-EEG) design
- **Controller:** ESP32-S3, with Bluetooth Low Energy
- **Electrodes:** 10 on the head plus one bias electrode, in two chains

| Side | Channels |
|---|---|
| Left | FP1-F7, F7-T7, T7-P7, P7-O1 |
| Right | FP2-F8, F8-T8, T8-P8, P8-O2 |

## In this repository

| Path | What it is |
|---|---|
| [`ml/`](ml/README.md) | The seizure detection work: how to run it, and how the tests were done |
| `ml/models/` | Saved models. The device should use `sides8-seed0.joblib`, with scikit-learn 1.6.1 |
| `ml/results/` | Every results table and chart |
| `ml/seizure-networks.ipynb` | Neural network runs, on Google Colab |
| `ml/siena-test.ipynb` | The second hospital test, on Google Colab |

The recordings are not stored here. The scripts download them from PhysioNet.

## Data and credits

- **CHB-MIT Scalp EEG Database:** Guttag, J. (2010), PhysioNet, [doi:10.13026/C2K01R](https://doi.org/10.13026/C2K01R). Original work: Shoeb, A. (2009), *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment*, PhD thesis, MIT. Open Data Commons Attribution License v1.0.
- **Siena Scalp EEG Database:** Detti, P. (2020), PhysioNet, [doi:10.13026/5d4a-j060](https://doi.org/10.13026/5d4a-j060). Original work: Detti, P., Vatti, G. and Zabalo Manrique de Lara, G. (2020), *Processes*, 8(7), 846, [doi:10.3390/pr8070846](https://doi.org/10.3390/pr8070846). CC BY 4.0.
- **BIOT:** [github.com/ycq091044/BIOT](https://github.com/ycq091044/BIOT), MIT License.
- **Low-Cost-EEG:** [github.com/XavierAsghar/Low-Cost-EEG](https://github.com/XavierAsghar/Low-Cost-EEG), GNU General Public License v3.

The code in this repository is under the [MIT License](LICENSE).
