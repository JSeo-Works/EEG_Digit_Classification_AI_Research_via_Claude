# EEG digit classification on MindBigData under a strict evaluation protocol

Can a consumer EEG headset tell which digit (0–9) a person is looking at? This repository measures that on the open [MindBigData](https://www.mindbigdata.com/opendb/) "MNIST of Brain Digits" dataset (Emotiv EPOC, 14 channels, one person, about 65,000 two-second trials), with an evaluation designed to keep information from leaking between training and evaluation data.

Published accuracies for this 10-class task range from chance level to above 90%. The results we could check against a paper's full text or public code were between about 10% and 21%. This project measures the task again under strict rules, and shows on the same data how much the evaluation protocol can change the score.

The research questions and decisions came from a human project owner. The literature survey, the code, the experiments and the drafts were produced by an AI coding agent (Claude Code) under the owner's review. A side experiment compares this guided setup with the same AI working alone.

The full write-up is in [REPORT.md](REPORT.md).

## Main result

Test set: 9,727 trials, the last 15% of the recording for every digit, scored once. Metric: balanced accuracy. Chance is 10%.

| Model | Test | 95% interval |
|---|---|---|
| **TAPNet**, a small CNN designed in this project (4,518 parameters, 5-seed ensemble) | **22.4%** | 21.6–23.2% |
| TAPNet + LDA, probabilities averaged | 21.5% | 20.7–22.4% |
| Shrinkage LDA on 500 selected features | 17.9% | 17.1–18.6% |

![Final candidates on the test set](results/test/test_candidates_EP.png)

## What we found

- **A small CNN beats the best linear model by 4.5 points** (95% interval 3.7–5.4). The ensemble scored 22.5% on validation and 22.4% on the test set.
- **Leaky evaluation can multiply the score.** On the same data, splitting single-channel rows at random lets a 1-nearest-neighbour model reach 48.6%; split by trial, the same model scores 10.2%. Keeping only the trials that resemble their own digit's average, a filter that uses the labels, gives 32.0% on the roughly 4% of trials that remain, against 11.9% when the filter is applied to the training data only.
- **Most of the signal survives removing eye-movement proxies.** With the proxies regressed out and the four channels next to the eyes dropped, 86% of the above-chance accuracy remains on the test set. What is lost concerns mainly the digits 5 and 7. This is a proxy-based control, not a clean separation of brain and eye signals.
- **The task is far from usable.** Recall is 22–44% for the digits 0, 1, 4, 5 and 7 and 18% for digit 6; the digits 2, 3, 8 and 9 are found only 8–11% of the time, which is chance level.
- **An AI working alone was honest but shallower.** Four independent AI runs, given only the training data and one sentence of instruction, reported 15–20% and their numbers held up on data they had never seen. Two of them were told to reach 80% and refused to inflate the score. The guided project reached 22.5% on the same data, with far more time and with model selection on that data.

![The same data and model, scored with and without a leak](results/leakage_EP.png)

![AI alone vs this project](results/extra/free_runs_EP.png)

## Repository layout

| Path | Contents |
|---|---|
| [REPORT.md](REPORT.md) | Methods, results, controls, limitations |
| `src/` | The analysis code (see the code map at the end of the report) |
| `results/` | Result summaries (JSON), figures, trained model weights, validation and test probabilities |
| `scripts/bootstrap.sh` | Creates the environment, downloads the dataset, verifies checksums, converts it to per-trial arrays |
| `data/README.md` | Data source, checksums and licence |
| [LICENSE](LICENSE) | Licence of this repository |

## Reproducing

```bash
./scripts/bootstrap.sh
```

The script installs the pinned packages (CPU build of PyTorch), downloads the four MindBigData archives from the source site, checks their SHA-256 sums and builds the per-trial arrays. Most scripts in `src/` have a usage line in their header. The results were produced with Python 3.13 on a 4-core Linux machine; no GPU was used. The scripts have been run on Linux only (the parallel code relies on the fork start method, the bootstrap script on `sha256sum`).

## Licence

Copyright (c) 2026 Jungryul Seo, Ph.D.

- Code, documents, figures and model weights: **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)** (see [LICENSE](LICENSE)). You may share and adapt them for non-commercial purposes, with attribution.
- Per-trial files derived from MindBigData (`results/phase2/probs/`, `results/extra/*.npy`, `results/test/test_proba_EP.npz`): **ODbL 1.0**, the licence of the source database.

## Data

- Data: **MindBigData, "The MNIST of Brain Digits"**, David Vivancos, <https://www.mindbigdata.com/opendb/>. Vivancos & Cuesta, "MindBigData 2022: A Large Dataset of Brain Signals", arXiv:2212.14746.
- The database is made available under the [Open Database License (ODbL) 1.0](http://opendatacommons.org/licenses/odbl/1.0/); rights in individual contents are licensed under the [Database Contents License (DbCL) 1.0](http://opendatacommons.org/licenses/dbcl/1.0/).
- The raw data is not redistributed here. The tables, figures and summary numbers in this repository were produced from that database.
