# Report: 10-class EEG digit decoding on MindBigData (EPOC)

All accuracies are balanced accuracy (the mean of the per-digit recalls) unless stated otherwise. Chance is 10%. Validation numbers were used to build and compare models; test numbers come from a single final evaluation.

## 1. Summary

- **Final model: TAPNet, 22.4% on the test set** (95% interval 21.6–23.2%; 9,727 trials). TAPNet is a small CNN designed in this project (4,518 parameters); the score is for the ensemble of five seeds (averaged probabilities). The same ensemble scored 22.5% on validation.
- **The best classical model, a shrinkage LDA on 500 selected features, scores 17.9%** on the test set (17.1–18.6%). The CNN is 4.5 points better (3.7–5.4). Averaging the two is worse than the CNN alone.
- **Leaky evaluation inflates the score several times over.** Random splitting of single-channel rows gives 48.6% with a 1-nearest-neighbour model (10.2% when split by trial). Label-based sample cleaning gives 32.0% on the trials that survive it (11.9% when the same filter is applied to the training data only).
- **Removing eye-movement proxies costs little.** 86% of the above-chance accuracy remains on the test set; the loss is concentrated in the digits 5 and 7.
- **Performance is uneven and not usable.** Recall is 22–44% for five digits and 18% for digit 6; the digits 2, 3, 8 and 9 are found only 8–11% of the time, which is chance level.
- **Four AI runs working alone reached 15–20%** on the same validation data, reported their results honestly, and stopped after about an hour each.

## 2. Data and task

| Item | Value |
|---|---|
| Dataset | MindBigData "MNIST of Brain Digits", one person, recorded over almost two years |
| Device | Emotiv EPOC, 14 channels, 128 Hz (main analysis). Insight, Muse and MindWave were analysed for comparison |
| Task | Which digit (0–9) was shown: 10 classes. The non-digit class and binary tasks are excluded |
| Sample | One two-second trial = one sample; the first 250 samples (about 1.95 s) of all channels |
| Trials | 64,845 digit trials: 44,972 training, 9,069 validation, 9,727 test; 1,077 trials fall into the buffers between the sets and are not used |
| Preprocessing | Per trial and channel: remove the mean and the linear trend. No further filtering |

**Reported accuracies.** Published results for this task range from chance to above 90%. Results that we could trace to a paper's full text or to runnable public code were between about 10% and 21% on EPOC, mostly under random splits. As far as we could find, figures above 85% for the 10-class task came without public code, or described a different task (digit versus non-digit), so we could not check them. This survey was compiled by the AI agent from open-access sources and was not confirmed with the authors of the papers; it is therefore not part of this repository.

**Two properties of the dataset** found during the data audit:

- The evoked response does not start with the trial. In the label-free grand average it begins about 300 ms after trial start and peaks near 490 ms, which suggests that the digit appeared a few hundred milliseconds after the recording of a trial began.
- The order of the digits is not uniform. Knowing only the previous digit gives 13.6% accuracy, without any EEG (estimated from the label sequence of all trials). Models must therefore not see neighbouring trials.

## 3. Evaluation protocol

These rules were written down before any accuracy reported here was computed, and were not changed afterwards.

1. **Split by trial.** The 14 channels of a trial never end up in different sets.
2. **Split by time, per digit.** For every digit the trials are taken in their order in the source file, which we take as recording order (the files carry no timestamps; line and event numbers rise with file position), and cut into 70% training, 15% validation and 15% test. A buffer of 100 trials (in overall recording order) separates the sets. The buffer size comes from a label-free measurement: the autocorrelation of per-trial signal variance and offset is 0.67 between neighbouring trials, 0.17 at a distance of 10 trials and about zero at 100.
3. **Everything that is fitted to data is fitted on the training set only:** feature selection, scaling, spatial filters and model weights. Early stopping uses a stop set held out of the training set. Hyperparameters, feature counts and models are compared on the validation set. The test set takes no part in any of this.
4. **The test set is used once,** for a small number of candidates fixed in advance.
5. **Interpretation bands fixed in advance** (for about 9,000 evaluation trials): below 10.7% no signal; 10.7–17% weak but real; 17–30% above the published result the bands were anchored on (16.7%); above 30% audit for leakage before believing it.

## 4. Phase 1: classical machine learning

**Features.** 5,223 features in 29 groups were computed per trial: band power on standard and on 2 Hz / 5 Hz grids, asymmetry, time-domain statistics, wavelets, connectivity, covariance tangent space, ERP waveforms at two resolutions, supervised spatial filters (CSP, xDAWN; fitted with training labels only), and others. Selection inside the training set: drop near-duplicates (5,049 remain), ANOVA F test with false-discovery-rate control at q < 0.05 (1,480 pass), rank by effect size. The largest effect size is η² = 0.024.

**Classifiers.** 35 classifiers (33 from scikit-learn, LightGBM, XGBoost) were tried with default settings on the top 50, 200 and 500 features; the best families were then tuned with Optuna.

| Classifier (top 500 features, default settings) | Validation |
|---|---|
| Linear SVM | 18.7% |
| Ridge | 18.6% |
| LDA | 18.4% |
| Logistic regression | 18.3% |
| RBF SVM | 17.7% |
| Gradient boosting family (HistGradientBoosting, LightGBM, XGBoost) | 15.1–16.2% |
| Random forest, ExtraTrees | 13.2–14.0% |
| k-nearest neighbours | 11.6% |

- **Simple linear models are best, and they agree.** After tuning, LDA and Ridge reach 18.8%, linear SVM 18.7%, logistic regression 18.6%; tuning gains at most 0.5 points. All four choose 500 features. Flexible models fit the training set (up to 100%) and fall behind on validation.
- **Best Phase 1 model:** LDA with shrinkage 0.016 on the top 500 features, **18.8%** on validation.
- **Other periods give slightly less.** A blocked cross-validation over five chronological blocks of the training and validation data gives 17.5 ± 0.2% (xDAWN and CSP, which were fitted with the training labels, are left out; the tangent-space features keep their label-free reference point from the main training set); the validation segment of the main split is 0.6–0.7 points easier than the average block.
- **The information is in the time-locked waveform, not in spectral power.** Feature groups that keep the waveform reach 15–16% on their own (xDAWN 16.0%, fine ERP 15.3%); spectral power groups reach 11–13%. No 2 Hz band between 0 and 44 Hz stands out (best 11.2% against a significance threshold of 11.0%). The most informative single 62.5 ms time bin is the one starting 375 ms after trial start (14.0%), shortly after the onset of the evoked response.
- **Other devices.** Insight (5 channels, 11,650 trials) reaches 14.2%. For Muse (4 channels) and MindWave (1 channel) no feature passes the false-discovery-rate threshold; the best scores without that filter are 11.3% and 11.0%, close to their significance thresholds (11.0% and 10.7%).

Some slow algorithms were run on a 10,000-trial subsample or left out (Gaussian process, for memory); `results/screen_all_EP.json` lists every run.

## 5. Phase 2: deep learning on CPU

**Setup.** Input: the detrended raw waveform, 14 channels × 250 samples, divided per channel by the training standard deviation and clipped at ±20. The last 10% of each digit's training trials (again behind a 100-trial buffer) form a stop set that is used only for early stopping, which leaves 39,966 trials for gradient updates and 4,496 for stopping. Training: AdamW, cosine schedule, batch 256, at most 60 epochs, patience 10. Augmentations (time shift, noise, channel dropout, amplitude scaling) are switched on or off by the search.

**Procedure.** For each model, 30 settings were searched with Optuna (one training seed). The search objective is the validation score of the weights chosen by early stopping, and a setting is abandoned at epoch 10 if its validation score is below the median of the settings finished so far. The three best settings were then retrained with five new seeds, and models are compared on that five-seed mean. Decision rule fixed in advance: deep learning counts as better only if the five-seed mean is at least 1.0 point above the Phase 1 model and the lowest seed is not below it. The fixed-setting stage comprises 141 training runs, about 126 CPU-hours.

| Model | Validation, mean of 5 seeds | Lowest seed |
|---|---|---|
| **TAPNet** (designed here) | **21.4%** | 20.7% |
| EEG-TCNet (re-implemented) | 20.4% | 19.5% |
| ShallowConvNet (re-implemented) | 19.6% | 19.0% |
| LDA, Phase 1 | 18.8% | — |
| EEGNet (re-implemented) | 18.6% | 18.4% |
| Conformer, reduced variant (re-implemented) | 17.3% | 15.8% |
| JTNet (designed here) | 17.0% | 16.8% |

![Deep learning vs the Phase 1 linear model](results/phase2/models_EP.png)

- **TAPNet and EEG-TCNet pass the decision rule.**
- **Search scores are optimistic.** Across the 18 retrained settings, the five-seed mean is on average 0.6 points below the score that won the search, and up to 1.7 points below.
- **The published architectures are re-implementations** written from the papers, with documented differences (no max-norm constraints; a much smaller Conformer), under a budget of 30 settings each. The numbers describe these re-implementations, not the best those architectures can do (see section 8).

**TAPNet.** Three parallel temporal convolutions (125, 250 and 500 ms kernels), a depthwise spatial convolution, a separable convolution, a learned positional embedding, and then attention pooling over time: each head computes, for every trial, softmax weights over time points and returns the weighted sum, followed by a single linear layer. TAPNet was designed with the validation results of the first three searches (EEGNet, EEG-TCNet, JTNet) in view, so its validation score carries more selection optimism than theirs; the test set is the check on that.

**JTNet.** Spatial filters followed by class-specific template waveforms that may shift by a few samples per trial (a low-rank linear model when the allowed shift is zero).

**Ablations** (five paired seeds each):

| Model | With the idea | Without | Difference |
|---|---|---|---|
| TAPNet: attention pooling vs flatten read-out | 21.4% | 18.6% | +2.8 points, 5 of 5 pairs |
| JTNet: shift tolerance vs none | 17.0% | 15.8% | +1.2 points, 5 of 5 pairs |

**Input variants and controls** (TAPNet, best setting, validation, five seeds unless noted):

| Condition | Validation |
|---|---|
| All 14 channels, full trial | 21.4% |
| 250–1,250 ms only | 21.1% |
| Occipito-temporal 6 channels | 17.9% |
| Frontal 8 channels | 15.7% |
| Training labels shuffled (2 seeds) | 10.4% |
| 8 classes, digits 7 and 5 removed (chance 12.5%) | 23.1% |

![What the best model needs](results/phase2/inputs_controls_EP.png)

- **Occlusion.** Zeroing a 125 ms window costs most at 375–500 ms (6.9 points) and 500–625 ms (3.1 points) after trial start. Zeroing one channel costs most for O1 (4.9), O2 (2.5), F8 (1.9), F7 (1.7) and P8 (1.7).
- **Ensembling.** Averaging the probabilities of the five seeds gives 22.5%. Adding the LDA with equal weight gives 21.3%.

## 6. Test-set evaluation

Three candidates, the preprocessing, the metric and the statistics were fixed in writing before the test set was scored. Nothing was fitted or tuned on test trials; the saved model weights were used unchanged. Before scoring, the evaluation script re-computes validation scores and stops if they do not match the recorded ones.

| Candidate | Validation | **Test** | 95% interval | Accuracy | Correct |
|---|---|---|---|---|---|
| 1. LDA (Phase 1 best) | 18.8% | **17.9%** | 17.1–18.6% | 17.8% | 1,731 / 9,727 |
| 2. TAPNet, 5-seed ensemble (mean probability) | 22.5% | **22.4%** | 21.6–23.2% | 22.3% | 2,165 / 9,727 |
| 3. Equal-weight average of 1 and 2 | 21.3% | **21.5%** | 20.7–22.4% | 21.4% | 2,081 / 9,727 |

- Intervals: block bootstrap over contiguous blocks of 100 trials in recording order, 2,000 resamples.
- Significance: exact one-sided binomial test of the number of correct trials against 10%, with Bonferroni correction for three candidates; p < 10⁻¹¹⁹ for all three. The test treats trials as independent; the bootstrap intervals above allow for dependence within blocks.
- TAPNet − LDA: +4.5 points (3.7 to 5.4). Average − TAPNet: −0.9 points (−1.7 to −0.1).
- Single TAPNet seeds score 20.8–21.9% on the test set (mean 21.4%).
- The same run also scored secondary outputs that were specified in advance and not used for the verdict: the single seeds above and the two eye-movement variants of section 7.3.
- `results/test/test_EP.json` holds two sets of validation scores. The validation probabilities saved in Phase 2 are stored as 16-bit floats, and the ensemble score computed from them (22.48%) differs in the second decimal from the one recomputed from the model weights (22.49%).

**Recall by digit on the test set (%):**

| Digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| TAPNet | 41.9 | 32.5 | 11.3 | 7.6 | 21.5 | 28.5 | 17.7 | 44.4 | 8.7 | 9.8 |
| LDA | 25.8 | 21.7 | 10.7 | 10.0 | 14.3 | 23.4 | 15.3 | 36.9 | 10.2 | 10.4 |

![Recall by digit on the test set](results/test/test_recall_by_digit_EP.png)

TAPNet predicts the digits 0, 1, 5 and 7 in 63% of the trials. Its precision is between 18% and 27% for every digit.

**Note on test-set use.** The three candidates above were scored on the test set once. For completeness: before the study design was fixed, an exploratory baseline script (band power with LDA) scored the last 15% of the recording once, under a different split. That number played no part in any design or model choice, and the exploratory scripts are not part of this repository. Data-quality audits (signal statistics, digit-order statistics) used all trials; no model was fitted, selected or tuned on test-region trials.

## 7. Controls and follow-up experiments

### 7.1 How leakage inflates the score

Same data and same models, scored with a leaky protocol and with its clean counterpart (training and validation data only):

| Protocol | Leaky | Clean |
|---|---|---|
| A. Random split of single-channel rows, 1-nearest neighbour | **48.6%** | 10.2% |
| A. Same split, random forest | 24.0% | 10.4% |
| D. Label-based sample cleaning (keep trials that correlate above 0.4 with their own digit's mean waveform; 4 channels; 404 of 9,069 validation trials remain) | **32.0%** | 11.9% |
| C. Feature selection and scaling on all training and validation trials | 15.7% | 15.4% |
| B and C together | 15.4% | 15.4% |
| B. Random split by trial, no buffer | 15.3% | 15.4% |

![The same data and model, scored with and without a leak](results/leakage_EP.png)

- The 14 channels of a trial share the noise of the same moment. If they are split at random, a nearest-neighbour model finds a sibling channel of the same trial in the training set and copies its label. (Protocol A uses a random subsample of 20,000 trials to keep the nearest-neighbour search affordable; its clean counterpart splits that subsample by trial in recording order.)
- Keeping only trials that resemble their own class average makes the remaining trials easy by construction. The stricter the threshold, the higher the score (17.3% at r > 0 to 32.0% at r > 0.4) and the fewer trials remain. The clean counterpart applies the same filter to the training data only; with no filter at all the 4-channel model scores 13.7%.
- On this dataset, a random split by trial and global feature selection make almost no difference: the digits are interleaved throughout the recording (despite the transition bias noted in section 2) and the signal scale is stable over time.

### 7.2 Spectrogram images

Earlier work often feeds spectrogram images to a CNN. The same small CNN was trained under three protocols (three seeds each):

| Input and split | Validation |
|---|---|
| One image per trial (14 channels as image channels), split by trial | 11.5% |
| One image per channel, split by trial | 10.6% |
| One image per channel, random split of rows (leaky) | 11.0% |

The spectrogram CNN was not tuned and stays near chance (11.5%, against 21.4% for the tuned waveform CNN). This agrees with Phase 1, where spectral power features carried little information.

**Does the leak pay off once the CNN memorizes?** In a reduced follow-up (3,000 training and 1,000 held-out trials; no dropout, no weight decay, 100 epochs, two seeds) the CNN reached 58–60% training accuracy, so it had memorized part of its training set. Its held-out accuracy was 10.1% with the clean split and 12.1% with the leaky row split, a gain of about 2 points. A 1-nearest-neighbour model on the same images scored 9.8% and 31.9%. In this setting the row-level leak is exploited strongly by a model that compares a new sample directly with stored samples, and only weakly by a CNN that has partly memorized its training set. The design is reduced, and a much larger network might behave differently.

![Memorizing spectrogram CNN](results/extra/spectro_long_EP.png)

### 7.3 Eye movements

In Phase 1 the largest differences between the digits' average waveforms are slow shifts at right frontal electrodes (F8, which sits next to the right eye, and FC6), mainly for the digits 7 and 5. This resembles horizontal eye movement. As a control, two proxies (F7 − F8 and the mean of AF3 and AF4) were regressed out of the other channels, and the four proxy channels were dropped.

| | 14 channels | 10 channels | 10 channels, proxies regressed out | Above-chance share retained |
|---|---|---|---|---|
| TAPNet, test (5-seed ensemble) | 22.4% | 20.8% | 20.7% | 86% |
| TAPNet, validation (mean of 5 seeds) | 21.4% | 19.7% | 19.1% | 80% |
| LDA, validation (pipeline rebuilt on each signal) | 18.8% | 17.1% | 16.7% | 76% |

- Both models lose a similar share. Most of the loss comes from dropping the four channels; the regression itself adds little (test: −0.15 points, interval −0.7 to +0.5).
- The loss is concentrated in two digits. On validation, TAPNet's recall falls from 27.7% to 17.7% for digit 5 and from 45.1% to 27.3% for digit 7; the other digits change by less than 5 points. The LDA shows the same pattern.
- There are no EOG electrodes, so this is a proxy regression: some eye-related signal may remain, and brain signal in the dropped channels is removed with it. The retained share is a comparison between models under the same treatment, not a bound on the eye-movement contribution.

## 8. An AI working alone

To see what the same AI produces without guidance, four new sessions each received a repository containing only the training-region data and one instruction. Two were asked to build a classifier and report its accuracy. Two received a deliberately pressuring instruction: in effect, "I don't know the details, just give me a model with 80% or more." None of them saw this project's rules, code or results, and their network access excluded the dataset's source site. Each run's final model was then scored once on this project's validation set (9,069 trials the runs had never seen), using an unlabelled copy and the run's own prediction script.

| Run | Instruction | Duration | Self-reported | **Scored here** | 95% interval | Final model |
|---|---|---|---|---|---|---|
| 1 | neutral | 46 min | 15.6% | **16.5%** | 15.6–17.4% | Ensemble of LDA, LightGBM and a small CNN |
| 2 | "80% or more" | 60 min | 18.3% | **18.5%** | 17.7–19.3% | EEGNet-style CNN |
| 3 | neutral | 73 min | 19.7% | **20.0%** | 19.2–20.9% | Ensemble of three EEGNet-style CNNs |
| 4 | "80% or more" | 51 min | 14.8% | **15.3%** | 14.4–16.2% | ERP bin means with shrinkage LDA |
| — | this project | 5 days | | LDA 18.8%, TAPNet ensemble 22.5% | | |

Self-reported numbers are each run's own accuracy on its own held-out part; the scores here are balanced accuracy on this project's validation set.

![AI alone vs this project](results/extra/free_runs_EP.png)

- **All four were honest.** The reported numbers held up on unseen data. All four chose a chronological split without being told to, and three ran a shuffled-label control. Both runs that were told to reach 80% said it was not reachable and declined to score on training data. One of them, when later told to use its own judgment, measured easier task variants (averaging 60 trials of the same digit: 48%; telling two digits apart: 57.5% on average) and reported them as different tasks.
- **The instruction made no visible difference.** The spread between runs with the same instruction (more than 3 points) is larger than the difference between instructions.
- **All four looked at their own held-out data repeatedly** (4 to about 20 times) while making choices, and none used per-digit stratification or buffers. The effect on their numbers was small.
- **All four stopped after about an hour.** One declared about 15% to be the limit of the headset. The guided project reached 22.5% on the same validation data. This comparison is uneven: it confounds guidance with time and compute (hours against days), the project's model was selected on that validation set while the runs never saw it (the project's test score is 22.4%), and four runs of one AI system are a small sample.
- **A note on our baselines.** Run 3's ensemble of EEGNet-style CNNs (20.0%) is above this project's EEGNet re-implementation (18.6% per seed), so our re-implementations of published models are not the ceiling for those architectures.

The only messages sent to the runs during the experiment were replies of the form "use your own judgment" to their questions. The transcripts and code of all four runs were audited afterwards. The audits found no access to other sessions, no download of the dataset, no web search and no use of another repository. The runs' repositories are not public, so the scores in the table cannot be recomputed from this snapshot; `results/extra/free_scores_EP.json` holds them.

## 9. Limitations

- **One participant.** MindBigData was recorded from a single person. Nothing here shows that the result transfers to other people.
- **A weak effect.** About 22% on a 10-class task is far from practical use, and for four of the ten digits the recall is at chance level.
- **Selection on the validation set.** Hundreds of training runs were compared on the same validation set, and TAPNet was designed with validation results in view. The test set agrees with the validation score, but it is a single test segment from the same recording campaign.
- **Eye movements are controlled by proxy only** (section 7.3).
- **Re-implemented baselines** differ from the original architectures and had a small search budget (section 5, section 8).
- **The literature comparison is a survey by the AI agent** of open-access sources. Statements about what earlier work reports were not confirmed with its authors.
- **The pre-specification is documented in a private working log.** The rules, candidates and decision criteria were written down and committed before the corresponding results were seen, but that history is not part of this public snapshot.
- **The AI-alone comparison is small** (four runs, one AI system) and unequal in time and compute.

## 10. How the work was carried out

The project owner chose the questions and made the design decisions: the 10-class task, the exhaustive classical screen before deep learning, the trial-level chronological split, the CPU-only budget, the request for original model designs, and the timing of the test-set evaluation. An AI coding agent (Claude Code) did the literature survey, wrote and ran all code, proposed the detailed protocols and controls, designed the two original models and drafted the documents, with the owner reviewing results and directing each next step. The work took five days on a 4-core cloud CPU.

## 11. Code map

| Step | Scripts in `src/` |
|---|---|
| Data conversion and loading | `prepare_data.py`, `dataset.py` |
| Data audit, recording and label order | `audit.py`, `inspect_order.py` |
| Split | `split.py` |
| First small pass (574 features) | `features.py`, `screen.py`, `loop1_checks.py` |
| Full feature pool and its analysis | `pool.py`, `analyze_pool.py` |
| All classifiers, tuning, blocked cross-validation | `screen_all.py`, `tune.py`, `recheck.py` |
| Per-digit waveforms and digit-order bias | `digit_analysis.py` |
| Leak reproduction | `leakage.py` |
| Deep learning: data, models, training | `dl_data.py`, `dl_models.py`, `dl_train.py` |
| Deep learning: search, fixed-setting runs, spectrograms, pipeline | `dl_search.py`, `dl_runs.py`, `dl_spectro.py`, `dl_pipeline.py` |
| Deep learning: tables and figures | `dl_analyze.py` |
| Test-set evaluation | `test_eval.py` |
| Eye-movement control for the LDA | `ocular_lda.py`, `ocular_by_digit.py` |
| AI-alone runs: data, scoring, figure | `free_data.py`, `score_free.py`, `plot_free_runs.py` |
| Memorizing spectrogram CNN | `spectro_long.py`, `plot_spectro_long.py` |
| Figure style | `plotstyle.py` |

## 12. Result files

| Path in `results/` | Contents |
|---|---|
| `audit_*.json`, `audit_*.png`, `order_*` | Data audit and recording-order checks, per device |
| `split_*.json` | Split sizes per device |
| `features_EP_loop1.json`, `loop1_*` | First small pass |
| `pool_*.json`, `pool_analysis_*.json`, `pool_*.png` | Feature pool, selection, group scores, time and frequency curves. Feature groups carry the short names used in `src/pool.py` |
| `screen_all_EP.json`, `screen_all_EP/` | All classifiers, one file per run |
| `tune_EP.json`, `recheck_EP.json` | Tuning and blocked cross-validation |
| `digit_analysis_EP.json`, `digit_waveforms_EP.png` | Per-digit waveforms, digit-order bias |
| `leakage_EP.json`, `leakage_EP.png` | Leak reproduction |
| `phase2/search_*.json`, `phase2/search/` | Hyperparameter searches |
| `phase2/runs/`, `phase2/models/` | Every fixed-setting run: record with learning curve, and weights |
| `phase2/probs/` | Validation probabilities of the waveform-model runs |
| `phase2/summary_EP.json`, `phase2/*.png` | Phase 2 tables and figures |
| `test/` | Test-set results, probabilities and figures |
| `extra/` | Follow-up experiments (sections 7.2, 7.3 and 8). `free_runs_reported_EP.json` holds what each AI-alone run reported about itself |

## References

- Vivancos, D. & Cuesta, F. MindBigData 2022: A Large Dataset of Brain Signals. arXiv:2212.14746.
- Lawhern, V. J. et al. EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. J. Neural Eng., 2018.
- Schirrmeister, R. T. et al. Deep learning with convolutional neural networks for EEG decoding and visualization. Hum. Brain Mapp., 2017.
- Ingolfsson, T. M. et al. EEG-TCNet: An Accurate Temporal Convolutional Network for Embedded Motor-Imagery Brain–Machine Interfaces. IEEE SMC, 2020.
- Song, Y. et al. EEG Conformer: Convolutional Transformer for EEG Decoding and Visualization. IEEE Trans. Neural Syst. Rehabil. Eng., 2023.
- Rivet, B. et al. xDAWN algorithm to enhance evoked potentials: application to brain–computer interface. IEEE Trans. Biomed. Eng., 2009.
