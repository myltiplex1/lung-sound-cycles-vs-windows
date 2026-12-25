# Annotated Breathing Cycles Versus Fixed Windows for Training and Testing Lung Sound Classifiers

This repository holds the code, the patient split, the model predictions, and the results of the paper with this title by Enoch O. Soyinka.

## What the study asks

Most lung sound classifiers are trained and tested on breathing cycles that experts have marked by hand. A recording made in practice has no such marks, so it has to be cut in some other way, for example into windows of fixed length.

The study asks how much the reported score depends on the segments that were used. Four audio models and their average are trained either on annotated cycles or on 4 s windows from the ICBHI 2017 Respiratory Sound Database. Each trained model is then tested on four kinds of input:

| Input | How the recording is cut |
|---|---|
| Annotated cycles | At the boundaries marked by the experts |
| Detector 1 | At boundaries found automatically, selected for the accuracy of single boundaries |
| Detector 2 | At boundaries found automatically, selected for the accuracy of whole cycles |
| 4 s windows | Every 2 s, without any knowledge of the breathing |

The four inputs contain different numbers of segments and different shares of normal breathing. All inputs are therefore scored a second time on the same 0.25 s frames, where every input has the same labels.

## Main result

The ICBHI Score is the average of sensitivity and specificity. The table shows how much higher the combined model scored on annotated cycles than on windows, with 95% confidence intervals from resampling the 48 test patients.

| Training segments | Original segments | Identical frames |
|---|---|---|
| Annotated cycles | 0.029 (0.009 to 0.048) | 0.012 (0.001 to 0.023) |
| 4 s windows | 0.014 (−0.009 to 0.033) | 0.000 (−0.011 to 0.010) |
| Change with training segments | 0.015 (0.006 to 0.026) | 0.012 (0.003 to 0.021) |

The last row is the first difference minus the second. It shows that the advantage of annotated cycles was larger for models that had also been trained on them. The effect is small and differs between the four models, as the paper explains.

![ICBHI Scores on the four inputs and their differences from windows](figures/fig2_results.png)

## Contents

| Path | Content |
|---|---|
| `code/1_prepare_data.py` | Converts the recordings and cuts the windows |
| `code/2_train_tensorflow.py` | Trains the YAMNet classifier and the mel spectrogram network |
| `code/3_train_pytorch.py` | Trains the CNN14 and AST classifiers |
| `code/4_combine_predictions.py` | Collects the predictions of all models and seeds |
| `code/5_analysis.py` | Computes the scores, differences, and confidence intervals |
| `code/6_figures.py` | Draws Fig. 2 and the figures of the supplement |
| `code/common.py` | Settings, detectors, and signal processing used by both training scripts |
| `data/patient_split.csv` | The set of each patient in the patient-disjoint split and in the official split |
| `predictions/` | Class probabilities of every model, seed, and test segment |
| `results/` | The numbers behind the tables and figures |

## Reproducing the results from the saved predictions

This needs no recordings and no graphics processor, and it takes about a minute. Python 3.10 or later is required.

```
pip install -r requirements.txt
python code/5_analysis.py
python code/6_figures.py
```

The first script writes its tables to `results/`, and the comment at the top of the file says which table of the paper each one belongs to. The second script writes the figures to `figures/`.

Three files in `results/` come from other steps. `class_shares.csv` is written by the data preparation, `detector_quality.json` is written during training, and `early_experiment.csv` holds the scores of the early test of the spectral correction in the supplement. That test was run with an earlier version of the training code. The options `--no-correction` and `--no-changes` of the training scripts leave out the same two steps.

## Repeating the training

### 1. Get the recordings

Download the ICBHI 2017 Respiratory Sound Database from <https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge>. Place the `.wav` and `.txt` files and the official split file `ICBHI_challenge_train_test.txt` in one folder. The recordings are not part of this repository.

### 2. Prepare the data

```
pip install -r requirements-training.txt
python code/1_prepare_data.py PATH_TO_ICBHI_FOLDER
```

### 3. Add background noise

About half of the changed training copies receive background noise. The paper used eight clips of 60 to 90 s recorded by the author. They are not included here and can be requested from the author. Place these clips, or other recordings of background noise, in `data/background_noise/` as `.flac` files.

### 4. Train

```
python code/2_train_tensorflow.py
python code/3_train_pytorch.py
python code/4_combine_predictions.py
```

These commands use the patient-disjoint split. Add `--split official` to each of them for the official split. The two training scripts are independent, so they can run at the same time on two graphics processors. To do this, set the environment variable `CUDA_VISIBLE_DEVICES` to 0 for the first script and to 1 for the second. With eight seeds on two NVIDIA T4 processors, the patient-disjoint split took about three hours. Adding `--quick` to a training script runs only two epochs, saves its output in a separate folder, and is useful for a first test.

The last command replaces the files in `predictions/`. After that, `5_analysis.py` and `6_figures.py` can be run as described above.

The scores of a new training run will differ slightly from those in the paper, because some computations on graphics processors are not repeatable even with a fixed seed.

## Patient split

In the official split, patients 156 and 218 have recordings in both the training and the test set. The patient-disjoint split places all recordings of patient 156 in training and all recordings of patient 218 in testing, and it leaves every other test patient unchanged. The validation patients were taken from the training side so that they hold about 20% of its cycles with similar class proportions.

| | Training | Validation | Test |
|---|---|---|---|
| Patients | 53 | 25 | 48 |
| Annotated cycles | 3,319 | 836 | 2,743 |
| 4 s windows | 4,158 | 1,173 | 3,442 |

## Format of the predictions

Each file in `predictions/` is named after the training segments and the test input. Two endings mark the additional checks of the paper. Files ending in `_all_segments` also include the segments that lie mostly outside annotated cycles. In files ending in `_running`, the spectral correction used only the audio up to the end of each segment.

A row holds the segment `id`, the `seed`, and the four class probabilities of each model. The recording, times, label, and patient of each `id` are listed in `segments.csv.gz` in the same folder. In these files, `detected` stands for detector 1 and `detected2` for detector 2.

## Citation

If you use this work, please cite the paper. Full details will be added after publication.

> E. O. Soyinka, "Annotated Breathing Cycles Versus Fixed Windows for Training and Testing Lung Sound Classifiers," 2026.

Please also cite the database:

> B. M. Rocha et al., "An open access database for the evaluation of respiratory sound classification algorithms," *Physiological Measurement*, vol. 40, no. 3, 035001, 2019. <https://doi.org/10.1088/1361-6579/ab03ea>

## License

The code and results are released under the MIT License. The ICBHI recordings and annotations remain under the terms of their owners.

## Contact

Enoch O. Soyinka, Department of Electronic and Electrical Engineering, Obafemi Awolowo University, Ile-Ife, Nigeria (eosoyinka@student.oauife.edu.ng)
