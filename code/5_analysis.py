"""Computes the results of the paper from the saved predictions and writes them to results/.

usage: python code/5_analysis.py

test_inputs.csv             segments, median length, and class shares of the four test inputs (Table II)
scores.csv                  ICBHI Score, sensitivity, and specificity (Table III, Fig. 2, supplement)
differences.csv             paired differences between inputs (Tables IV and V, Fig. 2, supplement)
windows_without_overlap.csv the same differences with windows that do not overlap (Table V, supplement)
official_split.csv          scores on the official split (supplement)
official_differences.csv    paired differences on the official split (Table V, supplement)
stethoscopes.csv            scores for each recording device (supplement)
stethoscope_differences.csv window-trained minus cycle-trained models for each device
class_recall.csv            recall of each class and macro F1 (supplement)
other_checks.csv            largest change of a score when all segments are scored or the spectral
                            correction is computed from past audio only
"""
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import wilcoxon

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results")
N_RESAMPLES = 100_000
FRAME_S = 0.25
CLASSES = ["Normal", "Crackle", "Wheeze", "Both"]
SINGLE_MODELS = ["ast", "cnn14", "mel_network", "yamnet"]
MODELS = SINGLE_MODELS + ["combined"]
TRAINED = ["cycles", "windows"]
INPUTS = ["cycles", "detected", "detected2", "windows"]
SEEDS = range(8)

# name: (training segments, test input) minus (training segments, test input)
PAIRS = {"cycles - windows, cycle-trained": (("cycles", "cycles"), ("cycles", "windows")),
         "cycles - windows, window-trained": (("windows", "cycles"), ("windows", "windows")),
         "detector 1 - windows, cycle-trained": (("cycles", "detected"), ("cycles", "windows")),
         "detector 1 - windows, window-trained": (("windows", "detected"), ("windows", "windows")),
         "detector 2 - windows, cycle-trained": (("cycles", "detected2"), ("cycles", "windows")),
         "detector 2 - windows, window-trained": (("windows", "detected2"), ("windows", "windows")),
         "detector 2 - detector 1, cycle-trained": (("cycles", "detected2"), ("cycles", "detected")),
         "detector 2 - detector 1, window-trained": (("windows", "detected2"), ("windows", "detected"))}
CHANGE = "change with training segments"


# ---------------------------------------------------------------- reading
def read_segments(split):
    s = pd.read_csv(os.path.join(ROOT, "predictions", split, "segments.csv.gz")).set_index("id")
    s["y"] = s.label.map({c: i for i, c in enumerate(CLASSES)})
    return s


def read_predictions(split, trained_on, tested_on):
    """Segment ids and {model: class probabilities}, with the seed as the first axis."""
    d = pd.read_csv(os.path.join(ROOT, "predictions", split, f"trained_on_{trained_on}_tested_on_{tested_on}.csv.gz"))
    ids = d.id[d.seed == 0].values
    p = {m: d[[f"{m}_{c}" for c in CLASSES]].values.reshape(len(SEEDS), len(ids), 4) for m in SINGLE_MODELS}
    p["combined"] = np.mean([p[m] for m in SINGLE_MODELS], axis=0)
    return ids, p


# ---------------------------------------------------------------- scores and intervals
def count(y, predicted, patient, n_patients):
    """Per patient: abnormal, abnormal with the correct class, normal, normal called normal."""
    abnormal = y > 0
    columns = [abnormal, abnormal & (predicted == y), ~abnormal, ~abnormal & (predicted == 0)]
    return np.stack([np.bincount(patient, c, n_patients) for c in columns], axis=1)


def icbhi_score(counts):
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.5 * (counts[..., 1] / counts[..., 0] + counts[..., 3] / counts[..., 2])


def resample(n_patients):
    """How often each patient is drawn in each resample. The fixed seed keeps all comparisons paired."""
    return np.random.default_rng(2026).multinomial(n_patients, np.ones(n_patients) / n_patients, size=N_RESAMPLES).astype(float)


def summarize(counts_per_seed, draws):
    total = np.stack([c.sum(0) for c in counts_per_seed])
    return dict(seeds=icbhi_score(total), resampled=np.mean([icbhi_score(draws @ c) for c in counts_per_seed], axis=0),
                sensitivity=(total[:, 1] / total[:, 0]).mean(), specificity=(total[:, 3] / total[:, 2]).mean())


def interval(values):
    return np.nanpercentile(values, [2.5, 97.5])


def score_row(s):
    low, high = interval(s["resampled"])
    return dict(score=s["seeds"].mean(), low=low, high=high, sensitivity=s["sensitivity"], specificity=s["specificity"])


def difference(a, b):
    return dict(seeds=a["seeds"] - b["seeds"], resampled=a["resampled"] - b["resampled"])


def difference_row(d):
    low, high = interval(d["resampled"])
    return dict(difference=d["seeds"].mean(), low=low, high=high, seeds_positive=int((d["seeds"] > 0).sum()),
                wilcoxon_p=wilcoxon(d["seeds"]).pvalue)


def all_differences(summaries):
    d = {name: difference(summaries[a], summaries[b]) for name, (a, b) in PAIRS.items() if a in summaries and b in summaries}
    d[CHANGE] = difference(d["cycles - windows, cycle-trained"], d["cycles - windows, window-trained"])
    return {name: difference_row(v) for name, v in d.items()}


def save(rows, name):
    pd.DataFrame(rows).to_csv(os.path.join(OUT, name), index=False)


# ---------------------------------------------------------------- patient-disjoint split
def make_frames(test, number):
    """Frames of 0.25 s whose center lies inside an annotated cycle."""
    parts = []
    for recording, g in test[test.kind == "cycles"].groupby("recording"):
        t = np.arange(FRAME_S / 2, g.end_s.max(), FRAME_S)
        y = np.full(len(t), -1)
        for start, end, label in zip(g.start_s, g.end_s, g.y):
            y[(t >= start) & (t < end)] = label
        parts.append(pd.DataFrame(dict(recording=recording, patient=number[g.patient.iloc[0]], t=t, y=y))[y >= 0])
    return pd.concat(parts, ignore_index=True)


def make_cover(frames, segments):
    """Sparse matrix with a one where a segment covers the center of a frame."""
    rows, columns, by_recording = [], [], frames.groupby("recording").indices
    for j, (recording, start, end) in enumerate(segments[["recording", "start_s", "end_s"]].itertuples(index=False)):
        i = by_recording[recording]
        t = frames.t.values[i]
        i = i[(t >= start) & (t < end)]
        rows.append(i)
        columns.append(np.full(len(i), j))
    rows, columns = np.concatenate(rows), np.concatenate(columns)
    return sp.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(frames), len(segments)))


def patient_disjoint():
    segments = read_segments("disjoint")
    test = segments[segments.disjoint == "test"]
    patients = np.sort(test.patient.unique())
    n, number = len(patients), {p: i for i, p in enumerate(patients)}
    draws = resample(n)
    data = {(tr, te): read_predictions("disjoint", tr, te) for tr in TRAINED for te in INPUTS}
    rows_of = {te: segments.loc[data["cycles", te][0]] for te in INPUTS}

    save([dict(input=te, segments=len(s), median_length_s=(s.end_s - s.start_s).median(),
               **s.label.value_counts(normalize=True)[CLASSES]) for te, s in rows_of.items()], "test_inputs.csv")

    frames = make_frames(test, number)
    cover = {te: make_cover(frames, s) for te, s in rows_of.items()}

    def on_segments(model, tr, te):
        s = rows_of[te]
        patient = s.patient.map(number).values
        return summarize([count(s.y.values, p.argmax(1), patient, n) for p in data[tr, te][1][model]], draws)

    def on_frames(model, cover):
        """Averages the probabilities of all segments that cover a frame and scores the frames covered by every input."""
        covered = np.all([np.asarray(c.sum(1)).ravel() > 0 for c in cover.values()], axis=0)
        y, patient = frames.y.values[covered], frames.patient.values[covered]
        return {(tr, te): summarize([count(y, (cover[te] @ p)[covered].argmax(1), patient, n) for p in data[tr, te][1][model]], draws)
                for tr in TRAINED for te in INPUTS}, int(covered.sum())

    scores, differences = [], []
    for model in MODELS:
        for unit in ("segments", "frames"):
            if unit == "segments":
                s = {(tr, te): on_segments(model, tr, te) for tr in TRAINED for te in INPUTS}
            else:
                s, n_scored = on_frames(model, cover)
            scores += [dict(model=model, unit=unit, trained_on=tr, tested_on=te, **score_row(v)) for (tr, te), v in s.items()]
            differences += [dict(model=model, unit=unit, comparison=k, **v) for k, v in all_differences(s).items()]
    save(scores, "scores.csv")
    save(differences, "differences.csv")
    print(f"{n} test patients, {n_scored} of {len(frames)} frames covered by all four inputs")

    # windows that do not overlap: every second window, starting at 0 s or at 2 s
    rows, start = [], rows_of["windows"].start_s.values
    for first in (0, 2):
        part = dict(cover, windows=cover["windows"] @ sp.diags(np.isclose(start % 4, first).astype(float)))
        s, n_scored = on_frames("combined", part)
        rows += [dict(windows_start_at_s=first, frames=n_scored, comparison=k, **v) for k, v in all_differences(s).items()]
    save(rows, "windows_without_overlap.csv")

    # recording devices
    scores, gaps = [], []
    for device in sorted(test.device.unique()):
        ids = np.sort(test.patient[test.device == device].unique())
        order, device_draws, s = {p: i for i, p in enumerate(ids)}, resample(len(ids)), {}
        for tr in TRAINED:
            for te in INPUTS:
                keep = (rows_of[te].device == device).values
                q = rows_of[te][keep]
                patient = q.patient.map(order).values
                s[tr, te] = summarize([count(q.y.values, p[keep].argmax(1), patient, len(ids)) for p in data[tr, te][1]["combined"]], device_draws)
                scores.append(dict(device=device, patients=len(ids), segments=len(q), trained_on=tr, tested_on=te, **score_row(s[tr, te])))
        gaps += [dict(device=device, tested_on=te, **difference_row(difference(s["windows", te], s["cycles", te]))) for te in INPUTS]
    save(scores, "stethoscopes.csv")
    save(gaps, "stethoscope_differences.csv")

    # recall of each class
    rows = []
    for (tr, te), (_, p) in data.items():
        y, values = rows_of[te].y.values, []
        for q in p["combined"]:
            h = q.argmax(1)
            f1 = [2 * ((h == k) & (y == k)).sum() / ((h == k).sum() + (y == k).sum()) for k in range(4)]
            values.append([(h[y == k] == k).mean() for k in range(4)] + [np.mean(f1)])
        rows.append(dict(trained_on=tr, tested_on=te, **dict(zip(CLASSES + ["macro_f1"], np.mean(values, axis=0)))))
    save(rows, "class_recall.csv")

    # two further checks, for the combined model on the original segments
    rows = []
    for check, name in (("all_segments", "all segments scored"), ("running", "correction from past audio only")):
        for tr in TRAINED:
            for te in INPUTS:
                if check == "all_segments" and te == "cycles":
                    continue
                ids, p = read_predictions("disjoint", tr, f"{te}_{check}")
                y, everyone = segments.y.loc[ids].values, np.zeros(len(ids), int)
                new = np.mean([icbhi_score(count(y, q.argmax(1), everyone, 1)[0]) for q in p["combined"]])
                old = on_segments("combined", tr, te)["seeds"].mean()
                rows.append(dict(check=name, trained_on=tr, tested_on=te, score=new, change=new - old))
    save(rows, "other_checks.csv")


# ---------------------------------------------------------------- official split
def official():
    segments = read_segments("official")
    patients = np.sort(segments.patient[segments.official == "test"].unique())
    n, number, draws = len(patients), {p: i for i, p in enumerate(patients)}, resample(len(patients))
    rows, s = [], {}
    for tr in TRAINED:
        for te in TRAINED:
            ids, p = read_predictions("official", tr, te)
            q = segments.loc[ids]
            y, patient = q.y.values, q.patient.map(number).values
            keep = ~q.patient.isin([156, 218]).values        # the two patients who are also in the training set
            called = [x.argmax(1) for x in p["combined"]]
            s[tr, te] = summarize([count(y, h, patient, n) for h in called], draws)
            rows.append(dict(trained_on=tr, tested_on=te, segments=len(y), **score_row(s[tr, te]),
                             recall_both=np.mean([(h[y == 3] == 3).mean() for h in called]),
                             segments_without_156_218=int(keep.sum()),
                             score_without_156_218=np.mean([icbhi_score(count(y[keep], h[keep], patient[keep], n).sum(0)) for h in called]),
                             recall_both_without_156_218=np.mean([(h[keep & (y == 3)] == 3).mean() for h in called])))
    save(rows, "official_split.csv")
    save([dict(comparison=k, **v) for k, v in all_differences(s).items()], "official_differences.csv")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    patient_disjoint()
    official()
    print("Results written to results/")
