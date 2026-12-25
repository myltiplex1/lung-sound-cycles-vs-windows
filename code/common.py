"""Settings, data, detectors, and signal processing shared by the two training scripts."""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, welch

SR = 16000
CLASSES = ["Normal", "Crackle", "Wheeze", "Both"]
TRAIN_KINDS = ["cycles", "windows"]
INPUT_S = 4.0                                   # input length of CNN14 and the mel spectrogram network
FMIN, FMAX = 50, 2000
N_MELS, N_FFT, HOP = 64, 512, 160
LEVEL_RMS = 0.05
CORRECTION_LIMIT_DB = 20.0
RUNNING_MIN_S = 4.0                             # shortest stretch used for the running spectral correction
P_GAIN, GAIN_DB = 0.8, 6.0                      # random spectral change
P_NOISE, NOISE_SNR_DB = 0.5, (10.0, 20.0)       # added background noise
BATCH, LEARNING_RATE = 64, 1e-3
EPOCHS_CLASSIFIER, EPOCHS_NETWORK = 150, 60
PATIENCE, LR_PATIENCE = 10, 4


def arguments(description):
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["disjoint", "official"], default="disjoint")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--prepared", default="prepared", help="output folder of 1_prepare_data.py")
    ap.add_argument("--noise", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "background_noise"))
    ap.add_argument("--out", default="runs", help="folder for the trained models' predictions")
    ap.add_argument("--no-correction", action="store_true", help="leave out the spectral correction")
    ap.add_argument("--no-changes", action="store_true", help="leave out the randomly changed copies")
    ap.add_argument("--quick", action="store_true", help="two epochs only, to check that everything runs")
    return ap.parse_args()


# ---------------------------------------------------------------- detectors
# Both follow the energy of the breath sound between 150 and 1000 Hz and place
# boundaries at its minima.
ENERGY_BAND = butter(4, (150, 1000), btype="bandpass", fs=SR, output="sos")
STEP_S = 0.010
GRID_1 = [(s, d, p) for s in (0.3, 0.5, 0.8) for d in (1.0, 1.5, 2.0) for p in (1.0, 2.0, 4.0)]
GRID_2 = ([("fixed", s, d, p) for s in (0.3, 0.5, 0.8) for d in (1.0, 1.5, 2.0, 2.5) for p in (1.0, 2.0, 4.0, 6.0, 8.0)] +
          [("period", s, d, p) for s in (0.3, 0.5, 0.8) for d in (0.4, 0.5, 0.6, 0.7, 0.8) for p in (1.0, 2.0, 4.0, 6.0, 8.0)])


def energy_curve(y):
    """Energy in dB of 25 ms frames taken every 10 ms."""
    y = sosfiltfilt(ENERGY_BAND, y)
    size, hop = int(0.025 * SR), int(STEP_S * SR)
    n = max(1, 1 + (len(y) - size) // hop)
    idx = np.arange(size)[None, :] + hop * np.arange(n)[:, None]
    return 10 * np.log10(np.mean(y[np.minimum(idx, len(y) - 1)] ** 2, axis=1) + 1e-12)


def breathing_period(curve, shortest=1.2, longest=6.0):
    """Position of the highest autocorrelation peak, or 2.7 s if the recording is too short."""
    x = curve - curve.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    a, b = int(shortest / STEP_S), min(int(longest / STEP_S), n - 1)
    return 2.7 if b <= a + 2 else (a + int(np.argmax(ac[a:b]))) * STEP_S


def boundaries(energy, family, smooth_s, spacing, depth_db):
    """family "fixed": spacing in seconds. family "period": spacing as a fraction of the breathing period."""
    k = max(1, int(round(smooth_s / STEP_S)))
    curve = np.convolve(energy, np.ones(k) / k, mode="same")
    distance = spacing if family == "fixed" else spacing * breathing_period(curve)
    minima, _ = find_peaks(-curve, distance=max(1, int(round(distance / STEP_S))), prominence=depth_db)
    return minima * STEP_S + 0.0125


def to_segments(bounds, duration, shortest=0.5):
    b = np.r_[0.0, bounds, duration]
    return [(s, e) for s, e in zip(b[:-1], b[1:]) if e - s >= shortest]


def match_boundaries(found, reference, tolerance=0.5):
    used, hits = np.zeros(len(reference), bool), 0
    for p in np.sort(found):
        d = np.abs(reference - p)
        d[used] = np.inf
        if len(d) and d.min() <= tolerance:
            used[d.argmin()] = True
            hits += 1
    return np.array([hits, len(found), len(reference)])


def match_cycles(segments, start, end, smallest_overlap=0.5):
    """A detected segment is correct if its intersection with a cycle is at least half of their union."""
    used, hits = np.zeros(len(start), bool), 0
    for s, e in segments:
        intersection = np.clip(np.minimum(end, e) - np.maximum(start, s), 0, None)
        ratio = intersection / (np.maximum(end, e) - np.minimum(start, s))
        ratio[used] = -1
        if ratio.max() >= smallest_overlap:
            used[ratio.argmax()] = True
            hits += 1
    return np.array([hits, len(segments), len(start)])


# ---------------------------------------------------------------- signal processing
def long_term_spectrum(y):
    f, p = welch(y, fs=SR, nperseg=min(1024, len(y)))
    return f, p + 1e-12


def apply_gain(y, freqs, gain_db):
    spectrum = np.fft.rfft(y)
    spectrum *= 10 ** (np.interp(np.fft.rfftfreq(len(y), 1 / SR), freqs, gain_db) / 20)
    return np.fft.irfft(spectrum, n=len(y)).astype(np.float32)


def fix_length(s, n):
    """Repeats a short segment, or keeps the center of a long one."""
    if len(s) == 0:
        return np.zeros(n, np.float32)
    if len(s) < n:
        return np.tile(s, int(np.ceil(n / len(s))))[:n]
    start = (len(s) - n) // 2
    return s[start:start + n]


def set_level(s):
    rms = np.sqrt(np.mean(s ** 2)) if len(s) else 0.0
    return (s * (LEVEL_RMS / rms)).astype(np.float32) if rms > 1e-8 else s.astype(np.float32)


# ---------------------------------------------------------------- scores and weights
def icbhi_score(y, p):
    predicted, abnormal = p.argmax(1), y > 0
    return np.nanmean([(predicted[abnormal] == y[abnormal]).mean(), (predicted[~abnormal] == 0).mean()])


def class_weights(y):
    counts = np.bincount(y, minlength=4).astype(float)
    w = np.sqrt(counts.sum() / (4 * np.maximum(counts, 1)))
    return w / w[counts > 0].mean()


# ---------------------------------------------------------------- the data of one split
class Study:
    """Audio, segments, and test inputs. `segments` holds one row per segment, numbered by `id`."""

    def __init__(self, args):
        self.args, self.split = args, args.split
        name = args.split + ("_no_correction" if args.no_correction else "") + ("_no_changes" if args.no_changes else "") + ("_quick" if args.quick else "")
        self.folder = os.path.join(args.out, name)
        os.makedirs(self.folder, exist_ok=True)
        self.copies = 0 if args.no_changes else 2

        cycles, windows = (pd.read_csv(os.path.join(args.prepared, f"{k}.csv")) for k in TRAIN_KINDS)
        self.cycles = dict(tuple(cycles.groupby("recording")))
        self.audio = {r: sf.read(os.path.join(args.prepared, "audio", r + ".flac"), dtype="float32")[0] for r in self.cycles}
        parts = [cycles.assign(kind="cycles"), windows.assign(kind="windows")]
        if self.split == "disjoint":
            parts += self.detect()
        self.segments = pd.concat(parts, ignore_index=True)
        self.segments["id"] = np.arange(len(self.segments))
        self.segments["y"] = self.segments.label.map({c: i for i, c in enumerate(CLASSES)})
        self.y = self.segments.y.values
        self.test_kinds = list(dict.fromkeys(self.segments.kind))
        self.segments[["id", "kind", "recording", "patient", "device", "start_s", "end_s", "label", "usable", "official",
                       "disjoint"]].to_csv(os.path.join(self.folder, "segments.csv.gz"), index=False)

        self.noise = []
        for f in sorted(glob.glob(os.path.join(args.noise, "*.flac"))):
            n, sr = sf.read(f, dtype="float32")
            if sr != SR:
                g = np.gcd(sr, SR)
                n = resample_poly(n, SR // g, sr // g).astype(np.float32)
            self.noise.append(sosfiltfilt(butter(4, (FMIN, FMAX), btype="bandpass", fs=SR, output="sos"), n).astype(np.float32))
        if self.copies and not self.noise:
            raise FileNotFoundError(f"No background noise found in {args.noise}")
        self.set_reference()

    # ---- automatic detection of breathing cycles, on the patient-disjoint split
    def detect(self):
        side = {r: g.disjoint.iloc[0] for r, g in self.cycles.items()}
        energy = {r: energy_curve(y) for r, y in self.audio.items()}
        chosen = lambda *sides: [r for r in self.audio if side[r] in sides]

        def quality(recordings, setting):
            b, c = np.zeros(3), np.zeros(3)
            for r in recordings:
                g = self.cycles[r]
                start, end = g.start_s.values, g.end_s.values
                found = boundaries(energy[r], *setting)
                b += match_boundaries(found, np.unique(np.r_[start, end]))
                c += match_cycles(to_segments(found, len(self.audio[r]) / SR), start, end)
            return dict(boundary_f1=2 * b[0] / max(b[1] + b[2], 1), cycle_f1=2 * c[0] / max(c[1] + c[2], 1),
                        cycle_precision=c[0] / max(c[1], 1), cycle_recall=c[0] / max(c[2], 1))

        # detector 1 is selected by boundary F1, detector 2 by the F1 score for whole cycles
        plans = {"detected": ([("fixed", *g) for g in GRID_1], chosen("train"), "boundary_f1"),
                 "detected2": (GRID_2, chosen("train", "val"), "cycle_f1")}
        tables, report = [], {}
        for kind, (grid, recordings, criterion) in plans.items():
            tried = [quality(recordings, g) for g in grid]
            best = max(range(len(grid)), key=lambda i: (tried[i][criterion], tried[i]["boundary_f1"]))
            report[kind] = dict(setting=dict(zip(["spacing_type", "smoothing_s", "spacing", "depth_db"], grid[best])),
                                at_selection=tried[best], on_test=quality(chosen("test"), grid[best]))
            tables.append(self.label_detected(kind, chosen("test"), lambda r: boundaries(energy[r], *grid[best])))
        with open(os.path.join(self.folder, "detector_quality.json"), "w") as f:
            json.dump(report, f, indent=2)
        return tables

    def label_detected(self, kind, recordings, find):
        """Labels detected segments with the same rule as the windows."""
        rows = []
        for r in recordings:
            g = self.cycles[r]
            for s, e in to_segments(find(r), len(self.audio[r]) / SR):
                overlap = np.clip(np.minimum(g.end_s.values, e) - np.maximum(g.start_s.values, s), 0, None)
                hit = set(g.label[overlap >= 0.5])
                crackle, wheeze = bool(hit & {"Crackle", "Both"}), bool(hit & {"Wheeze", "Both"})
                rows.append(dict(kind=kind, recording=r, patient=g.patient.iloc[0], device=g.device.iloc[0],
                                 start_s=round(float(s), 3), end_s=round(float(e), 3), label=CLASSES[crackle + 2 * wheeze],
                                 usable=int(overlap.sum() / (e - s) >= 0.5), official=g.official.iloc[0], disjoint=g.disjoint.iloc[0]))
        return pd.DataFrame(rows)

    # ---- spectral correction
    def set_reference(self):
        """Average spectrum of the recordings that belong to neither test set."""
        used = [r for r, g in self.cycles.items() if g.official.iloc[0] != "test" and g.disjoint.iloc[0] != "test"]
        self.freqs = long_term_spectrum(self.audio[used[0]])[0]
        self.reference = np.exp(np.mean([np.log(long_term_spectrum(self.audio[r])[1]) for r in used], axis=0))
        self.band = (self.freqs >= FMIN) & (self.freqs <= FMAX)
        self.gains = {}
        self.corrected = self.audio if self.args.no_correction else {
            r: apply_gain(y, self.freqs, self.correction(y)) for r, y in self.audio.items()}

    def correction(self, y):
        g = 10 * np.log10(self.reference / long_term_spectrum(y)[1])
        g = np.clip(g - np.median(g[self.band]), -CORRECTION_LIMIT_DB, CORRECTION_LIMIT_DB)
        g[~self.band] = 0.0
        return np.convolve(g, np.ones(5) / 5, mode="same")

    def cut(self, row, running=False):
        """One corrected segment. With `running`, the correction uses only the audio up to the end of the segment."""
        s, e = int(round(row.start_s * SR)), int(round(row.end_s * SR))
        if not running or self.args.no_correction:
            return self.corrected[row.recording][s:e]
        raw = self.audio[row.recording]
        n = min(len(raw), max(e, int(RUNNING_MIN_S * SR)))
        if (row.recording, n) not in self.gains:
            self.gains[row.recording, n] = self.correction(raw[:n])
        pad = int(0.5 * SR)
        a, b = max(0, s - pad), min(len(raw), e + pad)
        return apply_gain(raw[a:b], self.freqs, self.gains[row.recording, n])[s - a:s - a + (e - s)]

    # ---- random changes of the training segments
    def change(self, s, rng):
        s = s.astype(np.float64)
        if rng.random() < P_GAIN and len(s) > 8:
            points = np.geomspace(FMIN, FMAX, 5)
            gains = rng.uniform(-GAIN_DB, GAIN_DB, 5)
            f = np.fft.rfftfreq(len(s), 1 / SR)
            g = np.interp(np.log(np.clip(f, 1, None)), np.log(points), gains)
            s = np.fft.irfft(np.fft.rfft(s) * 10 ** (g / 20), n=len(s))
        if rng.random() < P_NOISE:
            clip = self.noise[rng.integers(len(self.noise))]
            start = rng.integers(0, max(1, len(clip) - len(s)))
            n = clip[start:start + len(s)]
            if len(n) < len(s):
                n = np.tile(clip, int(np.ceil(len(s) / len(clip))))[:len(s)]
            snr = rng.uniform(*NOISE_SNR_DB)
            s = s + n * np.sqrt(np.mean(s ** 2) / ((np.mean(n ** 2) + 1e-12) * 10 ** (snr / 10)))
        return s.astype(np.float32)

    def prepare(self, rows, copy=0, running=False):
        """Model-ready segments. copy 0 is the segment itself, copies 1 and 2 are the changed versions."""
        out = []
        for row in rows:
            s = self.cut(row, running)
            if copy:
                s = self.change(s, np.random.default_rng(100003 * copy + int(row.id)))
            out.append(set_level(s))
        return out

    # ---- which segments are used where
    def index(self, kind, side, all_segments=False):
        s = self.segments
        keep = (s.kind == kind) & (s[self.split] == side)
        return np.flatnonzero(keep if all_segments else keep & (s.usable == 1))

    def prediction_sets(self):
        """Name, segments, and kind of correction for every set of predictions that is saved."""
        sets = [(f"val|{k}", self.index(k, "val"), False) for k in TRAIN_KINDS]
        for k in self.test_kinds:
            sets.append((f"test|{k}", self.index(k, "test"), False))
            if k != "cycles":
                sets.append((f"test|{k}|all_segments", self.index(k, "test", all_segments=True), False))
            sets.append((f"test|{k}|running", self.index(k, "test"), True))
        return sets

    def features(self, names, extract, batch=256):
        """Computes the features of all segments, of the changed training copies, and of the test
        segments with running correction. `extract` turns a list of segments into {name: array}."""
        def compute(index, **how):
            rows = list(self.segments.iloc[index].itertuples(index=False))
            parts = [extract(self.prepare(rows[i:i + batch], **how)) for i in range(0, len(rows), batch)]
            print(f"  features of {len(rows)} segments {how or ''}", flush=True)
            return {n: np.concatenate([p[n] for p in parts]) for n in names}

        train = np.flatnonzero((self.segments[self.split] == "train") & (self.segments.usable == 1))
        test = np.flatnonzero((self.segments[self.split] == "test") & (self.segments.usable == 1))
        base = compute(np.arange(len(self.segments)))
        copies = [compute(train, copy=c) for c in range(1, self.copies + 1)]
        running = compute(test, running=True)
        get = lambda name, index, run=False: running[name][np.searchsorted(test, index)] if run else base[name][index]
        training = lambda name, index: np.concatenate(
            [base[name][index]] + [c[name][np.searchsorted(train, index)] for c in copies])
        return get, training

    def runs(self):
        return [(k, s) for k in TRAIN_KINDS for s in self.args.seeds]

    def prediction_file(self, part, kind, seed):
        return os.path.join(self.folder, f"{part}_{kind}_seed{seed}.npz")
