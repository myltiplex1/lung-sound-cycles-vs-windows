"""Prepares the ICBHI 2017 recordings, the patient split, and the fixed windows.

usage: python code/1_prepare_data.py ICBHI_FOLDER

ICBHI_FOLDER must hold the .wav and .txt files of the database and the official
split file ICBHI_challenge_train_test.txt.

Written to prepared/:
  audio/            every recording at 16 kHz, filtered between 50 and 2000 Hz
  cycles.csv        the annotated breathing cycles
  windows.csv       windows of 4 s taken every 2 s, with their labels
  class_shares.csv  number of segments of each class for cycles and for windows of 3, 4, and 5 s
"""
import argparse
import os
from math import gcd

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

SR = 16000
CLASSES = ["Normal", "Crackle", "Wheeze", "Both"]
BAND_PASS = butter(4, (50.0, 2000.0), btype="bandpass", fs=SR, output="sos")
MIN_OVERLAP_S = 0.5            # a cycle passes its label to a window that it overlaps by this much
MIN_ANNOTATED_FRACTION = 0.5   # windows below this share of annotated breathing are not used
SPLIT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "patient_split.csv")


def label_of(crackle, wheeze):
    return CLASSES[int(crackle) + 2 * int(wheeze)]


def read_official_split(path):
    """Official side of each recording. The device is left out of the key because the
    split file still uses an older device name for one recording (226_1b1_Pl_sc)."""
    with open(path, encoding="utf-8") as f:
        rows = [line.split() for line in f if line.strip()]
    return {"_".join(name.split("_")[:4]): side for name, side in rows}


def convert(source, target):
    y, sr = sf.read(source, dtype="float64", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        g = gcd(int(sr), SR)
        y = resample_poly(y, SR // g, int(sr) // g)
    y = sosfiltfilt(BAND_PASS, y)
    peak = float(np.max(np.abs(y)))
    if peak > 0.999:           # avoid clipping
        y = y * (0.999 / peak)
    sf.write(target, y.astype(np.float32), SR, subtype="PCM_24", format="FLAC")


def cut_windows(recordings, cycles, length):
    """Windows of `length` seconds taken at steps of half their length."""
    by_recording = dict(tuple(cycles.groupby("recording")))
    rows = []
    for r in recordings.itertuples(index=False):
        c = by_recording[r.recording]
        for start in np.arange(0.0, r.duration_s - length + 1e-9, length / 2):
            end = start + length
            overlap = (np.minimum(c.end_s.values, end) - np.maximum(c.start_s.values, start)).clip(min=0)
            counts = overlap >= MIN_OVERLAP_S
            label = label_of(np.any(counts & (c.crackle.values == 1)), np.any(counts & (c.wheeze.values == 1)))
            rows.append((r.recording, r.patient, r.device, round(start, 3), round(end, 3), label,
                         int(overlap.sum() / length >= MIN_ANNOTATED_FRACTION), r.official, r.disjoint))
    return pd.DataFrame(rows, columns=["recording", "patient", "device", "start_s", "end_s", "label", "usable",
                                       "official", "disjoint"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("icbhi_folder")
    ap.add_argument("--out", default="prepared")
    ap.add_argument("--skip-audio", action="store_true", help="write only the tables")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "audio"), exist_ok=True)

    official = read_official_split(os.path.join(args.icbhi_folder, "ICBHI_challenge_train_test.txt"))
    split = pd.read_csv(SPLIT_FILE).set_index("patient")
    names = sorted(f[:-4] for f in os.listdir(args.icbhi_folder) if f.lower().endswith(".wav"))
    print(f"{len(names)} recordings found")

    recordings, cycles = [], []
    for i, name in enumerate(names, 1):
        wav = os.path.join(args.icbhi_folder, name + ".wav")
        info = sf.info(wav)
        parts = name.split("_")            # patient, recording index, chest location, mode, device
        patient, device = int(parts[0]), parts[4]
        side = official["_".join(parts[:4])]
        if side == "train" and split.official[patient] == "validation":
            side = "val"
        disjoint = {"training": "train", "validation": "val", "test": "test"}[split.patient_disjoint[patient]]
        base = dict(recording=name, patient=patient, device=device, sample_rate=info.samplerate,
                    official=side, disjoint=disjoint)
        recordings.append(dict(base, duration_s=round(info.frames / info.samplerate, 3)))
        for start, end, crackle, wheeze in np.loadtxt(os.path.join(args.icbhi_folder, name + ".txt"), ndmin=2):
            cycles.append(dict(base, start_s=start, end_s=end, crackle=int(crackle), wheeze=int(wheeze),
                               label=label_of(crackle, wheeze)))
        if not args.skip_audio:
            convert(wav, os.path.join(args.out, "audio", name + ".flac"))
        if i % 100 == 0:
            print(f"  {i} of {len(names)}")
    recordings, cycles = pd.DataFrame(recordings), pd.DataFrame(cycles)

    cycles["usable"] = 1
    columns = ["recording", "patient", "device", "start_s", "end_s", "label", "usable", "official", "disjoint"]
    cycles[columns].to_csv(os.path.join(args.out, "cycles.csv"), index=False)
    shares = {"cycles": cycles.label.value_counts()}
    for length in (3.0, 4.0, 5.0):
        windows = cut_windows(recordings, cycles, length)
        shares[f"windows_{length:g}s"] = windows[windows.usable == 1].label.value_counts()
        if length == 4.0:
            windows.to_csv(os.path.join(args.out, "windows.csv"), index=False)
    shares = pd.DataFrame(shares).T[CLASSES].rename_axis("unit")
    shares.to_csv(os.path.join(args.out, "class_shares.csv"))
    print(shares)


if __name__ == "__main__":
    main()
