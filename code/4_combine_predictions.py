"""Collects the predictions of all models and seeds into the files used by the analysis.

usage: python code/4_combine_predictions.py [--split disjoint|official]

Reads runs/<split>/ and writes to predictions/<split>/ one file for each kind of training
segment and test input. A file holds, for every seed and test segment, the four class
probabilities of each model.
"""
import argparse
import glob
import os
import shutil

import numpy as np
import pandas as pd

CLASSES = ["Normal", "Crackle", "Wheeze", "Both"]
MODELS = ["ast", "cnn14", "mel_network", "yamnet"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["disjoint", "official"], default="disjoint")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="predictions")
    args = ap.parse_args()
    source, target = os.path.join(args.runs, args.split), os.path.join(args.out, args.split)
    os.makedirs(target, exist_ok=True)

    segments = pd.read_csv(os.path.join(source, "segments.csv.gz"))
    side = segments[args.split] == "test"
    for trained_on in ("cycles", "windows"):
        tables = {}
        for path in sorted(glob.glob(os.path.join(source, f"tensorflow_{trained_on}_seed*.npz"))):
            seed = int(path.split("seed")[1][:-4])
            p = dict(np.load(path))
            p.update(np.load(path.replace("tensorflow_", "pytorch_")))
            for key in [k for k in p if k.startswith("ast|test|")]:
                name = key[len("ast|test|"):]                       # for example windows or windows|running
                kind, _, variant = name.partition("|")
                keep = side & (segments.kind == kind) & ((segments.usable == 1) | (variant == "all_segments"))
                table = pd.DataFrame({"id": segments.id[keep].values, "seed": seed})
                for m in MODELS:
                    for i, c in enumerate(CLASSES):
                        table[f"{m}_{c}"] = p[f"{m}|test|{name}"][:, i]
                tables.setdefault(name.replace("|", "_"), []).append(table)
        for name, parts in tables.items():
            file = os.path.join(target, f"trained_on_{trained_on}_tested_on_{name}.csv.gz")
            pd.concat(parts).to_csv(file, index=False, float_format="%.6f")
            print(file)
    shutil.copy(os.path.join(source, "segments.csv.gz"), target)
    if args.split == "disjoint":
        os.makedirs("results", exist_ok=True)
        shutil.copy(os.path.join(source, "detector_quality.json"), "results")


if __name__ == "__main__":
    main()
