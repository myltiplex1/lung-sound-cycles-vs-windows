"""Draws Fig. 2 of the paper and the two figures of the supplement from the tables in results/.

usage: python code/6_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "figures")
SCORES, DIFFERENCES, DEVICES = (pd.read_csv(os.path.join(ROOT, "results", f"{n}.csv")) for n in ("scores", "differences", "stethoscopes"))
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Liberation Serif", "STIXGeneral"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.8, "legend.frameon": False})

BLUE, ORANGE, BLACK, GRAY = "#1F5AA6", "#C8600A", "0.1", "0.35"
STYLE = {"cycles": (BLUE, "o", BLUE), "windows": (ORANGE, "s", "white"), "change": (BLACK, "D", BLACK)}
SUFFIX = {"cycles": "cycle-trained", "windows": "window-trained"}
KEYS = {k: Line2D([], [], color=c, marker=m, mfc=f, mew=1.4, ms=6, lw=1.4) for k, (c, m, f) in STYLE.items()}
KEYS["normal"] = Line2D([], [], color=GRAY, lw=1, ls="--")
NAMES = {"cycles": "Trained on annotated cycles", "windows": "Trained on 4 s windows",
         "change": "Change with training segments", "normal": "Always answering normal"}
INPUTS = ["cycles", "detected", "detected2", "windows"]
UNITS = [("segments", "Each input scored on its own segments", "own segments"),
         ("frames", "All inputs scored on identical 0.25 s frames", "identical frames")]
CHANGE = "change with training segments"


def point(ax, x, value, style):
    color, marker, fill = STYLE[style]
    middle, low, high = value
    ax.errorbar(x, middle, yerr=[[middle - low], [high - middle]], fmt=marker, ms=6, color=color, mfc=fill, mew=1.4, lw=1.4, capsize=2.5)


def grid(ax):
    ax.grid(axis="y", color="0.9", lw=0.6)
    ax.set_axisbelow(True)


def legend(fig, keys, **where):
    fig.legend([KEYS[k] for k in keys], [NAMES[k] for k in keys], loc="upper center", ncol=len(keys), columnspacing=2, **where)


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=200)
    plt.close(fig)


def difference(model, unit, comparison):
    d = DIFFERENCES
    return d[(d.model == model) & (d.unit == unit) & (d.comparison == comparison)][["difference", "low", "high"]].values[0]


def main_results():
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.6))
    fig.subplots_adjust(left=.088, right=.99, top=.865, bottom=.095, wspace=.17, hspace=.60)
    for j, (unit, title, short) in enumerate(UNITS):
        top, bottom = axes[0, j], axes[1, j]
        for trained_on, shift in (("cycles", -0.13), ("windows", 0.13)):
            s = SCORES[(SCORES.model == "combined") & (SCORES.unit == unit) & (SCORES.trained_on == trained_on)].set_index("tested_on")
            for i, tested_on in enumerate(INPUTS):
                point(top, i + shift, s.loc[tested_on, ["score", "low", "high"]].values, trained_on)
            for i, name in enumerate(("cycles", "detector 1", "detector 2")):
                point(bottom, i + shift, difference("combined", unit, f"{name} - windows, {SUFFIX[trained_on]}"), trained_on)
        point(bottom, 3, difference("combined", unit, CHANGE), "change")
        top.axhline(.5, color=GRAY, lw=1, ls="--")
        top.set(xlim=(-.5, 3.5), ylim=(.445, .665), yticks=[.45, .50, .55, .60, .65])
        top.set_title(title, loc="left")
        top.set_xticks(range(4), ["Annotated\ncycles", "Detector 1", "Detector 2", "4 s\nwindows"])
        bottom.axhline(0, color=GRAY, lw=.9)
        bottom.axvline(2.5, color="0.75", lw=.8)
        bottom.set(xlim=(-.5, 3.5), ylim=(-.057, .057))
        bottom.set_yticks([-.04, -.02, 0, .02, .04], ["\u22120.04", "\u22120.02", "0", "+0.02", "+0.04"])
        bottom.set_xticks(range(4), ["Annotated\ncycles", "Detector 1", "Detector 2", "Change with\ntraining segments"])
        bottom.set_title(f"Differences from 4 s windows, {short}", loc="left")
        grid(top)
        grid(bottom)
    axes[0, 0].set_ylabel("ICBHI Score")
    axes[1, 0].set_ylabel("Difference in ICBHI Score")
    legend(fig, ["cycles", "windows", "normal"], bbox_to_anchor=(.53, 1.005))
    for ax, letter in zip(axes.ravel(), "abcd"):
        ax.text(-.10 if letter in "ac" else -.085, 1.09, f"({letter})", transform=ax.transAxes, fontweight="bold", fontsize=10)
    save(fig, "fig2_results")


def individual_models():
    models = [("ast", "AST"), ("cnn14", "CNN14"), ("mel_network", "Mel\nspectrogram\nnetwork"), ("yamnet", "YAMNet"), ("combined", "Combined\nmodel")]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0), sharey=True)
    fig.subplots_adjust(left=.125, right=.99, top=.79, bottom=.19, wspace=.08)
    for ax, (unit, title, _) in zip(axes, UNITS):
        for i, (model, _) in enumerate(models):
            point(ax, i - .22, difference(model, unit, "cycles - windows, cycle-trained"), "cycles")
            point(ax, i, difference(model, unit, "cycles - windows, window-trained"), "windows")
            point(ax, i + .22, difference(model, unit, CHANGE), "change")
        ax.axhline(0, color=GRAY, lw=.9)
        ax.set_xticks(range(5), [n for _, n in models])
        ax.set_xlim(-.5, 4.5)
        ax.set_yticks([-.02, 0, .02, .04], ["\u22120.02", "0", "+0.02", "+0.04"])
        ax.set_title(title, loc="left")
        grid(ax)
    axes[0].set_ylabel("Annotated cycles minus\nwindows (ICBHI Score)")
    legend(fig, ["cycles", "windows", "change"], bbox_to_anchor=(.55, 1.01))
    save(fig, "figS1_models")


def stethoscopes():
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.75), sharey=True)
    fig.subplots_adjust(left=.085, right=.99, top=.76, bottom=.17, wspace=.08)
    for ax, (device, name) in zip(axes, [("AKGC417L", "AKG C417L"), ("Litt3200", "Littmann 3200"), ("Meditron", "Meditron")]):
        d = DEVICES[DEVICES.device == device]
        for trained_on, shift in (("cycles", -0.13), ("windows", 0.13)):
            s = d[d.trained_on == trained_on].set_index("tested_on")
            for i, tested_on in enumerate(INPUTS):
                point(ax, i + shift, s.loc[tested_on, ["score", "low", "high"]].values, trained_on)
        ax.axhline(.5, color=GRAY, lw=1, ls="--")
        ax.set_xticks(range(4), ["Annotated\ncycles", "Detector\n1", "Detector\n2", "4 s\nwindows"])
        ax.set(xlim=(-.5, 3.5), ylim=(.32, .72))
        ax.set_title(f"{name} ({d.patients.iloc[0]} patients)", loc="left")
        grid(ax)
    axes[0].set_ylabel("ICBHI Score")
    legend(fig, ["cycles", "windows", "normal"], bbox_to_anchor=(.53, 1.01))
    save(fig, "figS2_stethoscopes")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    main_results()
    individual_models()
    stethoscopes()
