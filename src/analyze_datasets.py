"""EDA of the original splits and six training variants saved by the notebook."""

import argparse
import csv
import json
import re
from functools import cache
from pathlib import Path

import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"original_train": "Train", "validation": "Validation", "test": "Test"}
VARIANTS = {
    "baseline": "Исходный",
    "manual": "Ручной",
    "synthetic": "Вся синтетика",
    "combined": "Ручной + вся синтетика",
    "synthetic_matched": "Синтетика равного объёма",
    "combined_matched": "Ручной + синтетика равного объёма",
}
WORDS = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+")
DIGITS = re.compile(r"\d")
COLORS = ("#23638d", "#b65127")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_groups(run):
    splits = {name: [] for name in SPLITS}
    for row in read_csv(run / "split_assignments.csv"):
        splits[row["split"]].append(row)
    variants = {name: read_csv(run / name / "train_manifest.csv") for name in VARIANTS}
    if [row["id"] for row in splits["original_train"]] != [
        row["id"] for row in variants["baseline"]
    ]:
        raise ValueError(f"{run}: исходный train расходится с манифестом baseline")
    additions = {
        name: [row for row in rows if row["origin"] != "original"]
        for name, rows in variants.items()
        if name != "baseline"
    }
    return {"split": splits, "variant": variants, "addition": additions}


def sms_features(row):
    text = row["text"]
    return len(text), len(WORDS.findall(text)), bool(DIGITS.search(text))


def sms_summary(groups):
    summary = []
    for scope, sets in groups.items():
        for name, rows in sets.items():
            for label in ("ham", "spam"):
                features = [sms_features(row) for row in rows if row["label"] == label]
                if not features:
                    continue
                chars, words, digits = np.asarray(features).T
                q25, q50, q75, q90 = np.percentile(chars, [25, 50, 75, 90])
                summary.append(dict(
                    scope=scope, group=name, label=label, count=len(chars),
                    class_pct=round(100 * len(chars) / len(rows), 2),
                    chars_q25=round(float(q25), 2), chars_median=round(float(q50), 2),
                    chars_q75=round(float(q75), 2), chars_q90=round(float(q90), 2),
                    words_median=float(np.median(words)),
                    with_digits_pct=round(100 * float(digits.mean()), 2),
                ))
    return summary


@cache
def audio_features(path):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(samples):
        raise ValueError(f"Пустой аудиофайл: {path}")
    mono = samples.mean(axis=1)
    power = float(np.mean(mono ** 2, dtype=np.float64))
    return len(samples) / rate, 10 * np.log10(max(power, 1e-12)), rate, samples.shape[1]


def audio_summary(groups):
    summary = []
    for scope, sets in groups.items():
        for name, rows in sets.items():
            acoustics = [audio_features(ROOT / row["audio"]) for row in rows]
            duration, rms, rate, channels = np.asarray(acoustics).T
            captions = [json.loads(row["captions"]) for row in rows]
            lengths = [np.mean([len(WORDS.findall(text)) for text in texts]) for texts in captions]
            stats = dict(scope=scope, group=name, clips=len(rows),
                         total_hours=round(float(duration.sum()) / 3600, 3),
                         mono_pct=round(100 * float((channels == 1).mean()), 2),
                         sample_rates_hz=" ".join(str(int(v)) for v in sorted(set(rate))),
                         captions_per_clip_mean=round(float(np.mean(list(map(len, captions)))), 3))
            for key, values in (("seconds", duration), ("rms_dbfs", rms), ("caption_words", lengths)):
                for suffix, value in zip(("q25", "median", "q75"), np.percentile(values, [25, 50, 75])):
                    stats[f"{key}_{suffix}"] = round(float(value), 2)
            summary.append(stats)
        print(f"Clotho: {scope} done ({audio_features.cache_info().currsize} unique audio files)")
    return summary


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#dbe2e8", linewidth=0.7)
    ax.set_axisbelow(True)


def intervals(ax, selected, groups, metric, shift=0.0, color=COLORS[0], label=None):
    rows = {row["group"]: row for row in selected}
    positions = [pos + shift for pos, group in enumerate(groups) if group in rows]
    ordered = [rows[group] for group in groups if group in rows]
    medians = np.array([row[f"{metric}_median"] for row in ordered])
    lower = [row[f"{metric}_q25"] for row in ordered]
    upper = [row[f"{metric}_q75"] for row in ordered]
    ax.errorbar(medians, positions, xerr=[medians - lower, upper - medians],
                fmt="o", markersize=4, capsize=3, color=color, label=label)


def finish_figure(fig, axes, names, path):
    for index, ax in enumerate(axes):
        ax.set_yticks(range(len(names)), labels=list(names.values()) if index == 0 else [])
        ax.set_ylim(len(names) - 0.6, -0.6)
        if index:
            ax.tick_params(left=False)
        style_axis(ax)
    fig.savefig(path, dpi=175, bbox_inches="tight")
    plt.close(fig)


def plot_sms(summary, scope, names, path):
    selected = [row for row in summary if row["scope"] == scope]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for label, offset, color in zip(("ham", "spam"), (-0.13, 0.13), COLORS):
        rows = [row for row in selected if row["label"] == label]
        intervals(axes[0], rows, names, "chars", offset, color, label)
        by_name = {row["group"]: row for row in rows}
        axes[1].barh([pos + offset for pos, group in enumerate(names) if group in by_name],
                     [by_name[group]["with_digits_pct"] for group in names if group in by_name],
                     height=0.20, color=color)
    axes[0].set_xlabel("Длина SMS, символы (медиана и IQR)")
    axes[0].legend(loc="best", frameon=False)
    axes[1].set_xlabel("Сообщения с цифрами, %")
    axes[1].set_xlim(0, 100)
    finish_figure(fig, axes, names, path)


def plot_audio(summary, scope, names, path):
    selected = [row for row in summary if row["scope"] == scope]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), layout="constrained")
    for ax, metric, title in zip(
        axes, ("seconds", "rms_dbfs", "caption_words"),
        ("Длительность, с", "Уровень RMS, дБFS", "Слов в подписи"),
    ):
        intervals(ax, selected, names, metric)
        ax.set_xlabel(title)
    finish_figure(fig, axes, names, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sms-run", type=Path, required=True)
    parser.add_argument("--clotho-run", type=Path, required=True)
    parser.add_argument("--tables", type=Path, default=ROOT / "docs/analysis")
    parser.add_argument("--figures", type=Path, default=ROOT / "reports/figures")
    args = parser.parse_args()
    args.tables.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    for name, run, summarize, plot in (
        ("sms", args.sms_run, sms_summary, plot_sms),
        ("clotho", args.clotho_run, audio_summary, plot_audio),
    ):
        print(f"EDA: {name}")
        summary = summarize(load_groups(run))
        write_csv(args.tables / f"eda_{name}.csv", summary)
        plot(summary, "split", SPLITS, args.figures / f"eda-{name}-splits.png")
        plot(summary, "variant", VARIANTS, args.figures / f"eda-{name}-variants.png")


if __name__ == "__main__":
    main()
