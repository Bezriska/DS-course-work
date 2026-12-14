"""Repeat the comparisons after removing all known augmentation sources."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from analyze import (
    COLORS,
    GROUPS,
    NAMES,
    OUT,
    SEED,
    LanguageModel,
    clean,
    fad,
    flatten,
    load,
    read_csv,
    save,
    write,
)
from threadpoolctl import threadpool_limits


def independent(groups, sms):
    def source(row):
        return clean(row["source_text"]) if sms else str(row["source_sound_id"])

    parents = {source(row) for row in groups["augmented"]}
    return [
        r
        for r in groups["original"]
        if (clean(r["text"]) if sms else str(r["sound_id"])) not in parents
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    output = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for j, dataset in enumerate(["sms_spam", "clotho"]):
        groups = load(dataset)
        base = independent(groups, j == 0)
        train = [r for r in base if r["split"] == "train"]
        test = [r for r in base if r["split"] != "train"]
        lm = LanguageModel(flatten(train))
        rows = [test, groups["generated"], groups["augmented"]]
        scores = [lm.ppl(flatten(rs)) for rs in rows]
        diversity = [
            float(r["distinct2_150"])
            for r in read_csv(OUT / (dataset + "_diversity.csv"))
            if r["group"] in GROUPS
        ]
        for ax, values in zip(axes, [scores, diversity]):
            for i, value in enumerate(values):
                pos = j + (i - 1) * 0.25
                ax.bar(
                    pos,
                    value,
                    color=COLORS[i],
                    width=0.22,
                    label=NAMES[i] if j == 0 else None,
                )
                ax.text(pos, value, f"{value:.2f}", ha="center", va="bottom")
        for group, score in zip(GROUPS, scores):
            output.append(
                {
                    "dataset": dataset,
                    "group": group,
                    "train": len(train),
                    "heldout": len(test),
                    "ppl": round(score, 3),
                }
            )
    write("ppl_control.csv", output)
    for ax, title in zip(
        axes,
        ["Перплексия без известных источников", "Разнообразие биграмм · Distinct-2"],
    ):
        ax.set_xticks([0, 1], ["SMS", "Подписи Clotho"])
        ax.set_title(title, pad=12)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.14),
    )
    save(fig, "text.png", "Язык   /   Предсказуемость и разнообразие")

    def matrix(rs):
        return np.array(
            [
                json.loads((args.cache / (r["id"] + ".json")).read_text())["embedding"]
                for r in rs
            ]
        )

    ref = matrix(train)
    rng = np.random.default_rng(SEED)
    mats = {g: matrix(rs) for g, rs in groups.items() if g != "original"}
    scores = {g: [] for g in groups}
    for _ in range(20):
        idx = rng.choice(len(ref), 300, replace=False)
        x = ref[idx[:150]]
        scores["original"].append(fad(x, ref[idx[150:]]))
        for g, mat in mats.items():
            scores[g].append(fad(x, mat[rng.choice(len(mat), 150, replace=False)]))
    write(
        "fad_control.csv",
        [
            {
                "group": g,
                "n_ref": len(ref),
                "mean": round(np.mean(s), 3),
                "sd": round(np.std(s, ddof=1), 3),
            }
            for g, s in scores.items()
        ],
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
