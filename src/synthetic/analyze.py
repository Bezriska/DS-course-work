"""Recompute the tables and plots accompanying docs/analysis/README.md."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import functools
import itertools
import operator

import matplotlib.pyplot as plt
import numpy as np
from audio_features import ROOT, read
from common import read_csv
from scipy.stats import ks_2samp, mannwhitneyu
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize
from sms import load_original
from threadpoolctl import threadpool_limits

OUT = ROOT / "docs/analysis"
SEED = 42
GROUPS = ["original", "generated", "augmented"]
NAMES = ["Оригиналы", "Генерация", "Аугментация"]
COLORS = ["#305487", "#ce5424", "#048475"]


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def clean(text):
    return " ".join(text.lower().split())


def texts(row):
    if "text" in row:
        return [row["text"]]
    if "captions" in row:
        return row["captions"]
    return [row[k] for k in sorted(row) if re.fullmatch("caption_[1-5]", k)]


def load(dataset):
    path = ROOT / "data" / dataset / "synthetic"
    base = (
        read_csv(path / "base_split.csv")
        if dataset == "sms_spam"
        else read(path / "base_split.jsonl")
    )
    groups = {"original": base}
    for method in GROUPS[1:]:
        groups[method] = []
        for author in ["maxim", "vitaliy"]:
            rows = read(path / f"{method}_{author}.jsonl")
            if not all(r["method"] == method for r in rows):
                raise ValueError(method)
            groups[method + "_" + author] = rows
            groups[method].extend(rows)
    groups["synthetic"] = groups["generated"] + groups["augmented"]
    rows = base + groups["synthetic"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated ID")
    for r in rows:
        if not texts(r) or not all(t.strip() for t in texts(r)):
            raise ValueError(r["id"])
    return groups


class LanguageModel:
    """Interpolated character trigram with a fixed alphabet and additive smoothing."""

    def __init__(self, corpus):
        self.counts = defaultdict(Counter)
        self.total = Counter()
        for text in corpus:
            for a, b, c in self.triples(text):
                for key in ("", b, a + b):
                    self.counts[key][c] += 1
                    self.total[key] += 1

    @staticmethod
    def triples(text):
        s = "^^" + re.sub("[^a-z0-9 ]", "~", clean(text)) + "$"
        return zip(s, s[1:], s[2:])

    def ppl(self, corpus):
        hist = Counter(t for text in corpus for t in self.triples(text))
        loss = 0
        for (a, b, c), count in hist.items():
            prob = sum(
                w * (self.counts[key][c] + 0.1) / (self.total[key] + 3.9)
                for key, w in [("", 0.05), (b, 0.15), (a + b, 0.8)]
            )
            loss -= count * math.log(prob)
        return math.exp(loss / hist.total())


def flatten(rows):
    return [t for r in rows for t in texts(r)]


def describe_text(dataset, groups):
    train = [r for r in groups["original"] if r["split"] == "train"]
    hold = [r for r in groups["original"] if r["split"] != "train"]
    lm = LanguageModel(flatten(train))
    original = set(map(clean, flatten(groups["original"])))
    stats = []
    for group, rows in {**groups, "heldout": hold}.items():
        corpus = flatten(rows)
        counts = Counter(map(clean, corpus))
        lengths = [len(t.split()) for t in corpus]
        words = [re.findall("[a-z0-9]+", t.lower()) for t in corpus]
        pairs = Counter(pair for w in words for pair in itertools.pairwise(w))
        sms = dataset == "sms_spam"
        stats.append(
            {
                "group": group,
                "objects": len(rows),
                "texts": len(corpus),
                "unique": len(counts),
                "max_frequency": max(counts.values()),
                "vocabulary": len(set.union(*map(set, words))),
                "distinct2": round(len(pairs) / pairs.total(), 4),
                "median_words": np.median(lengths),
                "mean_words": round(np.mean(lengths), 2),
                "outside_8_20": "" if sms else sum(not 8 <= n <= 20 for n in lengths),
                "spam": sum(r["label"] == "spam" for r in rows) if sms else "",
                "matches_base": sum(counts[k] for k in counts.keys() & original)
                if group not in ("original", "heldout")
                else "",
                "ppl": "" if group == "original" else round(lm.ppl(corpus), 3),
            }
        )
    write(dataset + "_text.csv", stats)


def audit(dataset, groups):
    sms = dataset == "sms_spam"
    base = {
        clean(r["text"]) if sms else str(r["sound_id"]): r for r in groups["original"]
    }
    labels = defaultdict(set)
    if sms:
        for _, label, t in load_original():
            labels[clean(t)].add(label)
    details = []
    for r in groups["augmented"]:
        key = clean(r["source_text"]) if sms else str(r["source_sound_id"])
        parent = base.get(key, {})
        details.append(
            {
                "id": r["id"],
                "parent_id": parent.get("id", ""),
                "split": parent.get("split", "outside"),
                "label_check": (
                    "unknown"
                    if key not in labels
                    else "ok"
                    if r["label"] in labels[key]
                    else "conflict"
                )
                if sms
                else "",
                "unchanged": clean(r["text"]) == key if sms else "",
            }
        )
    write(dataset + "_parents.csv", details)
    if sms:
        matches = [r["id"] for r in groups["synthetic"] if clean(r["text"]) in labels]
        print("Matches full UCI", matches[:10], len(matches))
    print(
        dataset,
        Counter(r["split"] for r in details),
        Counter(r["label_check"] for r in details),
    )


def save(fig, filename, title):
    fig.suptitle(title, x=0.03, ha="left", fontsize=16, weight="bold", color="#192e43")
    fig.tight_layout(rect=(0, 0, 1, 0.95), pad=1.6)
    fig.savefig(OUT / filename, dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def distributions(name, title, metrics):
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 3.7))
    tests = []
    for ax, (label, samples) in zip(axes, metrics.items()):
        for i, x in enumerate(samples):
            ax.ecdf(x, color=COLORS[i], lw=2, label=NAMES[i])
            if i:
                ks = ks_2samp(samples[0], x, method="asymp")
                u = mannwhitneyu(x, samples[0], method="asymptotic")
                tests.append(
                    {
                        "metric": label,
                        "group": GROUPS[i],
                        "n": len(x),
                        "ks_D": round(ks.statistic, 4),
                        "ks_p": f"{ks.pvalue:.4g}",
                        "mw_p": f"{u.pvalue:.4g}",
                        "rank_biserial": round(
                            2 * u.statistic / (len(x) * len(samples[0])) - 1, 4
                        ),
                    }
                )
        ax.set_xlabel(label)
        ax.grid(axis="y", alpha=0.18)
        ax.set_ylim(0, 1.04)
    axes[0].set_ylabel("Накопленная доля")
    axes[-1].legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, name + ".png", title)
    write(name + "_tests.csv", tests)


def map_points(groups, features=None):
    rows = functools.reduce(operator.iadd, (groups[g] for g in GROUPS), [])
    if features is None:
        tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(
            [" ".join(texts(r)) for r in rows]
        )
        features = TruncatedSVD(50, random_state=SEED).fit_transform(tfidf)
    coords = TSNE(
        random_state=SEED, perplexity=35, init="pca", max_iter=1000
    ).fit_transform(normalize(features))
    return np.split(coords, np.cumsum([len(groups[g]) for g in GROUPS[:-1]]))


def maps(panels):
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.8))
    for ax, (title, coords) in zip(axes, panels.items()):
        for i, xy in enumerate(coords):
            ax.scatter(*xy.T, s=6, c=COLORS[i], alpha=0.55, lw=0, label=NAMES[i])
        ax.set_title(title, fontsize=12)
        ax.set_axis_off()
    axes[1].legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        ncol=3,
        markerscale=2,
    )
    save(fig, "tsne.png", "t-SNE   /   Каждая точка соответствует одному объекту")


def fad(x, y):
    """Gaussian Fréchet distance via the nuclear norm of centered X Y^T."""
    mu, nu = x.mean(axis=0), y.mean(axis=0)
    a = (x - mu) / np.sqrt(len(x) - 1)
    b = (y - nu) / np.sqrt(len(y) - 1)
    cross = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    return max(
        0.0, float(np.sum((mu - nu) ** 2) + np.sum(a * a) + np.sum(b * b) - 2 * cross)
    )


def compare_audio(groups, cache):
    groups = dict(groups)
    groups["original"] = [r for r in groups["original"] if r["split"] == "train"]
    rows = groups["original"] + groups["synthetic"]
    feats = {
        r["id"]: json.loads((cache / (r["id"] + ".json")).read_text()) for r in rows
    }

    def values(group, key):
        return np.array([feats[r["id"]][key] for r in groups[group]])

    def emb(group):
        return values(group, "embedding")

    print("Waveform duplicates", len(rows) - len({v["digest"] for v in feats.values()}))
    summaries, issues = [], []
    for r in groups["synthetic"]:
        f = feats[r["id"]]
        if (
            abs(f["seconds"] - r["duration_sec"]) > 0.1
            or not 15 <= f["seconds"] <= 30
            or f["peak"] >= 0.9999
            or f["rms_db"] < -60
        ):
            issues.append(
                dict(
                    id=r["id"],
                    declared=r["duration_sec"],
                    **{k: f[k] for k in ["seconds", "peak", "rms_db"]},
                )
            )
    print("Audio flags", len(issues))
    if issues:
        write("audio_flags.csv", issues)
    ref = emb("original")
    rng = np.random.default_rng(SEED)
    emb_cache = {g: emb(g) for g in groups}
    samples = {g: [] for g in groups}
    for _ in range(20):
        idx = rng.choice(len(ref), 300, replace=False)
        x = ref[idx[:150]]
        for g in groups:
            y = (
                ref[idx[150:]]
                if g == "original"
                else emb_cache[g][rng.choice(len(groups[g]), 150, replace=False)]
            )
            samples[g].append(fad(x, y))
    for group, rs in groups.items():
        seconds = values(group, "seconds")
        summaries.append(
            {
                "group": group,
                "n": len(rs),
                "rates": "/".join(map(str, np.unique(values(group, "rate")))),
                "channels": "/".join(map(str, np.unique(values(group, "channels")))),
                "hours": round(seconds.sum() / 3600, 3),
                "median_sec": round(np.median(seconds), 3),
                "outside": int(((seconds < 15) | (seconds > 30)).sum()),
                "near_full": int((values(group, "peak") >= 0.9999).sum()),
                "quiet": int((values(group, "rms_db") < -60).sum()),
                "median_db": round(np.median(values(group, "rms_db")), 2),
                "centroid_hz": round(np.median(values(group, "centroid")), 1),
                "FAD150": round(np.mean(samples[group]), 3),
                "sd": round(np.std(samples[group], ddof=1), 3),
            }
        )
    write("audio.csv", summaries)
    distributions(
        "audio",
        "Clotho   /   Свойства звуковых сигналов",
        {
            label: [values(g, k) for g in GROUPS]
            for label, k in [
                ("Длительность, с", "seconds"),
                ("Уровень RMS, дБFS", "rms_db"),
                ("Спектральный центроид, Гц", "centroid"),
            ]
        },
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = [
        "Контроль",
        "Генерация",
        "Максим • синтез",
        "Виталий • синтез",
        "Аугментация",
        "Максим • аугм.",
        "Виталий • аугм.",
        "Вся синтетика",
    ]
    for i, row in enumerate(summaries):
        value = row["FAD150"]
        color = (COLORS[0], *[COLORS[1]] * 3, *[COLORS[2]] * 3, "#554678")[i]
        ax.barh(
            i,
            value,
            color=color,
            height=0.58,
            xerr=row["sd"],
            capsize=3,
            ecolor="#243244",
        )
        ax.text(
            value + row["sd"] + 0.02 * max(r["FAD150"] for r in summaries),
            i,
            f"{value:.2f}",
            va="center",
        )
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
    ax.set_xlabel(
        "FAD на признаках YAMNet, среднее ± стандартное отклонение по 20 подвыборкам"
    )
    save(fig, "fad.png", "Clotho   /   Расстояние до оригинальных записей")
    return map_points(groups, np.vstack([emb(g) for g in GROUPS]))


def diversity(dataset, groups):
    rng = np.random.default_rng(SEED)
    output = []
    for group, rows in groups.items():
        corpus = flatten(rows)
        tokens = [re.findall("[a-z0-9]+", t.lower()) for t in corpus]
        pairs = [list(itertools.pairwise(t)) for t in tokens]
        scores = []
        for _ in range(100):
            idx = rng.choice(len(corpus), 150, replace=False)
            pool = [p for i in idx for p in pairs[i]]
            scores.append(
                [len(set(pool)) / len(pool), len({clean(corpus[i]) for i in idx}) / 150]
            )
        output.append(
            {
                "group": group,
                "distinct2_150": round(np.mean(scores, axis=0)[0], 4),
                "unique_150": round(np.mean(scores, axis=0)[1], 4),
            }
        )
    write(dataset + "_diversity.csv", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    sms, audio = load("sms_spam"), load("clotho")
    for dataset, groups in [("sms_spam", sms), ("clotho", audio)]:
        describe_text(dataset, groups)
        audit(dataset, groups)
        diversity(dataset, groups)
    distributions(
        "lengths",
        "Длина сообщений и подписей",
        {
            label: [[len(t.split()) for t in flatten(d[g])] for g in GROUPS]
            for label, d in [("SMS, слов", sms), ("Подписи Clotho, слов", audio)]
        },
    )
    acoustic = compare_audio(audio, args.cache)
    maps(
        {
            "SMS · TF-IDF": map_points(sms),
            "Подписи · TF-IDF": map_points(audio),
            "Аудио · YAMNet": acoustic,
        }
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
