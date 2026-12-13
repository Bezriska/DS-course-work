"""Validate the completed synthetic datasets and assemble a local submission ZIP."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import soundfile as sf

from common import BASE_COUNTS, OWNER, QUOTAS, ROOT, SEED, read_csv, write_jsonl
from scenes import RATE
from sms import load_original, normalized

DATA = ROOT / "data"
SMS = DATA / "sms_spam/synthetic"
CLOTHO = DATA / "clotho/synthetic"


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def check_base(rows):
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate baseline IDs")
    if Counter(row["split"] for row in rows) != BASE_COUNTS:
        raise ValueError("Incorrect baseline split sizes")
    return {row["id"]: row for row in rows if row["split"] == "train"}


def check_quota(dataset, rows, train):
    expected = {(OWNER, method): count for method, count in zip(("generated", "augmented"), QUOTAS[dataset])}
    actual = Counter((row["owner"], row["method"]) for row in rows)
    if actual != expected or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{dataset}: incorrect quotas or duplicate IDs: {actual}")
    parents = set()
    for row in rows:
        if row["split"] != "train":
            raise ValueError(f"{row['id']}: synthetic object in evaluation")
        parent = row["parent_id"]
        if row["method"] == "generated":
            if parent:
                raise ValueError(f"{row['id']}: generated record has a parent")
        else:
            if parent not in train or parent in parents:
                raise ValueError(f"{row['id']}: parent is repeated or outside train: {parent}")
            parents.add(parent)
    return {method: actual[OWNER, method] for method in ("generated", "augmented")}


def check_sms(rows, train):
    known = {normalized(row[2]) for row in load_original()}
    manual = DATA / "sms_spam/manual/messages.csv"
    if manual.is_file():
        known.update(normalized(row["text"]) for row in read_csv(manual))
    for row in rows:
        key = normalized(row["text"])
        if not key or key in known:
            raise ValueError(f"{row['id']}: empty or repeated text")
        known.add(key)
        if row["label"] not in {"ham", "spam"}:
            raise ValueError(f"{row['id']}: invalid class")
        if row["parent_id"] and row["label"] != train[row["parent_id"]]["label"]:
            raise ValueError(f"{row['id']}: augmentation changed source class")
    return dict(Counter(row["label"] for row in rows))


def check_audio(rows, train):
    hashes = set()
    captions_outside_range = 0
    for row in rows:
        path = CLOTHO / row["file_name"]
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        peak = float(np.max(np.abs(samples))) if len(samples) else 0
        if rate != RATE or samples.shape[1] != 1 or not RATE * 15 <= len(samples) <= RATE * 30:
            raise ValueError(f"{path.name}: incorrect audio shape, duration or rate")
        if row["sample_rate"] != rate or abs(row["duration_sec"] - len(samples) / rate) > 1e-6:
            raise ValueError(f"{path.name}: manifest does not describe the actual audio")
        if not np.isfinite(peak) or not 1e-4 < peak < 0.999:
            raise ValueError(f"{path.name}: invalid, silent or clipped audio")
        digest = hashlib.sha256(samples.tobytes()).hexdigest()
        if digest in hashes:
            raise ValueError(f"{path.name}: duplicate audio stream")
        hashes.add(digest)
        captions = row["captions"]
        if len(captions) != 5 or not all(caption.strip() for caption in captions):
            raise ValueError(f"{path.name}: missing captions")
        outside = sum(not 8 <= len(caption.split()) <= 20 for caption in captions)
        if row["method"] == "generated" and (outside or len(set(captions)) != 5):
            raise ValueError(f"{path.name}: bad procedural captions")
        captions_outside_range += outside
        if row["method"] == "augmented":
            source = train[row["parent_id"]]
            if any(row[key] != source[key] for key in ("captions", "audio_license", "creator", "source_url")):
                raise ValueError(f"{path.name}: original captions or attribution were lost")
    return captions_outside_range


def pack(destination, rows, report_path):
    files = [
        SMS / "base_split.csv", SMS / "messages.csv", CLOTHO / "base_split.jsonl",
        CLOTHO / "manifest.jsonl", CLOTHO / "augmentation_sources.jsonl",
        ROOT / "docs/synthetic_enrichment.md", ROOT / "data/clotho/raw/LICENSE", report_path,
    ]
    files.extend(CLOTHO / row["file_name"] for row in rows)
    with ZipFile(destination, "x", ZIP_DEFLATED, compresslevel=5) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT), ZIP_STORED if path.suffix == ".flac" else ZIP_DEFLATED)
    with ZipFile(destination) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(files):
            raise ValueError("Archive verification failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="new ZIP path inside the project, normally dist/")
    args = parser.parse_args()
    sms_base = read_csv(SMS / "base_split.csv")
    sms = read_csv(SMS / "messages.csv")
    clotho_base = read_jsonl(CLOTHO / "base_split.jsonl")
    audio = read_jsonl(CLOTHO / "generated.jsonl") + read_jsonl(CLOTHO / "augmented.jsonl")
    sms_train, audio_train = check_base(sms_base), check_base(clotho_base)
    report = {
        "owner": OWNER,
        "seed": SEED,
        "baseline_per_dataset": BASE_COUNTS,
        "sms_counts": check_quota("sms", sms, sms_train),
        "clotho_counts": check_quota("clotho", audio, audio_train),
        "sms_labels": check_sms(sms, sms_train),
        "procedural_scenes": dict(Counter(row["scene"] for row in audio if row["method"] == "generated")),
        "augmented_original_captions_outside_8_to_20_words": check_audio(audio, audio_train),
        "synthetic_total": len(sms) + len(audio),
    }
    write_jsonl(CLOTHO / "manifest.jsonl", audio)
    report_dir = ROOT / "dist"
    report_dir.mkdir(exist_ok=True)
    report_path = report_dir / "synthetic_quality.json"
    text = json.dumps(report, ensure_ascii=False, indent=2)
    report_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.archive:
        pack(args.archive.resolve(), audio, report_path)
        print(f"Verified ZIP: {args.archive}")


if __name__ == "__main__":
    main()
