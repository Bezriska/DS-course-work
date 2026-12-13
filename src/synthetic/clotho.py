"""Generate procedural scenes and augment licensed training WAVs from Clotho v2.1."""
import argparse
from fractions import Fraction
from itertools import chain
from pathlib import Path
import random
import unicodedata

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt
import soundfile as sf

from common import BASE_COUNTS, OWNER, QUOTAS, ROOT, SEED, read_csv, write_jsonl
from scenes import CAPTIONS, RATE, render

RAW = ROOT / "data/clotho/raw"
OUT = ROOT / "data/clotho/synthetic"
OFFICIAL = {"train": "development", "validation": "validation", "test": "evaluation"}
CAPTION_LICENSE = "https://zenodo.org/records/4783391/files/LICENSE"
ORIGIN = "https://zenodo.org/records/4783391"


def base_split(rng):
    # Reserve IDs against both held-out splits before picking the train split.
    seen_ids = set()
    splits = {}
    for split in ("test", "validation", "train"):
        official = OFFICIAL[split]
        metadata = {row["file_name"]: row for row in read_csv(RAW / f"clotho_metadata_{official}.csv", "latin-1")}
        captions = read_csv(RAW / f"clotho_captions_{official}.csv")
        rng.shuffle(captions)
        selected = []
        for row in captions:
            name = row["file_name"]
            meta = metadata.get(name)
            if meta is None:
                continue
            sound_id = meta["sound_id"].strip()
            if not sound_id.isdecimal() or sound_id in seen_ids:
                continue
            selected.append(dict(id=f"clotho_{sound_id}", split=split, original_split=official, file_name=name,
                                 sound_id=sound_id, source_url=meta["sound_link"], creator=meta["manufacturer"],
                                 audio_license=meta["license"], caption_license=CAPTION_LICENSE,
                                 captions=[row[f"caption_{i}"] for i in range(1, 6)]))
            seen_ids.add(sound_id)
            if len(selected) == BASE_COUNTS[split]:
                break
        assert len(selected) == BASE_COUNTS[split], split
        splits[split] = selected
    return list(chain.from_iterable(splits[split] for split in BASE_COUNTS))


def augmentation_plan(base):
    rng = random.Random(SEED + 2)
    train = [row for row in base if row["split"] == "train"
             and any(rule in row["audio_license"].lower() for rule in ("/publicdomain/zero/", "/licenses/by/"))]
    rng.shuffle(train)
    expected = QUOTAS["clotho"][1]
    if len(train) < expected:
        raise ValueError(f"Only {len(train)} CC0/CC BY train parents available, need {expected}")
    return train[:expected]


def augment(samples, sample_rate, seed):
    rng = np.random.default_rng(seed)
    signal = samples.mean(axis=1, dtype=np.float32)
    if sample_rate != RATE:
        ratio = Fraction(RATE, sample_rate)
        signal = resample_poly(signal, ratio.numerator, ratio.denominator)
    # Pad the rare file one sample short of 15 s after conversion.
    if len(signal) < RATE * 15 and len(signal) >= RATE * 15 - 2:
        signal = np.pad(signal, (0, RATE * 15 - len(signal)))
    if not RATE * 15 <= len(signal) <= RATE * 30:
        raise ValueError(f"Unexpected Clotho duration {len(signal) / RATE:.6f} s")
    gain_db = float(rng.choice([rng.uniform(-5.0, -2.0), rng.uniform(1.0, 3.0)]))
    cutoff = float(rng.uniform(7100, 9900))
    weight = float(rng.uniform(.25, .48))
    filtered = sosfilt(butter(2, cutoff, fs=RATE, output="sos"), signal)
    result = ((1 - weight) * signal + weight * filtered) * (10 ** (gain_db / 20))
    peak = float(np.max(np.abs(result)))
    if not np.isfinite(peak) or peak <= 1e-5:
        raise ValueError("Invalid or silent source")
    limiter = min(1.0, .96 / peak)
    return result * limiter, dict(gain_db=gain_db, lowpass_hz=cutoff, filter_mix=weight, peak_scale=limiter)


def audio_record(item_id, method, samples, seed, captions, **details):
    path = OUT / "audio" / f"{item_id}.flac"
    sf.write(path, samples, RATE, subtype="PCM_16")
    return dict(id=item_id, owner=OWNER, method=method, split="train",
                file_name=f"audio/{path.name}", sample_rate=RATE, duration_sec=round(len(samples) / RATE, 6),
                seed=seed, captions=captions, **details)


def generate_audio():
    scenes = list(CAPTIONS)
    order = random.Random(SEED + 3)
    records = []
    count = QUOTAS["clotho"][0]
    plan = [scenes[index % len(scenes)] for index in range(count)]
    order.shuffle(plan)
    for index, scene in enumerate(plan, 1):
        item_id = f"clotho_{OWNER}_generated_{index:03d}"
        seed = SEED + 100_000 + index
        signal = render(scene, seed)
        captions = CAPTIONS[scene]
        offset = seed % len(captions)
        captions = captions[offset:] + captions[:offset]
        records.append(audio_record(item_id, "generated", signal, seed, captions,
                                    parent_id="", technique="procedural_dsp", scene=scene))
    print(f"Clotho {OWNER}: {count} procedural scenes", flush=True)
    write_jsonl(OUT / "generated.jsonl", records)


def augment_audio(parents, wav_dir):
    files = {unicodedata.normalize("NFC", path.name): path for path in wav_dir.glob("*.wav")}
    missing = [row["file_name"] for row in parents
               if unicodedata.normalize("NFC", row["file_name"]) not in files]
    if missing:
        raise ValueError(f"{len(missing)} source WAVs are missing from {wav_dir}; first: {missing[:3]}")
    records = []
    selected = iter(parents)
    count = QUOTAS["clotho"][1]
    for index in range(1, count + 1):
        source = next(selected)
        path = files[unicodedata.normalize("NFC", source["file_name"])]
        samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        seed = SEED + 500_000 + index
        signal, settings = augment(samples, sample_rate, seed)
        item_id = f"clotho_{OWNER}_augmented_{index:03d}"
        records.append(audio_record(
            item_id, "augmented", signal, seed, source["captions"],
            parent_id=source["id"], technique="gain_and_mild_eq", parameters=settings,
            original_file_name=source["file_name"], source_url=source["source_url"],
            creator=source["creator"], audio_license=source["audio_license"],
            caption_license=source["caption_license"], dataset_url=ORIGIN,
        ))
    print(f"Clotho {OWNER}: {count} augmented training clips", flush=True)
    write_jsonl(OUT / "augmented.jsonl", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("plan", "generate", "augment"), required=True)
    parser.add_argument("--wav-dir", type=Path, help="directory with extracted development WAVs")
    args = parser.parse_args()
    base = base_split(random.Random(SEED + 1))
    parents = augmentation_plan(base)
    if args.phase == "plan":
        write_jsonl(OUT / "base_split.jsonl", base)
        write_jsonl(OUT / "augmentation_sources.jsonl", parents)
        print(f"Clotho: {len(base)} base, {len(parents)} training parents for augmentation")
    else:
        (OUT / "audio").mkdir(exist_ok=True, parents=True)
        if args.phase == "generate":
            generate_audio()
        else:
            if args.wav_dir is None:
                parser.error("--wav-dir is required for --phase augment")
            augment_audio(parents, args.wav_dir)


if __name__ == "__main__":
    main()
