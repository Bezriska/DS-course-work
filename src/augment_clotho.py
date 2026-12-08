"""Один аугментированный WAV на запись из Clotho v2.1 development.

Запуск из корня проекта:
    python src/augment_clotho.py --download --author vitaliy
    python src/augment_clotho.py --download --author maxim --exclude data/clotho/synthetic/augmented_vitaliy.jsonl

С --download скачивает только выбранные WAV в raw/development. Локальный
режим использует WAV из raw/development или raw. У каждого автора свой
префикс WAV в synthetic/audio и свой synthetic/augmented_{author}.jsonl.

Зависимости: python -m pip install numpy soundfile librosa
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

if TYPE_CHECKING:
    import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CLOTHO = ROOT / "data/clotho"
SAMPLE_RATE = 44_100
METADATA_FILE = "clotho_metadata_development.csv"
CAPTIONS_FILE = "clotho_captions_development.csv"
MIRROR_CAPTIONS_FILE = "development_captions.csv"
CAPTION_KEYS = tuple(f"caption_{i}" for i in range(1, 6))
MIRROR_AUDIO = (
    "https://huggingface.co/datasets/AdoptedIrelia/clotho/resolve/"
    "4900022e1a7cf222845fe393250348c9703da7d1/clotho/development/"
)
MIRROR_CAPTIONS = (
    "https://raw.githubusercontent.com/felixgontier/dcase-2023-baseline/"
    "4f89d0b98ae60a8b60ecde63fbbe6eb3f5acc795/data/development_captions.csv"
)
# Каждый блок из 34 файлов даёт 12 вариантов с шумом, 11 с темпом и 11 с высотой.
METHODS = ("noise", "tempo", "pitch") * 11 + ("noise",)


def fetch(url: str) -> bytes:
    for delay in (1, 2, 0):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except HTTPError as exc:
            if not delay or exc.code not in (408, 429, 500, 502, 503, 504):
                raise
        except (URLError, TimeoutError, ConnectionError):
            if not delay:
                raise
        time.sleep(delay)
    raise AssertionError("Недостижимо")


def write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_bytes(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_captions(raw: Path, download: bool) -> dict[str, list[str]]:
    official = raw / CAPTIONS_FILE
    if official.is_file():
        with official.open(encoding="utf-8-sig", newline="") as handle:
            return {
                row["file_name"]: [row[key] for key in CAPTION_KEYS]
                for row in csv.DictReader(handle)
            }

    mirror = raw / MIRROR_CAPTIONS_FILE
    if not mirror.is_file() and download:
        print("Скачиваю подписи development из репозитория DCASE baseline.", flush=True)
        payload = fetch(MIRROR_CAPTIONS)
    elif mirror.is_file():
        payload = mirror.read_bytes()
    else:
        raise FileNotFoundError(f"Положите {CAPTIONS_FILE} в {raw} или добавьте --download.")

    captions: dict[str, list[str]] = {}
    with io.StringIO(payload.decode("utf-8-sig"), newline="") as handle:
        for row in csv.DictReader(handle):
            captions.setdefault(row["fname"], []).append(row["raw_text"])
    if not captions:
        raise ValueError("CSV с подписями development пуст.")
    if not mirror.exists():
        write_atomic(mirror, payload)
    return captions


def load_audio(path: Path) -> np.ndarray:
    import numpy as np
    import soundfile as sf

    samples, sample_rate = sf.read(path, dtype="float32")
    if samples.ndim != 1 or sample_rate != SAMPLE_RATE:
        raise ValueError(f"{path.name}: ожидается исходный Clotho WAV, моно, 44 100 Гц.")
    if not samples.size or not np.isfinite(samples).all() or not np.any(samples):
        raise ValueError(f"{path.name}: пустой или некорректный сигнал.")
    return samples


def augment(samples: np.ndarray, kind: str, seed: int) -> tuple[np.ndarray, dict]:
    import numpy as np

    rng = np.random.default_rng(seed)
    if kind == "noise":
        snr_db = int(rng.integers(25, 36))
        noise = rng.standard_normal(samples.shape, dtype=np.float32)
        rms_ratio = np.sqrt(np.mean(samples**2) / np.mean(noise**2))
        scaled_noise = noise * (rms_ratio * 10 ** (-snr_db / 20))
        return samples + scaled_noise, {"type": kind, "snr_db": snr_db}

    import librosa

    if kind == "tempo":
        rate = float(rng.choice((0.95, 1.05)))
        if not 15 <= len(samples) / SAMPLE_RATE / rate <= 30:
            rate = 0.95 if rate > 1 else 1.05
        return librosa.effects.time_stretch(samples, rate=rate), {"type": kind, "rate": rate}

    semitones = int(rng.choice((-1, 1)))
    shifted = librosa.effects.pitch_shift(samples, sr=SAMPLE_RATE, n_steps=semitones)
    return shifted, {"type": kind, "semitones": semitones}


def save_audio(path: Path, samples: np.ndarray) -> None:
    import numpy as np
    import soundfile as sf

    if not samples.size or not np.isfinite(samples).all():
        raise ValueError(f"{path.name}: аугментация вернула некорректный сигнал.")
    peak = float(np.max(np.abs(samples)))
    if peak > 0.999:
        samples = samples * (0.999 / peak)
    buffer = io.BytesIO()
    sf.write(buffer, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    write_atomic(path, buffer.getvalue())


def project_path(path: Path) -> str:
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def read_manifest(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def run(args: argparse.Namespace) -> None:
    import soundfile as sf

    raw = args.raw_dir.resolve()
    development = raw / "development"
    output = args.output_dir.resolve()
    author = args.author
    prefix = "v_aug" if author == "vitaliy" else f"aug_{author}"
    manifest = output / f"augmented_{author}.jsonl"
    seen_sound_ids = set()
    if args.exclude is not None:
        if args.exclude.resolve() == manifest:
            raise ValueError("--exclude должен указывать на реестр другого автора.")
        seen_sound_ids = {row["source_sound_id"] for row in read_manifest(args.exclude)}

    with (raw / METADATA_FILE).open(encoding="latin-1", newline="") as handle:
        metadata = {row["file_name"]: row for row in csv.DictReader(handle)}
    captions = read_captions(raw, args.download)
    names = sorted(metadata)
    random.Random(args.seed).shuffle(names)

    selected = []
    for name in names:
        if Path(name).name != name or Path(name).suffix.lower() != ".wav":
            continue
        source = development / name
        if not source.is_file() and (raw / name).is_file():
            source = raw / name
        sound_id = metadata[name]["sound_id"]
        if sound_id in seen_sound_ids or (not args.download and not source.is_file()):
            continue
        if len(captions.get(name, ())) != len(CAPTION_KEYS):
            continue
        selected.append((name, source))
        seen_sound_ids.add(sound_id)
        if len(selected) == args.count:
            break
    if len(selected) < args.count:
        raise ValueError(
            f"Найдено {len(selected)} из {args.count} исходников с подписями. "
            "Проверьте raw/development или запустите с --download."
        )

    records = read_manifest(manifest) if manifest.is_file() else []
    for position, row in enumerate(records[: args.count], start=1):
        name, _ = selected[position - 1]
        if (
            row.get("id") != f"{prefix}_{position:04d}"
            or row.get("source_file_name") != name
            or row.get("seed") != args.seed + position - 1
        ):
            raise ValueError(
                f"{manifest} содержит другую выборку. "
                "Используйте прежние параметры или укажите другой --output-dir."
            )

    created = 0
    for position, (name, source) in enumerate(selected, start=1):
        identifier = f"{prefix}_{position:04d}"
        destination = output / "audio" / f"{identifier}.wav"
        previous = records[position - 1] if position <= len(records) else None
        if previous is not None and destination.is_file() and source.is_file():
            continue

        if not source.is_file():
            print(f"[{position}/{args.count}] Скачиваю {name}", flush=True)
            payload = fetch(MIRROR_AUDIO + quote(name, safe=""))
            info = sf.info(io.BytesIO(payload))
            if info.format != "WAV" or info.samplerate != SAMPLE_RATE or info.channels != 1:
                raise ValueError(f"Зеркало вернуло файл в неожиданном формате: {name}")
            write_atomic(source, payload)
        if previous is not None and destination.is_file():
            continue

        print(f"[{position}/{args.count}] {name} -> {destination.name}", flush=True)
        seed = args.seed + position - 1
        kind = METHODS[(position - 1) % len(METHODS)]
        samples, parameters = augment(load_audio(source), kind, seed)
        save_audio(destination, samples)
        if previous is None:
            original = metadata[name]
            records.append({
                "id": identifier,
                "audio": destination.relative_to(output).as_posix(),
                "method": "augmented",
                "augmented_by": author,
                "augmentation": parameters,
                "seed": seed,
                "duration_sec": round(len(samples) / SAMPLE_RATE, 6),
                "source_dataset": "Clotho v2.1",
                "source_split": "development",
                "source_audio": project_path(source),
                "source_file_name": name,
                "source_sound_id": original["sound_id"],
                "source_url": original["sound_link"],
                "source_author": original["manufacturer"],
                "source_license": original["license"],
                **dict(zip(CAPTION_KEYS, captions[name])),
            })
            data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
            write_atomic(manifest, data.encode("utf-8"))
        created += 1

    print(f"Создано WAV: {created}. Готово в выборке: {args.count}. Реестр: {manifest}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=170, help="число исходников (по умолчанию 170)")
    parser.add_argument("--seed", type=int, help="seed выборки (по умолчанию зависит от автора)")
    parser.add_argument("--download", action="store_true", help="скачать недостающие исходники")
    parser.add_argument("--raw-dir", type=Path, default=CLOTHO / "raw")
    parser.add_argument("--output-dir", type=Path, default=CLOTHO / "synthetic")
    parser.add_argument("--author", required=True, help="имя автора аугментации")
    parser.add_argument("--exclude", type=Path, help="JSONL коллеги с уже использованными исходниками")
    args = parser.parse_args()
    args.author = args.author.strip().lower()
    if not re.fullmatch(r"[^\W_][\w-]*", args.author):
        parser.error("--author должен начинаться с буквы или цифры и может содержать дефисы и подчёркивания.")
    if args.seed is None:
        args.seed = 42 if args.author == "vitaliy" else random.Random(args.author).getrandbits(32)
    if args.count < 1 or args.seed < 0:
        parser.error("--count должен быть положительным, --seed неотрицательным.")
    try:
        run(args)
    except ImportError as exc:
        print(f"{exc}. Установите: python -m pip install numpy soundfile librosa", file=sys.stderr)
        return 2
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
