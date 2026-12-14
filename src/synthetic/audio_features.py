"""Decode the original and synthetic recordings, saving only local features."""

import argparse
import hashlib
import io
import json
import math
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/clotho/synthetic"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def features(stream, model):
    x, rate = sf.read(stream, dtype="float32", always_2d=True)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid signal")
    duration = len(x) / rate
    peak = np.max(np.abs(x))
    channels = x.shape[1]
    y = x.mean(axis=1)
    g = math.gcd(rate, 16000)
    y = resample_poly(y, 16000 // g, rate // g).astype("float32")
    rms = 10 * np.log10(max(float(np.mean(y**2)), 1e-12))
    frames = np.lib.stride_tricks.sliding_window_view(y, 512)[::256]
    mag = abs(np.fft.rfft(frames * np.hanning(512))).sum(axis=0)
    centroid = (mag @ np.fft.rfftfreq(512, 1 / 16000)) / max(mag.sum(), 1e-10)
    _, emb, _ = model(y)
    return {
        "seconds": duration,
        "rate": rate,
        "channels": channels,
        "peak": float(peak),
        "rms_db": float(rms),
        "centroid": float(centroid),
        "digest": hashlib.sha256(y.tobytes()).hexdigest(),
        "embedding": emb.numpy().mean(axis=0).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("yamnet", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--maxim", type=Path)
    parser.add_argument("--vitaliy", type=Path)
    args = parser.parse_args()
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(3)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    model = tf.saved_model.load(str(args.yamnet))
    args.cache.mkdir(exist_ok=True, parents=True)

    def save(row, stream):
        result = features(stream, model)
        dest = args.cache / (row["id"] + ".json")
        dest.write_text(json.dumps(result, allow_nan=False))

    def nfc(name):
        return unicodedata.normalize("NFC", name)

    if not (args.maxim or args.vitaliy):
        files = {nfc(p.name): p for p in args.development.glob("*.wav")}
        for i, row in enumerate(read(DATA / "base_split.jsonl")):
            if row["split"] == "train":
                save(row, files[nfc(row["file_name"])])
                if i % 200 == 0:
                    print("train", i, flush=True)
    for author, archive in [("maxim", args.maxim), ("vitaliy", args.vitaliy)]:
        if not archive:
            continue
        with zipfile.ZipFile(archive) as z:
            files = {}
            for name in z.namelist():
                if name.lower().endswith((".wav", ".flac")) and not name.startswith(
                    "__MACOSX/"
                ):
                    if Path(name).name in files:
                        raise ValueError(name)
                    files[Path(name).name] = name
            for method in ("generated", "augmented"):
                rows = read(DATA / f"{method}_{author}.jsonl")
                for i, row in enumerate(rows):
                    key = Path(row["audio"]).name
                    save(row, io.BytesIO(z.read(files.pop(key))))
                    if i % 200 == 0:
                        print(author, method, i, flush=True)
            print("Unreferenced files", len(files))


if __name__ == "__main__":
    main()
