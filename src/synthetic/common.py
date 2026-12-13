"""Fixed allocation and file helpers for the synthetic dataset."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261212
OWNER = "maxim"
# Values are (generated, augmented).
QUOTAS = {"sms": (562, 188), "clotho": (563, 187)}
BASE_COUNTS = {"train": 1200, "validation": 150, "test": 150}


def read_csv(path, encoding="utf-8"):
    with path.open(encoding=encoding, newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=file)
