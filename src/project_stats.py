"""Print coursework dataset coverage and agreement from the original exports."""

import argparse
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
import statistics

from agreement import cohen_kappa, jaccard, single_annotator, task_key

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = ROOT / "labeling/annotations"
CAPTIONS = ("caption_1", "caption_2")
CLOTHO_FIELDS = ("main_source", "environment", "speech")
EXPOSED = {"fs_84743", "fs_127862", "fs_183992"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def show_counts(title, values):
    counts = Counter(values)
    print(f"{title} — " + ", ".join(f"{key}: {value}" for key, value in sorted(counts.items())))


def report_agreement(title, keys, a, b, fields, captions=False):
    print(f"\n{title} ({len(keys)} общих объектов)")
    for field in fields:
        pairs = [(a[key][field], b[key][field]) for key in keys if a[key].get(field) and b[key].get(field)]
        if not pairs:
            print(f"  {field} — нет полных пар")
            continue
        left, right = zip(*pairs)
        matches = sum(x == y for x, y in pairs)
        print(f"  {field} — {matches}/{len(pairs)} ({matches / len(pairs):.1%}), κ = {cohen_kappa(left, right):.3f}")
        show_counts("    Матрица (Максим → Виталий)", (f"{x} → {y}" for x, y in pairs))
        different = [key for key in keys if a[key].get(field) and b[key].get(field) and a[key][field] != b[key][field]]
        if different:
            print("    Расхождения — " + ", ".join(different))
    if captions:
        scores = [
            jaccard(a[key][x], b[key][y])
            for key in keys
            for x, y in product(CAPTIONS, repeat=2)
            if a[key].get(x) and b[key].get(y)
        ]
        if scores:
            print(f"  Jaccard подписей — среднее {statistics.mean(scores):.3f}, медиана {statistics.median(scores):.3f}, пар {len(scores)}")


def report_times(name, times, limit):
    kept = [value for value in times.values() if value <= limit]
    if kept:
        print(f"  {name} — медиана {statistics.median(kept):.1f} с, всего {sum(kept) / 60:.1f} мин, исключено {len(times) - len(kept)}")
    else:
        print(f"  {name} — нет значений времени до установленного порога ({limit:g} с)")


def load_pair(dataset):
    a, ta, _ = single_annotator(ANNOTATIONS / f"{dataset}_maxim.json")
    b, tb, _ = single_annotator(ANNOTATIONS / f"{dataset}_vitaliy.json")
    return a, b, ta, tb


def report_caption_lengths(title, answers, revisions=None):
    revisions = revisions or {}
    lengths = [
        len(revisions.get(key, {}).get(field, data.get(field, "")).split())
        for key, data in answers.items()
        for field in CAPTIONS
    ]
    passing = sum(8 <= length <= 20 for length in lengths)
    print(f"  {title} — {passing}/{len(lengths)} подписей длиной 8–20 слов")


def export_revised_captions(destination, revisions):
    source = ANNOTATIONS / "clotho_maxim.json"
    if destination.exists():
        raise ValueError(f"Файл уже существует: {destination}. Укажите новый путь.")
    with source.open(encoding="utf-8") as file:
        tasks = json.load(file)
    remaining = {(key, field) for key, fields in revisions.items() for field in fields}
    for task in tasks:
        key = task_key(task)
        if key not in revisions:
            continue
        annotations = [ann for ann in task["annotations"] if not ann.get("was_cancelled")]
        if len(annotations) != 1:
            raise ValueError(f"{key}: ожидалась одна отправленная разметка")
        for item in annotations[0]["result"]:
            field = item["from_name"]
            if (key, field) in remaining:
                item["value"]["text"] = [revisions[key][field]]
                remaining.remove((key, field))
    if remaining:
        raise ValueError(f"Поля для редактуры отсутствуют: {sorted(remaining)}")
    with destination.open("x", encoding="utf-8") as file:
        json.dump(tasks, file, ensure_ascii=False, indent=2)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-time", type=float, default=900, help="Порог времени разметки в секундах")
    parser.add_argument("--revised-out", type=Path, help="Путь для новой JSON-выгрузки с отредактированными подписями")
    args = parser.parse_args()
    if args.max_time <= 0:
        parser.error("--max-time должен быть больше нуля")

    sms = read_csv(ROOT / "data/sms_spam/manual/messages_labeled.csv")
    print(f"SMS Spam — {len(sms)} собранных сообщений с итоговой меткой")
    show_counts("  Итоговые классы", (row["label_final"] for row in sms))
    normalized = {"smishing": "spam"}
    source_matches = sum(
        row["label_final"] == normalized.get(row["source_label"], row["source_label"])
        for row in sms
    )
    print(f"  Совпадения итоговой метки с источником — {source_matches}/{len(sms)}")
    a, b, ta, tb = load_pair("sms")
    report_agreement("SMS Spam", sorted(a.keys() & b.keys()), a, b, ("label",))
    report_times("Максим", ta, args.max_time)
    report_times("Виталий", tb, args.max_time)

    sources = [row for row in read_csv(ROOT / "data/clotho/manual/sources.csv") if row["status"] == "ok"]
    registered = {f"fs_{row['sound_id']}" for row in sources}
    print(f"\nClotho — {len(registered)} уникальных записей в реестре")
    show_counts("  Лицензии", (row["license"] for row in sources))
    if sources:
        durations = [float(row["duration_sec"]) for row in sources]
        print(f"  Длительность — {min(durations):.1f}–{max(durations):.1f} с, медиана {statistics.median(durations):.1f} с")
    a, b, ta, tb = load_pair("clotho")
    common = a.keys() & b.keys()
    print(f"  Покрытие реестра двумя аннотаторами — {len(registered & common)}/{len(registered)}")
    report_agreement("Clotho: все общие записи", sorted(common), a, b, CLOTHO_FIELDS, captions=True)
    report_agreement("Clotho: записи без заранее показанных примеров", sorted(common - EXPOSED), a, b, CLOTHO_FIELDS, captions=True)
    print("  Заранее показанные примеры — " + ", ".join(sorted(common & EXPOSED)))
    report_times("Максим", ta, args.max_time)
    report_times("Виталий", tb, args.max_time)
    with (ROOT / "labeling/revisions/clotho_maxim_captions.json").open(encoding="utf-8") as file:
        revisions = json.load(file)
    report_caption_lengths("Максим, исходный экспорт", a)
    report_caption_lengths("Максим, с редактурой", a, revisions)
    report_caption_lengths("Виталий, исходный экспорт", b)
    if args.revised_out:
        try:
            export_revised_captions(args.revised_out, revisions)
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        print(f"\nВыгрузка с редактурой — {args.revised_out}")


if __name__ == "__main__":
    main()
