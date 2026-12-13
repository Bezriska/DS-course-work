"""Export Maxim's synthetic examples in the shared JSONL layout."""
import json
from zipfile import ZipFile

from common import ROOT, QUOTAS, read_csv, write_jsonl

SMS = ROOT / "data/sms_spam/synthetic"
AUDIO = ROOT / "data/clotho/synthetic"
ZIP = ROOT / "dist/clotho_maxim_audio.zip"


def convert_sms(row, parents):
    result = {k: row[k] for k in ("id", "text", "label", "method")}
    if row["method"] == "generated":
        result["scenario"] = row["technique"]
    else:
        source = parents[row["parent_id"]]
        if source["split"] != "train" or source["label"] != row["label"]:
            raise ValueError(row["id"])
        result["source_text"] = source["text"]
    return result


def convert_audio(row):
    result = {k: row[k] for k in ("id", "method", "seed", "duration_sec")}
    result["audio"] = row["file_name"]
    if row["method"] == "generated":
        result.update(model=row["technique"], batch_number=1, prompt=row["scene"])
    else:
        name = row["original_file_name"]
        result.update(augmented_by="maxim", augmentation={"type": row["technique"], **row["parameters"]},
                      source_dataset="Clotho v2.1", source_split="development",
                      source_audio="data/clotho/raw/development/" + name, source_file_name=name,
                      source_sound_id=row["parent_id"].removeprefix("clotho_"),
                      source_url=row["source_url"], source_author=row["creator"],
                      source_license=row["audio_license"])
    result.update({f"caption_{i}": c for i, c in enumerate(row["captions"], 1)})
    return result


def main():
    parents = {r["id"]: r for r in read_csv(SMS / "base_split.csv")}
    sms = [convert_sms(r, parents) for r in read_csv(SMS / "messages.csv")]
    audio = [convert_audio(json.loads(line)) for line in
             (AUDIO / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    for folder, rows, dataset in [(SMS, sms, "sms"), (AUDIO, audio, "clotho")]:
        for method, quota in zip(("generated", "augmented"), QUOTAS[dataset]):
            subset = [r for r in rows if r["method"] == method]
            if len(subset) != quota or any("maxim" not in r["id"] for r in subset):
                raise ValueError((folder, method))
            write_jsonl(folder / f"{method}_maxim.jsonl", subset)
    ZIP.parent.mkdir(exist_ok=True)
    with ZipFile(ZIP, "x") as archive:
        for row in audio:
            archive.write(AUDIO / row["audio"], row["audio"])
    with ZipFile(ZIP) as archive:
        if archive.testzip() or sorted(archive.namelist()) != sorted({r["audio"] for r in audio}):
            raise ValueError("Invalid archive")
    print(ZIP, len(audio))


if __name__ == "__main__":
    main()
