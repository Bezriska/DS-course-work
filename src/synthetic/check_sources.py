"""Rebuild baseline manifests in memory and audit source links and near copies."""

import json
import random
from collections import Counter

import clotho
import numpy as np
import sms
from analyze import OUT, clean, load, texts
from common import ROOT, SEED, read_csv
from sklearn.feature_extraction.text import TfidfVectorizer


def main():
    s = load("sms_spam")
    a = load("clotho")
    original = sms.load_original()
    assert sms.base_split(original, random.Random(SEED)) == s["original"]
    assert clotho.base_split(random.Random(SEED + 1)) == a["original"]
    metadata = {
        r["file_name"]: r
        for r in read_csv(clotho.RAW / "clotho_metadata_development.csv", "latin-1")
    }
    captions = {
        r["file_name"]: r
        for r in read_csv(clotho.RAW / "clotho_captions_development.csv")
    }
    mismatches = []
    for r in a["augmented"]:
        name = r["source_file_name"]
        assert metadata[name]["sound_id"].strip() == str(r["source_sound_id"])
        for i, t in enumerate(texts(r), 1):
            if t != captions[name][f"caption_{i}"]:
                mismatches.append([r["id"], i, len(t.split())])
    source_texts = [x[2] for x in original]
    held = [r for r in s["original"] if r["split"] != "train"]
    held_keys = {sms.template_key(r["text"]) for r in held}
    manual = read_csv(ROOT / "data/sms_spam/manual/messages.csv")
    all_text = [clean(r["text"]) for r in s["synthetic"]]
    matrix = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), dtype=np.float32
    ).fit_transform(all_text)
    sim = matrix @ matrix.T
    sim.setdiag(0)
    top = sim.max(axis=1).toarray().ravel()
    result = {
        "sms_matches_uci": len(set(all_text) & set(map(clean, source_texts))),
        "sms_matches_manual": len(set(all_text) & {clean(r["text"]) for r in manual}),
        "sms_template_matches_heldout": [
            r["id"] for r in s["synthetic"] if sms.template_key(r["text"]) in held_keys
        ],
        "sms_parent_template_matches_heldout": [
            r["id"]
            for r in s["augmented"]
            if sms.template_key(r["source_text"]) in held_keys
        ],
        "sms_nearest_cosine_090": int((top >= 0.90).sum()),
        "sms_nearest_cosine_095": int((top >= 0.95).sum()),
        "audio_source_count": len({r["source_sound_id"] for r in a["augmented"]}),
        "audio_licenses": Counter(r["source_license"] for r in a["augmented"]),
        "audio_changed_captions": mismatches,
        "audio_methods": Counter(r["augmentation"]["type"] for r in a["augmented"]),
        "audio_caption_length_flags": [
            [r["id"], i, len(t.split())]
            for r in a["synthetic"]
            for i, t in enumerate(texts(r), 1)
            if not 8 <= len(t.split()) <= 20
        ],
    }
    (OUT / "sources.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
