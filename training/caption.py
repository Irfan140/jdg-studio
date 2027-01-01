"""Generate review-only captions for the proposed RingFIR training split."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import yaml

from prepare_dataset import apply_reviews, read
from src.captioning.checkpoint import initialise, restore
from src.captioning.generator import run
from src.captioning.prompts import PROMPT, RETRY
from src.captioning.validator import Settings
from src.data.huggingface import load_hub
from src.tracking.provenance import dataset_digest

BASE = Path(__file__).resolve().parent
TOKENIZER = "openai/clip-vit-base-patch32"
TOKENIZER_REV = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def select(rows, pilot, limit, seed):
    import random

    train = {r["file_name"]: r for r in rows if r["split"] == "train"}
    names = [r["file_name"] for r in pilot]
    if len(set(names)) != len(names) or not set(names) <= train.keys():
        raise ValueError("Pilot includes a duplicate or non-training image")
    rest = sorted(train.keys() - set(names))
    random.Random(seed).shuffle(rest)
    if limit is not None and not 1 <= limit <= len(train):
        raise ValueError("Limit outside training split")
    return [train[n] for n in (names + rest)[:limit]]


def merge(out, rows):
    records = [restore(out, r) for r in rows]
    if None in records:
        raise ValueError("Incomplete run. Resume before merging.")
    counts = Counter(r["proposed"].casefold() for r in records)
    tmp = out / "review.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames="file_name original proposed tokens flags decision tone style top middle bottom selected_attempt attempt_count first_flags".split())
        writer.writeheader()
        for r in records:
            if r["proposed"] and counts[r["proposed"].casefold()] > 1:
                r["flags"].append("repeated")
            attempts = r.pop("attempts")
            r["first_flags"] = "|".join(attempts[0]["flags"])
            r["attempt_count"] = len(attempts)
            r.pop("raw")
            parts = r.pop("attributes")
            writer.writerow(dict(r, **parts, flags="|".join(r["flags"]), decision="pending"))
    tmp.replace(out / "review.csv")
    print("Review", len(records), "captions in", out / "review.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=BASE / "configs/captioning.yaml")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--gpus", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=BASE / "outputs/captioning-v3")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    if args.gpus is not None:
        settings["gpus"] = args.gpus
    config = Settings.model_validate(settings)
    source = json.loads((BASE.parent / "versions.json").read_text())["dataset"]
    data = dict(source)
    train, val = load_hub(data)
    root = Path(data["root"])
    if dataset_digest(root, train, val) != source["dataset_sha256"]:
        raise ValueError("V1 fingerprint mismatch")
    rows = apply_reviews([dict(r, split=s) for s, part in
                          (("train", train), ("validation", val)) for r in part])
    pilot = read(BASE / "review/caption-pilot-ids.csv")
    selected = select(rows, pilot, args.limit, config.seed)
    print("Selected", len(selected), "of", Counter(r["split"] for r in rows))
    if args.check:
        return
    from transformers import CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REV)
    out = args.output.resolve()
    initialise(out, dict(config=settings, source=source, prompt=PROMPT, retry=RETRY, tokenizer=TOKENIZER_REV,
                         files=[r["file_name"] for r in selected]), args.resume)
    run(selected, root, out, config, tokenizer)
    merge(out, selected)


if __name__ == "__main__":
    main()
