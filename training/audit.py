"""Read-only audit of the RingFIR training and validation data."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from src.auditing import captions, images, semantic
from src.auditing.integrity import inspect_local
from src.auditing.report import report, table
from src.data.dataset import split
from src.tracking.provenance import dataset_digest
from src.utils.config import TRAINING_DIR, load, read_yaml, validate


class Audit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    phash_distance: int = Field(ge=0, le=64)
    clusters: PositiveInt
    seed: int
    batch_size: PositiveInt
    vlm_samples: int = Field(ge=0)
    clip: str
    clip_revision: str = Field(pattern="^[a-f0-9]{40}$")
    vlm: str
    vlm_revision: str = Field(pattern="^[a-f0-9]{40}$")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=TRAINING_DIR / "configs/audit.yaml")
    parser.add_argument("--source", choices=["local", "huggingface"], default="local")
    parser.add_argument("--revision")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/audit"))
    parser.add_argument("--stage", default="core", choices=[
        "core", "all", "integrity", "duplicates", "quality", "captions",
        "distribution", "leakage", "alignment", "clustering"])
    args = parser.parse_args()
    options = Audit.model_validate(read_yaml(args.config))
    cfg = load()
    data = cfg["data"]
    data["source"] = args.source
    if args.revision:
        if args.source != "huggingface":
            parser.error("--revision requires --source huggingface")
        data["revision"] = args.revision
    if args.data:
        if args.source != "local":
            parser.error("--data requires local source")
        data["root"] = str(args.data.resolve())
    validate(cfg)
    out = args.output.resolve() / args.stage
    if out.is_relative_to(Path(data["root"]).resolve()):
        parser.error("Choose an output folder outside the source dataset")
    out.mkdir(parents=True, exist_ok=True)
    if args.source == "local":
        integrity = inspect_local(data["root"])
        (out / "integrity.json").write_text(json.dumps(integrity, indent=2))
        if integrity["errors"]:
            parser.error(f"Fix the errors listed in {out / 'integrity.json'}")
    else:
        integrity = {"errors": []}
    train, val = split(cfg, verify=args.source == "huggingface")
    root = Path(data["root"])
    sha = dataset_digest(root, train, val)
    baseline = json.loads((TRAINING_DIR.parent / "versions.json").read_text())["dataset"]
    rows = [dict(**row, split=label, flags=[]) for label, group in
            (("train", train), ("validation", val)) for row in group]
    summary = dict(source=args.source, train=len(train), validation=len(val),
                   dataset_sha256=sha, matches_v1=sha == baseline["dataset_sha256"],
                   integrity=integrity, settings=options.model_dump())
    if args.source == "huggingface":
        summary.update(repository=data["repository"], revision=data["resolved_revision"])
    print("Checked", len(rows), "pairs", sha, flush=True)
    full = args.stage in ("core", "all")
    pairs, reviews = [], []
    if full or args.stage in ("duplicates", "quality", "leakage"):
        for row in rows:
            row.update(images.inspect_image(root / row["file_name"]))
        images.quality_flags(rows)
        table(out, "image_quality", rows, "file_name width height mode format transparency brightness contrast sharpness background coverage border flags")
        if args.stage != "quality":
            pairs = images.rank_pairs(images.duplicates(rows, options.phash_distance), root)
            table(out, "duplicates", pairs, "left right kind distance rgb_mae cross_split")
            summary.update(pair_types=dict(Counter(p["kind"] for p in pairs)),
                           cross_split_pairs=sum(p["cross_split"] for p in pairs))
            cross = {p[k] for p in pairs if p["cross_split"] for k in ("left", "right")}
            summary["cross_split_validation_images"] = sum(r["file_name"] in cross for r in val)
            suspects = {p[k] for p in pairs for k in ("left", "right")}
            for row in rows:
                if row["file_name"] in cross:
                    row["flags"].append("cross_split_review")
                if row["file_name"] in suspects:
                    row["flags"].append("duplicate_review")
    if full or args.stage in ("captions", "distribution", "leakage", "alignment"):
        vocabulary = captions.analyse(rows)
        counts = list(captions.distribution(rows))
        summary.update(unique_captions=len({r["text"] for r in rows}),
                       validation_caption_overlap=sum("caption_overlap" in r["flags"] for r in rows),
                       attribute_mentions={r["term"]: r["count"] for r in counts})
        table(out, "attribute_distribution", counts, "category term count")
        table(out, "vocabulary", [dict(word=w, count=n) for w, n in vocabulary.most_common()], "word count")
        table(out, "caption_issues", rows, "file_name split text repetitions words attributes flags")
        overlap = [r for r in rows if "caption_overlap" in r["flags"]]
        table(out, "leakage", overlap, "file_name text repetitions")
    if args.stage in ("all", "alignment", "clustering"):
        cache = out.parent / "cache"
        cache.mkdir(exist_ok=True)
        vectors, scores, lengths = semantic.features(
            rows, root, options, cache / f"{sha}-{options.clip_revision}.npz")
        order = np.argsort(scores)
        summary.update(mean_clip=float(scores.mean()), truncated=int(sum(lengths > 77)))
        cutoff = np.percentile(scores, 5)
        for i, row in enumerate(rows):
            row.update(clip=round(float(scores[i]), 5), tokens=int(lengths[i]))
            if lengths[i] > 77:
                row["flags"].append("truncated")
            if scores[i] <= cutoff:
                row["flags"].append("bottom_5pct_clip")
        table(out, "alignment_scores", [rows[i] for i in order], "file_name split clip tokens text")
        if args.stage != "alignment":
            labels, xy, nearest, sim = semantic.cluster(vectors, options)
            for i, row in enumerate(rows):
                row.update(cluster=int(labels[i]), x=float(xy[i, 0]), y=float(xy[i, 1]),
                           nearest=rows[nearest[i]]["file_name"], similarity=float(sim[i]),
                           opposite_split=row["split"] != rows[nearest[i]]["split"])
            table(out, "clusters", rows, "file_name split cluster x y nearest similarity opposite_split")
            similarity = vectors[len(train):] @ vectors[:len(train)].T
            for r, sims in zip(rows[len(train):], similarity):
                r.update(train_neighbour=rows[int(sims.argmax())]["file_name"],
                         train_similarity=float(sims.max()))
            closest = sorted(rows[len(train):], key=lambda r: -r["train_similarity"])
            table(out, "cross_split_neighbours", closest, "file_name train_neighbour train_similarity")
            summary["cluster_sizes"] = dict(Counter(r["cluster"] for r in rows))
        if args.stage != "clustering" and options.vlm_samples:
            reviews = semantic.describe([rows[i] for i in order[:options.vlm_samples]], root, options)
            table(out, "vlm_review", reviews, "file_name text suggestion")
    columns = "file_name split text"
    if "sha256" in rows[0]:
        columns += " sha256 pixels phash"
    table(out, "dataset_manifest", rows, columns)
    summary["flags"] = dict(Counter(f for r in rows for f in r["flags"]))
    table(out, "review_candidates", [r for r in rows if r["flags"]], "file_name split flags text")
    report(out, root, rows, pairs, reviews, summary)
    print(out / "report.html")


if __name__ == "__main__":
    main()
