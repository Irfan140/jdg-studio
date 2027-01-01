"""Reconstruct the provisional split from the V1 audit and review decisions."""
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
DRAFT = BASE / "outputs/audit/v2-draft"


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def apply_reviews(rows):
    """Apply the same recorded decisions to an audit or the pinned Hub split."""
    rows = {r["file_name"]: dict(r, design_group=r["file_name"], v1_split=r["split"])
            for r in rows}
    for r in read(BASE / "review/v1-pairs.csv"):
        keep, other = r["keep"], r["other"]
        if r["decision"] == "exclude_other":
            rows.pop(other)
        elif r["decision"] == "group":
            rows[other]["design_group"] = rows[keep]["design_group"]
        else:
            raise ValueError(r)
    for r in read(BASE / "review/v1-cross-split.csv"):
        if r["decision"] == "distinct":
            continue
        if r["decision"] != "group":
            raise ValueError(r)
        groups = {rows[r[key]]["design_group"] for key in ("validation", "train")}
        for row in rows.values():
            if row["design_group"] in groups:
                row["design_group"] = min(groups)
    held = {r["design_group"] for r in rows.values() if r["v1_split"] == "validation"}
    for row in rows.values():
        if row["design_group"] in held:
            row["split"] = "validation"
    return list(rows.values())


def prepare():
    audit = BASE / "outputs/audit/all"
    if not json.loads((audit / "summary.json").read_text())["matches_v1"]:
        raise ValueError("The review decisions apply only to V1")
    rows = apply_reviews(read(audit / "dataset_manifest.csv"))
    DRAFT.mkdir(parents=True, exist_ok=True)
    path = DRAFT / "proposed-split.csv"
    fields = "file_name split text sha256 design_group v1_split".split()
    result = [{k: row[k] for k in fields} for row in rows]
    if path.exists():
        if read(path) != result:
            raise ValueError("Existing draft differs. Preserve it before rebuilding.")
        return
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    prepare()
