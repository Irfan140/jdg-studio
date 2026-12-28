import csv
from html import escape
import json
from pathlib import Path

from PIL import Image, ImageDraw


def table(folder, name, rows, columns):
    fields = columns.split()
    with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: " | ".join(v) if isinstance(v, list) else v for k, v in row.items()})


def sheet(root, groups, path):
    width = max(map(len, groups))
    canvas = Image.new("RGB", (width * 184, len(groups) * 204), "white")
    pen = ImageDraw.Draw(canvas)
    for y, group in enumerate(groups):
        for x, name in enumerate(group):
            with Image.open(root / name) as im:
                im.thumbnail((176, 176))
                canvas.paste(im.convert("RGB"), (184*x+4, 204*y+4))
            pen.text((184*x+6, 204*y+182), Path(name).name, fill="#123a36")
    canvas.save(path, quality=90)


def report(out, root, rows, pairs, reviews, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    body = ["<p>JDG / RINGFIR · DATA REVIEW</p><h1>Dataset audit</h1>",
            f"<h2>{len(rows):,} pairs · {summary['train']:,} training · {summary['validation']} validation</h2>",
            f"<p>V1 fingerprint match: {summary['matches_v1']}</p>",
            "<p>Flags are review suggestions. No source data was changed.</p>"]
    for key, label in [("unique_captions", "Unique captions"),
                       ("validation_caption_overlap", "Validation rows sharing a training caption"),
                       ("pair_types", "Image pairs by match type"),
                       ("cross_split_pairs", "Image pairs across splits"),
                       ("cross_split_validation_images", "Validation images with a perceptual match"),
                       ("truncated", "Captions over 77 CLIP tokens")]:
        if key in summary:
            body.append(f"<div>{label} <b>{escape(str(summary[key]))}</b></div>")
    body.append("<h2>Review queue</h2><p>Repeated wording alone does not establish image leakage. "
                "Quality flags use the tails of this collection’s distributions.</p>")
    for flag, count in sorted(summary["flags"].items(), key=lambda v: -v[1]):
        body.append(f"<div>{flag.replace('_', ' ')} <b>{count}</b></div>")
    if pairs:
        groups = [[p["left"], p["right"]] for p in pairs[:6]]
        sheet(root, groups, out / "pairs.jpg")
        body.append("<h2>Closest perceptual matches by thumbnail RGB difference</h2><img src='pairs.jpg' alt='Candidate pairs'>")
    cross = [p for p in pairs if p["cross_split"]]
    if cross:
        sheet(root, [[p["left"], p["right"]] for p in cross[:6]], out / "cross.jpg")
        body.append("<h2>Closest perceptual matches across splits</h2>"
                    "<p>Validation on the left, training on the right. Compare detail and placement.</p>"
                    "<img src='cross.jpg' alt='Cross-split perceptual matches'>")
    if "sharpness" in rows[0]:
        groups = [[r["file_name"] for r in sorted(rows, key=lambda r: r[key], reverse=reverse)[:5]]
                  for key, reverse in [("sharpness", False), ("coverage", False), ("border", True)]]
        sheet(root, groups, out / "quality.jpg")
        body.append("<h2>Quality checks</h2><p>Rows show lowest edge sharpness, smallest estimated "
                    "foreground and most border contact. Check for intentional composition.</p>"
                    "<img src='quality.jpg' alt='Quality outliers'>")
    if "words" in rows[0]:
        most = max(rows, key=lambda r: r["repetitions"])
        if most["repetitions"] > 1:
            matches = [r["file_name"] for r in rows if r["text"] == most["text"]][:10]
            sheet(root, [matches[i:i+5] for i in range(0, len(matches), 5)], out / "repeated.jpg")
            body.append(f"<h2>Most repeated caption · {most['repetitions']} images</h2>"
                        f"<p>{escape(most['text'])}</p><img src='repeated.jpg' alt='Examples sharing a caption'>")
        fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
        axes[0].hist([r["words"] for r in rows], bins=18, color="#135750")
        axes[0].set(xlabel="Words per caption", ylabel="Rows")
        common = sorted(summary["attribute_mentions"].items(), key=lambda v: v[1])[-12:]
        axes[1].barh([k for k, v in common], [v for k, v in common], color="#ac7032")
        axes[1].set_xlabel("Captions mentioning term")
        fig.savefig(out / "captions.png")
        plt.close(fig)
        body.append("<h2>Caption coverage</h2><img src='captions.png' alt='Word and attribute frequencies'>")
    if "cluster" in rows[0]:
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        ax.scatter([r["x"] for r in rows], [r["y"] for r in rows], s=9,
                   c=[r["cluster"] for r in rows], cmap="tab20", alpha=.7)
        ax.set(xlabel="First principal component", ylabel="Second principal component")
        fig.savefig(out / "clusters.png")
        plt.close(fig)
        body.append("<h2>CLIP image clusters</h2><p>Colours show K-means groups. "
                    "Nearby points in this PCA projection may still differ.</p>"
                    "<img src='clusters.png' alt='Cluster projection'>")
    if "train_similarity" in rows[-1]:
        closest = sorted((r for r in rows if "train_similarity" in r),
                         key=lambda r: -r["train_similarity"])[:6]
        sheet(root, [[r["file_name"], r["train_neighbour"]] for r in closest], out / "neighbours.jpg")
        body.append("<h2>Validation and training neighbours</h2><p>Closest CLIP matches. "
                    "Validation on the left, training on the right. Similarity alone does not establish "
                    "leakage.</p><img src='neighbours.jpg' alt='Cross-split pairs'>")
    if reviews:
        body.append("<h2>Lowest CLIP matches</h2><p>SmolVLM suggestions are unverified. "
                    "Compare them with each image before revising a caption.</p>")
        for i, item in enumerate(reviews):
            sheet(root, [[item["file_name"]]], out / f"sample{i}.jpg")
            body.append(f"<section><img src='sample{i}.jpg' alt='Review item {i+1}'>"
                        f"<p>Original · {escape(item['text'])}<br><br>"
                        f"Model · {escape(item['suggestion'])}</p></section>")
    body.append("<h2>Evidence</h2>")
    for path in sorted(out.iterdir()):
        if path.suffix in (".csv", ".json"):
            body.append(f"<a href='{escape(path.name)}'>{escape(path.name)}</a> ")
    page = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>RingFIR audit</title><style>
body{max-width:920px;margin:5% auto;padding:0 5%;background:#faf8f2;color:#153c36;font:17px/1.55 system-ui}
h1{font:54px Georgia;margin:0}h2{margin-top:36px}div{border-bottom:1px solid #d3d7ce;padding:8px 0}
b{float:right}img{max-width:100%}section{display:flex;flex-wrap:wrap;gap:20px;margin:16px 0}
section p{flex:1 1 240px}section img{align-self:start}a{color:#885614;display:inline-block;padding:8px}
</style>"""
    (out / "report.html").write_text(page + "\n".join(body), encoding="utf-8")
