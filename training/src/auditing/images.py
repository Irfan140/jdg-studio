"""Visual screening heuristics. Flags require manual inspection."""
from hashlib import sha256

import numpy as np
from PIL import Image

from src.data.huggingface import digest


def inspect_image(path):
    from scipy.fft import dctn
    from scipy.ndimage import laplace

    with Image.open(path) as photo:
        alpha = "A" in photo.getbands() or "transparency" in photo.info
        rgb = photo.convert("RGB")
        info = dict(width=photo.width, height=photo.height, mode=photo.mode, format=photo.format,
                    transparency=alpha and photo.convert("RGBA").getchannel("A").getextrema()[0] < 255,
                    sha256=digest(path), pixels=sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest())
    grey = rgb.convert("L")
    coeff = dctn(np.asarray(grey.resize((32, 32))), norm="ortho")[:8, :8]
    info["phash"] = np.packbits(coeff > np.median(coeff)).tobytes().hex()
    y = np.asarray(grey, dtype=np.float32)
    x = np.asarray(rgb.resize((128, 128)), dtype=np.float32)
    edge = np.concatenate([x[0], x[-1], x[:, 0], x[:, -1]])
    background = np.median(edge, axis=0)
    foreground = np.linalg.norm(x-background, axis=2) > 40
    return dict(**info, brightness=round(float(y.mean()), 2), contrast=round(float(y.std()), 2),
                sharpness=round(float(laplace(y).var()), 2),
                background=round(float(background.mean()), 2),
                coverage=round(float(foreground.mean()), 4),
                border=round(float((np.linalg.norm(edge-background, axis=1)>40).mean()), 4))


def quality_flags(records):
    for key in ("brightness", "contrast", "sharpness", "coverage", "background", "border"):
        lo, hi = np.percentile([r[key] for r in records], [1, 99])
        for row in records:
            if row[key] < lo and key != "border":
                row["flags"].append("low_" + key)
            if row[key] > hi and key not in ("contrast", "sharpness"):
                row["flags"].append("high_" + key)
    for row in records:
        if row["transparency"] or row["format"] != "PNG" or row["width"] != 512 or row["height"] != 512:
            row["flags"].append("format_review")


def duplicates(rows, threshold):
    hashes = [int(row["phash"], 16) for row in rows]
    for i, left in enumerate(rows):
        for j in range(i):
            distance = (hashes[i] ^ hashes[j]).bit_count()
            if distance > threshold:
                continue
            right = rows[j]
            kind = ("bytes" if left["sha256"] == right["sha256"] else
                    "pixels" if left["pixels"] == right["pixels"] else "similar")
            yield dict(left=left["file_name"], right=right["file_name"], kind=kind,
                       distance=distance, cross_split=left["split"] != right["split"])


def rank_pairs(pairs, root):
    """Use mean absolute RGB difference to rank perceptual candidates."""
    from functools import lru_cache

    @lru_cache(maxsize=512)
    def thumbnail(name):
        with Image.open(root / name) as photo:
            return np.asarray(photo.convert("RGB").resize((96, 96)), dtype=np.int16)

    ranked = []
    for pair in pairs:
        diff = thumbnail(pair["left"]) - thumbnail(pair["right"])
        ranked.append(dict(pair, rgb_mae=round(float(np.abs(diff).mean()), 3)))
    return sorted(ranked, key=lambda p: (p["rgb_mae"], p["distance"]))
