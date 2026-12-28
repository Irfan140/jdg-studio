"""Read the versioned RingFIR Parquet format without changing published splits."""
import hashlib
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from PIL import Image


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_snapshot(snapshot, root, verify=False):
    import pyarrow.parquet as pq

    splits = {"train": [], "validation": []}
    seen = set()
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    if images.is_symlink():
        raise ValueError("Unexpected image cache symlink")
    lines = (snapshot / "SHA256SUMS").read_text().splitlines()
    for line in sorted(lines, key=lambda s: s.split()[-1]):
        expected, name = line.split()
        match = re.fullmatch(r"data/(train|validation)-[0-9]+-of-[0-9]+\.parquet", name)
        if not match or digest(snapshot / name) != expected:
            raise ValueError(f"Invalid shard or checksum: {name}")
        rows = splits[match[1]]
        parquet = pq.ParquetFile(snapshot / name)
        for batch in parquet.iter_batches(batch_size=32, columns=["file_name", "text", "image", "sha256"]):
            for item in batch.to_pylist():
                filename, text = item["file_name"], item["text"]
                if not re.fullmatch(r"images/[\w.-]+\.png", filename) or filename in seen:
                    raise ValueError(f"Invalid or repeated image: {filename}")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Empty caption: {filename}")
                seen.add(filename)
                content = item["image"]["bytes"]
                if hashlib.sha256(content).hexdigest() != item["sha256"]:
                    raise ValueError(f"Image checksum mismatch: {filename}")
                path = root / filename
                if path.is_symlink():
                    raise ValueError(f"Unexpected image symlink: {filename}")
                if not path.is_file() or digest(path) != item["sha256"]:
                    with NamedTemporaryFile(dir=images, delete=False) as tmp:
                        tmp.write(content)
                    Path(tmp.name).replace(path)
                if verify:
                    with Image.open(path) as image:
                        image.load()
                        if image.format != "PNG" or image.width != image.height:
                            raise ValueError(f"Expected square PNG: {filename}")
                rows.append({"file_name": filename, "text": text})
    if not all(splits.values()):
        raise ValueError("Expected non-empty train and validation splits")
    return splits["train"], splits["validation"]


def load_hub(data, verify=False):
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HOME

    repo, revision = data.get("repository"), data.get("revision")
    if not repo or not revision:
        raise ValueError("Set repository and revision for Hugging Face data")
    snapshot = Path(snapshot_download(repo, repo_type="dataset", revision=revision,
                                      allow_patterns=["SHA256SUMS", "data/*.parquet"]))
    root = Path(HF_HOME) / "jdg" / snapshot.name
    rows = read_snapshot(snapshot, root, verify)
    data["root"] = str(root)
    data["resolved_revision"] = snapshot.name
    print(f"Dataset {repo}@{revision} ({snapshot.name})", flush=True)
    return rows
