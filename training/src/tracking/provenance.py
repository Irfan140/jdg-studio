"""Content identity for local, Hub and standalone Kaggle training runs."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def dataset_digest(root, train, validation):
    """Hash ordered split membership, captions, relative filenames and image bytes."""
    digest = hashlib.sha256()
    for split, rows in (("train", train), ("validation", validation)):
        for row in rows:
            name = row["file_name"]
            with (Path(root) / name).open("rb") as stream:
                image = hashlib.file_digest(stream, "sha256").hexdigest()
            digest.update(json.dumps([split, name, row["text"], image]).encode() + b"\n")
    return digest.hexdigest()


def git_state(root=ROOT):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    try:
        return {"git_commit": git("rev-parse", "HEAD"),
                "dirty": bool(git("status", "--porcelain", "--", "src", "configs",
                                  "train.py", "tune.py", "evaluate.py", "requirements.txt"))}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "dirty": None}


def code_state(root=ROOT):
    # Kaggle runs from a ZIP without the project's Git metadata.
    snapshot = root / "source_revision.json"
    state = json.loads(snapshot.read_text()) if snapshot.exists() else git_state(root)
    digest = hashlib.sha256()
    for pattern in ("src/**/*.py", "train.py", "tune.py", "evaluate.py", "requirements.txt"):
        for path in sorted(root.glob(pattern)):
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return dict(state, code_sha256=digest.hexdigest())


def provenance(cfg, dataset_sha256):
    data, model = cfg["data"], cfg["model"]
    source = data.get("source", "local")
    values = dict(dataset_sha256=dataset_sha256, dataset_source=source,
                  base_model=model["base"], model_revision=model["revision"], **code_state())
    if source == "huggingface":
        values.update(dataset_repository=data["repository"], dataset_revision=data["revision"],
                      dataset_commit=data["resolved_revision"])
    return values
